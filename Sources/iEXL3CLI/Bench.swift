import CryptoKit
import Foundation
import iEXL3Core
import iEXL3Kit
import iEXL3Server

enum BenchCLI {
    private static func now() -> Double { ProcessInfo.processInfo.systemUptime }

    private static func uint32Arg(_ text: String) throws -> UInt32 {
        guard let value = UInt32(text) else { throw IEXL3Failure("Invalid numeric argument") }
        return value
    }

    private static func uint64Arg(_ text: String) throws -> UInt64 {
        guard let value = UInt64(text) else { throw IEXL3Failure("Invalid argument") }
        return value
    }

    private static func errorText(_ err: inout IEXL3Error) -> String { String(cString: iexl3_error_text(&err)) }

    private static func emitJSON(_ object: [String: Any]) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data("\n".utf8))
    }

    private static func readU32File(_ path: String) throws -> [UInt32] {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        guard data.count >= 4, data.count % 4 == 0 else {
            throw IEXL3Failure("Input token count mismatch")
        }
        return data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: UInt32.self))
        }
    }

    static func generate(_ args: [String]) throws {
        var flags = Set<String>()
        var promptLogits: String?
        var extra = args.dropFirst(9).makeIterator()
        while let flag = extra.next() {
            if flag == "--prompt-logits", promptLogits == nil, let path = extra.next() { promptLogits = path }
            else if flag == "--serial-prefill", flags.insert(flag).inserted {}
            else { flags.insert("") }
        }
        guard args.count >= 9, !flags.contains("") else {
            writeStderr("usage: iexl3 --bench-generate LIB MODEL BITS CACHE_MIB PROMPT.u32 LIMIT serial|mtp|pair TEMPERATURE SEED [--serial-prefill] [--prompt-logits PATH]\n")
            exit(2)
        }
        var opt = iexl3_defaults()
        opt.resident_bits = try uint32Arg(args[2])
        opt.cache_mib = try uint32Arg(args[3])
        opt.context = 4096
        opt.flags |= UInt32(IEXL3_FILE_WEIGHTS)
        if flags.contains("--serial-prefill") { opt.flags |= UInt32(IEXL3_SERIAL_PREFILL) }
        let limit = try uint32Arg(args[5])
        let mode = args[6]
        let pairOnly = mode == "pair"
        let draft = mode == "mtp" || pairOnly
        if pairOnly { opt.flags |= UInt32(IEXL3_PAIR_ONLY) }
        if draft { opt.flags |= UInt32(IEXL3_MTP) }
        else if mode != "serial" { throw IEXL3Failure("Invalid mode") }
        guard let temperature = Float(args[7]), temperature.isFinite, temperature >= 0, temperature <= 2 else {
            throw IEXL3Failure("Invalid temperature")
        }
        var rng = try uint64Arg(args[8])
        let ids = try readU32File(args[4])
        guard limit > 0, UInt64(ids.count) + UInt64(limit) <= UInt64(opt.context) else {
            throw IEXL3Failure("Prompt has incorrect size or exceeds context")
        }

        var err = IEXL3Error()
        let start = now()
        guard let handle = iexl3_open(args[1], args[0], opt, nil, nil, &err) else {
            throw IEXL3Failure(errorText(&err))
        }
        defer { iexl3_close(handle) }
        func check(_ rc: Int32) throws {
            if rc != 0 { throw IEXL3Failure(errorText(&err)) }
        }

        var id: UInt32 = 0
        let loaded = now()
        let vocab = Int(iexl3_model_info(handle).vocab_size)
        var promptRow = [Float](repeating: 0, count: promptLogits == nil ? 0 : vocab)
        try check(ids.withUnsafeBufferPointer { buf in
            promptRow.withUnsafeMutableBufferPointer { row in
                iexl3_eval(handle, buf.baseAddress, buf.count, row.isEmpty ? nil : row.baseAddress, row.count, 0, &err)
            }
        })
        if let promptLogits {
            try promptRow.withUnsafeBytes { Data($0) }.write(to: URL(fileURLWithPath: promptLogits))
        }
        try check(iexl3_sample(handle, temperature, 0.95, 20, &rng, &id, &err))
        let initial = iexl3_stats(handle)
        let first = now()

        var reply = [UInt32]()
        reply.reserveCapacity(Int(limit))
        var passes: UInt32 = 0
        var triples: UInt32 = 0
        var quads: UInt32 = 0
        while id != 248044 && id != 248046 {
            reply.append(id)
            if reply.count == Int(limit) { break }
            if draft {
                var outputs = [UInt32](repeating: 0, count: Int(IEXL3_MAX_BLOCK))
                var consumed: UInt32 = 0
                let remaining = min(UInt32(Int(limit) - reply.count), UInt32(IEXL3_MAX_BLOCK))
                try check(outputs.withUnsafeMutableBufferPointer { buf in
                    iexl3_advance(handle, id, remaining, temperature, 0.95, 20, &rng, buf.baseAddress, &consumed, &err)
                })
                guard consumed > 0, consumed <= UInt32(IEXL3_MAX_BLOCK),
                      Int(consumed) <= Int(limit) - reply.count else {
                    throw IEXL3Failure("Bad advancement")
                }
                passes += 1
                if consumed >= 3 { triples += 1 }
                if consumed == 4 { quads += 1 }
                if consumed > 1 { reply.append(contentsOf: outputs[0..<(Int(consumed) - 1)]) }
                id = outputs[Int(consumed) - 1]
            } else {
                passes += 1
                var token = id
                try check(iexl3_eval(handle, &token, 1, nil, 0, 0, &err))
                try check(iexl3_sample(handle, temperature, 0.95, 20, &rng, &id, &err))
            }
        }
        let end = now()
        let s = iexl3_stats(handle)
        let steps = s.position - initial.position
        let expectedSteps = reply.count - (reply.count == Int(limit) ? 1 : 0)
        guard Int(steps) == expectedSteps else { throw IEXL3Failure("Unexpected position") }
        guard UInt64(steps) == UInt64(passes) + s.accepted_pairs,
              UInt64(triples) == s.accepted_triples,
              UInt64(quads) == s.accepted_quads else {
            throw IEXL3Failure("Prediction accounting mismatch")
        }
        var finalLogits = [Float](repeating: 0, count: vocab)
        try check([id].withUnsafeBufferPointer { last in
            finalLogits.withUnsafeMutableBufferPointer { iexl3_eval(handle, last.baseAddress, 1, $0.baseAddress, vocab, 0, &err) }
        })
        let finalDigest = finalLogits.withUnsafeBytes { SHA256.hash(data: $0) }.map { String(format: "%02x", $0) }.joined()

        let decodeS = end - first
        try emitJSON([
            "passes": passes,
            "full_triples": triples,
            "full_quads": quads,
            "quad_passes": s.verified_quads,
            "mode": mode,
            "temperature": Double(temperature),
            "prompt": ids.count,
            "prompt_window": initial.prompt_window,
            "emitted": reply.count,
            "steps": steps,
            "stopped": reply.count != Int(limit),
            "rng": String(rng),
            "final_logits_sha256": finalDigest,
            "prompt_bytes_read": initial.bytes_read,
            "load_s": loaded - start,
            "prefill_s": first - loaded,
            "decode_s": decodeS,
            "tokens_s": steps > 0 ? Double(steps) / decodeS : 0.0,
            "gpu_s": s.gpu_seconds - initial.gpu_seconds,
            "read_wait_s": s.read_wait_seconds - initial.read_wait_seconds,
            "draft_s": s.draft_seconds - initial.draft_seconds,
            "draft_bytes": s.draft_bytes,
            "cache_bytes": s.cache_bytes,
            "weights": s.weights_bytes,
            "mapped_bytes": s.mapped_bytes,
            "prepared_bytes": s.prepared_bytes,
            "reused_weights": s.reused_weights,
            "tensor_dispatches": s.tensor_dispatches,
            "resident_bits": s.resident_bits,
            "flags": opt.flags,
            "cache_slots": s.cache_slots,
            "expert_bpw": Double(s.expert_half_bits) * 0.5,
            "native_head_bpw": Double(s.head_half_bits) * 0.5,
            "batch": s.batch,
            "forecast_depth": opt.forecast_depth,
            "bytes_read": s.bytes_read - initial.bytes_read,
            "footprint_bytes": s.footprint_bytes,
            "filtered": s.filtered_proposals,
            "filtered_first": s.filtered_first,
            "proposals": s.proposals,
            "verified": s.verified_pairs,
            "prediction_width": s.prediction_width,
            "triple_passes": s.verified_triples,
            "accepted": s.accepted_pairs,
            "ids": reply,
        ])
    }

    static func packNG4(_ args: [String]) throws {
        guard args.count == 2 else {
            writeStderr("usage: iexl3 --pack-ng4 INPUT OUTPUT\n")
            exit(2)
        }
        try SmallTable.pack(URL(fileURLWithPath: args[0]), to: URL(fileURLWithPath: args[1]))
    }
}

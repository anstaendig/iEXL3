import CryptoKit
import Darwin
import Foundation
import iEXL3Core
import iEXL3Kit
import iEXL3Server

enum BenchCLI {
    private static func now() -> Double {
        var ts = timespec()
        clock_gettime(CLOCK_MONOTONIC, &ts)
        return Double(ts.tv_sec) + Double(ts.tv_nsec) * 1e-9
    }

    private static func uint32Arg(_ text: String) throws -> UInt32 {
        guard let value = UInt32(text) else { throw IEXL3Failure("Invalid numeric argument") }
        return value
    }

    private static func uint64Arg(_ text: String) throws -> UInt64 {
        guard let value = UInt64(text) else { throw IEXL3Failure("Invalid argument") }
        return value
    }

    private static func errorText(_ err: inout IEXL3Error) -> String {
        let cap = MemoryLayout.size(ofValue: err.text)
        return withUnsafePointer(to: &err.text) {
            $0.withMemoryRebound(to: CChar.self, capacity: cap) {
                String(cString: $0)
            }
        }
    }

    private static func emitJSON(_ object: [String: Any]) throws {
        let data = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        FileHandle.standardOutput.write(data)
        FileHandle.standardOutput.write(Data("\n".utf8))
    }

    private static func readU32File(_ path: String, expectedCount: Int? = nil) throws -> [UInt32] {
        let data = try Data(contentsOf: URL(fileURLWithPath: path))
        guard data.count >= 4, data.count % 4 == 0 else {
            throw IEXL3Failure("Input token count mismatch")
        }
        let count = data.count / 4
        if let expectedCount, count != expectedCount {
            throw IEXL3Failure("Input token count mismatch")
        }
        return data.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: UInt32.self))
        }
    }

    private final class ScoreSink {
        let file: UnsafeMutablePointer<FILE>
        let vocab: Int
        var failed = false
        init(file: UnsafeMutablePointer<FILE>, vocab: Int) {
            self.file = file
            self.vocab = vocab
        }
    }

    static func driver(_ args: [String], env: [String: String]) throws {
        let all = args.count == 11 && args[10] == "--prefill-logits"
        guard args.count == 10 || all else {
            writeStderr("usage: iexl3 --bench-driver LIB MODEL BITS CACHE_MIB CONTEXT BATCH IDS.u32|+PROMPT.u32|- PROMPT OUTPUTS LOGITS.f32|- [--prefill-logits]\n")
            exit(2)
        }
        var opt = iexl3_defaults()
        if let v = env["IEXL3_FLAGS"] { opt.flags = try uint32Arg(v) }
        if let v = env["IEXL3_FORECAST_DEPTH"] { opt.forecast_depth = try uint32Arg(v) }
        if let v = env["IEXL3_READ_PARTS"] { opt.read_parts = try uint32Arg(v) }
        opt.resident_bits = try uint32Arg(args[2])
        opt.cache_mib = try uint32Arg(args[3])
        opt.context = try uint32Arg(args[4])
        opt.batch = try uint32Arg(args[5])
        let prompt = try uint32Arg(args[7])
        let outputs = try uint32Arg(args[8])
        guard prompt > 0, outputs > 0, opt.context <= 65536,
              UInt64(prompt) + UInt64(outputs) - 1 <= UInt64(opt.context) else {
            throw IEXL3Failure("Invalid token counts")
        }
        if all && (outputs != 1 || args[9] == "-") {
            throw IEXL3Failure("Prefill scoring needs one output and a logit path")
        }

        let fileInput = args[6] != "-"
        let forced = fileInput && !args[6].hasPrefix("+")
        var ids = [UInt32](repeating: 9419, count: Int(prompt) + Int(outputs) - 1)
        if fileInput {
            let path = forced ? args[6] : String(args[6].dropFirst())
            let expected = forced ? ids.count : Int(prompt)
            let loaded = try readU32File(path, expectedCount: expected)
            for i in 0..<expected { ids[i] = loaded[i] }
        }

        var dumpFile: UnsafeMutablePointer<FILE>?
        if args[9] != "-" {
            guard let fp = fopen(args[9], "wb") else {
                throw IEXL3Failure("Cannot open logit output path")
            }
            dumpFile = fp
        }
        var closedDump = false
        defer { if let fp = dumpFile, !closedDump { fclose(fp) } }

        var err = IEXL3Error()
        let t0 = now()
        guard let handle = iexl3_open(args[1], args[0], opt, nil, nil, &err) else {
            throw IEXL3Failure(errorText(&err))
        }
        defer { iexl3_close(handle) }
        let loaded = now()
        let vocab = Int(iexl3_model_info(handle).vocab_size)
        var logits = (!all && dumpFile != nil) ? [Float](repeating: 0, count: vocab) : []

        var generated = [UInt32](repeating: 0, count: Int(outputs))
        var ms = [Double]()
        var rng: UInt64 = 0
        var initial = IEXL3Stats()
        var prefilled = 0.0

        for i in 0..<Int(outputs) {
            let start = now()
            if all {
                guard let dumpFile else { throw IEXL3Failure("Missing logit path") }
                let sink = ScoreSink(file: dumpFile, vocab: vocab)
                let ctx = Unmanaged.passUnretained(sink).toOpaque()
                let rc = ids.withUnsafeBufferPointer { buf in
                    iexl3_score_prompt(handle, buf.baseAddress, Int(prompt), { rawCtx, values, rows in
                        guard let rawCtx, let values else { return 1 }
                        let s = Unmanaged<ScoreSink>.fromOpaque(rawCtx).takeUnretainedValue()
                        let count = Int(rows) * s.vocab
                        if fwrite(values, MemoryLayout<Float>.size, count, s.file) != count {
                            s.failed = true
                            return 1
                        }
                        return 0
                    }, ctx, &err)
                }
                if rc != 0 || sink.failed { throw IEXL3Failure(errorText(&err)) }
            } else {
                let offset = i == 0 ? 0 : Int(prompt) + i - 1
                let count = i == 0 ? Int(prompt) : 1
                let rc: Int32 = ids.withUnsafeBufferPointer { buf in
                    if logits.isEmpty {
                        return iexl3_eval(handle, buf.baseAddress! + offset, count, nil, 0, 0, &err)
                    }
                    return logits.withUnsafeMutableBufferPointer { lbuf in
                        iexl3_eval(handle, buf.baseAddress! + offset, count, lbuf.baseAddress, lbuf.count, 0, &err)
                    }
                }
                if rc != 0 { throw IEXL3Failure(errorText(&err)) }
            }
            if iexl3_sample(handle, 0, 1, 1, &rng, &generated[i], &err) != 0 {
                throw IEXL3Failure(errorText(&err))
            }
            if i == 0 {
                initial = iexl3_stats(handle)
                prefilled = now()
            } else {
                ms.append((now() - start) * 1e3)
            }
            if !forced && i + 1 < Int(outputs) {
                ids[Int(prompt) + i] = generated[i]
            }
            if !all, let dumpFile, !logits.isEmpty {
                let written = logits.withUnsafeBufferPointer { buf in
                    fwrite(buf.baseAddress, MemoryLayout<Float>.size, buf.count, dumpFile)
                }
                guard written == logits.count else { throw IEXL3Failure("Short logit write") }
            }
        }
        let done = now()
        if let dumpFile {
            guard fclose(dumpFile) == 0 else { throw IEXL3Failure("Logit output close failed") }
            closedDump = true
        }

        let s = iexl3_stats(handle)
        ms.sort()
        let decodeS = done - prefilled
        let prefillS = prefilled - loaded
        try emitJSON([
            "load_s": loaded - t0,
            "prefill_s": prefillS,
            "prefill_tps": Double(prompt) / prefillS,
            "decode_s": decodeS,
            "decode_tps": outputs == 1 ? 0.0 : Double(outputs - 1) / decodeS,
            "p50_ms": ms.isEmpty ? 0.0 : ms[ms.count / 2],
            "p95_ms": ms.isEmpty ? 0.0 : ms[Int(Double(ms.count) * 0.95)],
            "flags": opt.flags,
            "forecast_depth": opt.forecast_depth,
            "read_parts": opt.read_parts,
            "position": s.position,
            "kv_bytes": s.kv_bytes,
            "cache_bytes": s.cache_bytes,
            "cache_slots": s.cache_slots,
            "actual_batch": s.batch,
            "native_head_bpw": Double(s.head_half_bits) * 0.5,
            "tensor_dispatches": s.tensor_dispatches,
            "resident_bits": s.resident_bits,
            "expert_bpw": Double(s.expert_half_bits) * 0.5,
            "weights": s.weights_bytes,
            "footprint": s.footprint_bytes,
            "mapped_bytes": s.mapped_bytes,
            "prepared_bytes": s.prepared_bytes,
            "reused_weights": s.reused_weights,
            "metal_allocated": s.working_bytes,
            "gpu_s": s.gpu_seconds - initial.gpu_seconds,
            "read_wait_s": s.read_wait_seconds - initial.read_wait_seconds,
            "read_bytes": s.bytes_read - initial.bytes_read,
            "prefill_read_bytes": initial.bytes_read,
            "window_rows": initial.prompt_window,
            "staging_bytes": initial.staging_bytes,
            "prefill_gpu_s": initial.gpu_seconds,
            "prefill_pager_s": initial.read_wait_seconds,
            "prefill_hits": initial.cache_hits,
            "prefill_misses": initial.cache_misses,
            "predicted_reads": s.predicted_reads - initial.predicted_reads,
            "useful_predictions": s.useful_predictions - initial.useful_predictions,
            "hits": s.cache_hits - initial.cache_hits,
            "misses": s.cache_misses - initial.cache_misses,
            "ids": generated,
        ])
    }

    static func generate(_ args: [String]) throws {
        var flags = Set<String>()
        var promptLogits: String?
        var extra = args.dropFirst(9).makeIterator()
        while let flag = extra.next() {
            if flag == "--prompt-logits", promptLogits == nil, let path = extra.next() { promptLogits = path }
            else if flag == "--preload" || flag == "--serial-prefill", flags.insert(flag).inserted {}
            else { flags.insert("") }
        }
        let preload = flags.contains("--preload")
        guard args.count >= 9, !flags.contains("") else {
            writeStderr("usage: iexl3 --bench-generate LIB MODEL BITS CACHE_MIB PROMPT.u32 LIMIT serial|mtp|pair TEMPERATURE SEED [--preload] [--serial-prefill] [--prompt-logits PATH]\n")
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
        if preload { try check(iexl3_stage_prefix(handle, nil, nil, &err)) }
        let staged = preload ? iexl3_stats(handle) : IEXL3Stats()
        let opened = preload ? now() : loaded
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
            "preload_s": opened - loaded,
            "preload_bytes": staged.bytes_read,
            "opening_experts": staged.opening_experts,
            "prompt_bytes_read": initial.bytes_read - staged.bytes_read,
            "load_s": loaded - start,
            "prefill_s": first - opened,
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
            "read_parts": opt.read_parts,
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

    static func packNG4(_ args: [String], env: [String: String]) throws {
        guard args.count == 2 else {
            writeStderr("usage: iexl3 --pack-ng4 INPUT OUTPUT\n")
            exit(2)
        }
        let report = env["IEXL3_INSTALLER_PROGRESS"] == "1"
        var reported: Int64 = 0
        try SmallTable.pack(URL(fileURLWithPath: args[0]), to: URL(fileURLWithPath: args[1])) { written in
            let percent = 95 * written / SmallTable.packed.size
            guard report, percent > reported else { return }
            print("IEXL3_STAGE packed \(percent)")
            fflush(stdout)
            reported = percent
        }
    }
}

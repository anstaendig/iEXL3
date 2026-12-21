import Foundation
import iEXL3Kit

extension Trial {


    private static func withReceipt(_ path: URL, _ code: () -> Int32) throws -> (Int32, String) {


        let file = open(path.path, O_WRONLY | O_CLOEXEC | O_CREAT | O_EXCL, 0o600)
        guard file != -1 else { throw IEXL3Failure("Cannot create the verification log.") }
        defer { close(file) }
        let original = dup(STDERR_FILENO)
        guard original != -1 else { throw IEXL3Failure("Cannot preserve diagnostics.") }
        defer { close(original) }
        fflush(nil)
        guard dup2(file, STDERR_FILENO) >= 0 else { throw IEXL3Failure("Cannot capture diagnostics.") }
        let status = code()
        fflush(nil)
        guard dup2(original, STDERR_FILENO) >= 0 else { throw IEXL3Failure("Cannot restore diagnostics.") }
        return (status, String(decoding: try Data(contentsOf: path), as: UTF8.self))
    }

    static func invoke(_ profile: Profile, cache: Int, extra: [String: String], receiptAt: URL,
                       run: (inout TFQwen4Stats) -> Int32) throws -> (TFQwen4Stats, UInt64) {
        let fast = profile == .fast
        let toggled = fast ? "1" : "0"
        var settings = [
            "ROUTED":"1","RESIDENT_Q8":"1","RESIDENT_Q8_FILE":"1","EXPERT_CACHE_MB":String(cache),
            "GPU_WARM":"1","GPU_WARM_GAP_US":"1000","EXPERT_SPLIT":"1","EXPERT_FORECAST_SRC":"1",
            "EXPERT_FORECAST":fast ? "4":"2","TG32":"3","MOE_SERIAL":"3","MOE_SERIAL_T":"1",
            "PREFILL_MACRO":fast ? "4096":"512","NOCACHE":"1",
            "QSA_FLASH16":toggled,"PREFILL_MOE_SG":toggled,
            "PREFILL_P1_WIDE":toggled,"ROUTER_SG":toggled,"PREFILL_PREFETCH":toggled
        ]
        if fast {
            settings.merge(["RESIDENT_Q4":"1","EXPERT_Q2":"1","EXPERT_Q2_FILE":Profile.q2,
                            "GEMV4_LANES":"1","Q2_WIDE":"3"]) { _, v in v }
        }
        settings.merge(extra) { _, value in value }
        let prior = ProcessInfo.processInfo.environment.filter { $0.key.hasPrefix("TF_") }
        for key in prior.keys { unsetenv(key) }
        var values = Dictionary(uniqueKeysWithValues: settings.map { ("TF_QWEN4_"+$0.key, $0.value) })
        for key in ["ANE_GEMM","MLX8_SG","MLX8_SG64","BF16_SG"] { values["TF_WO_"+key] = toggled }
        values["TF_WO_MPS_GEMM"] = "0"
        defer {
            for key in values.keys { unsetenv(key) }
            for (key,value) in prior { setenv(key, value, 1) }
        }
        for (key,value) in values {
            guard setenv(key,value,1) == 0 else { throw IEXL3Failure("Cannot configure the baseline.") }
        }
        var stats = TFQwen4Stats()
        let (status, receipt) = try withReceipt(receiptAt) { run(&stats) }
        guard status == 0, stats.error_code == 0 else {
            let detail = withUnsafeBytes(of: &stats.error_name) { String(decoding: $0.prefix { $0 != 0 }, as: UTF8.self) }
            let explanation = receipt.split(separator: "\n").filter {
                $0.contains("pipeline ") || $0.contains("qwen4 open refused") || $0.contains("error: library")
            }.prefix(3).joined(separator: "\n").prefix(600)
            throw IEXL3Failure("TensorFold returned \(status) \(detail)\n\(explanation)")
        }
        let expected = ["requested_mb=\(cache)", "nocache=1", "expert_kb=\(fast ? 960 : 1728).0",
                        "matrices=425 ", "four_bit=\(fast ? 425 : 0) "] + (fast ? ["q2_file_keys=10280"] : [])
        if let missing = expected.first(where: { !receipt.contains($0) }) {
            throw IEXL3Failure("TensorFold did not confirm \(missing).")
        }
        let stride: UInt64 = (fast ? 960 : 1728) * 1024
        let slots = (UInt64(cache) << 20) / stride
        guard receipt.contains("QWEN4_EXPERT_CACHE slots=\(slots) ") else {
            throw IEXL3Failure("TensorFold reduced the expert cache. Choose a smaller budget for both engines.")
        }
        if extra["MTP"] == "1", receipt.contains("QWEN4_MTP off:") {
            throw IEXL3Failure("TensorFold declined the requested prediction mode.")
        }
        return (stats, slots * stride)
    }
}

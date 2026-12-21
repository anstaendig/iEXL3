import Foundation
import ImageIO
import iEXL3Core

private final class VisionProgressObserver {
    let report: @Sendable (Double) -> Void
    init(_ report: @escaping @Sendable (Double) -> Void) { self.report = report }
}

public struct VisionInput: Sendable {
    public enum Format: Sendable { case bf16, fp16 }
    public let gridT, gridH, gridW, rows: Int
    public let format: Format
    let words: [UInt16]

    public static func estimatedTokens(for imageData: Data, maxPixels: Int = 589_824) -> (width: Int, height: Int, tokens: Int)? {
        guard !imageData.isEmpty,
              let source = CGImageSourceCreateWithData(imageData as CFData, nil),
              CGImageSourceGetCount(source) > 0,
              let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let rawWidth = (properties[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
              let rawHeight = (properties[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue,
              rawWidth > 0, rawHeight > 0 else {
            return nil
        }
        let orientation = (properties[kCGImagePropertyOrientation] as? NSNumber)?.uint32Value ?? 1
        let orientedWidth = (orientation >= 5 && orientation <= 8) ? rawHeight : rawWidth
        let orientedHeight = (orientation >= 5 && orientation <= 8) ? rawWidth : rawHeight
        let target = ImagePreprocessor.dimensions(width: orientedWidth, height: orientedHeight, maxPixels: maxPixels)
        return (target.width, target.height, (target.width / 32) * (target.height / 32))
    }

    public static func encode(imageData: Data, directory: URL, library: URL? = nil, maxPixels: Int = 589_824,
                              progress: @escaping @Sendable (Double) -> Void = { _ in }) throws -> VisionInput {
        let prepared = try ImagePreprocessor.prepare(imageData, maxPixels: maxPixels)
        let hidden = try Self.modelHidden(directory: directory)
        var words = [UInt16](repeating: 0, count: prepared.mergedRows * hidden)
        var e = IEXL3Error()
        let observer = VisionProgressObserver(progress)
        let code = withExtendedLifetime(observer) {
            let context = Unmanaged.passUnretained(observer).toOpaque()
            let count = words.count
            return prepared.rgb.withUnsafeBufferPointer { rgb in
                words.withUnsafeMutableBufferPointer { out in
                    iexl3_encode_image_file(directory.path, library?.path, rgb.baseAddress,
                                           UInt32(prepared.width), UInt32(prepared.height),
                                           out.baseAddress, count, { ctx, done, total in
                                               guard let ctx, total > 0 else { return 1 }
                                               Unmanaged<VisionProgressObserver>.fromOpaque(ctx).takeUnretainedValue()
                                                   .report(Double(done) / Double(total))
                                               return Task.isCancelled ? 1 : 0
                                           }, context, &e)
                }
            }
        }
        guard code == 0 else {
            if Task.isCancelled { throw CancellationError() }
            throw IEXL3Failure(String(cString: iexl3_error_text(&e)))
        }
        return try VisionInput(gridT: 1, gridH: prepared.gridH, gridW: prepared.gridW, embeddings: words, format: .fp16)
    }

    public init(gridT: Int = 1, gridH: Int, gridW: Int, embeddings: [UInt16], format: Format = .bf16) throws {
        guard gridT > 0, gridH > 0, gridW > 0, gridH.isMultiple(of: 2), gridW.isMultiple(of: 2),
              gridT <= 65536 / (gridH / 2) / (gridW / 2) else {
            throw IEXL3Failure("Expected a positive grid with even height and width that fits the context.")
        }
        rows = gridT * (gridH / 2) * (gridW / 2)
        guard embeddings.count > 0, embeddings.count % rows == 0,
              (embeddings.count / rows) % 256 == 0 else {
            throw IEXL3Failure("Expected a whole number of visual embedding values per merged patch.")
        }
        self.gridT = gridT
        self.gridH = gridH
        self.gridW = gridW
        self.format = format
        words = embeddings
    }

    static func modelHidden(directory: URL) throws -> Int {
        let data = try Data(contentsOf: directory.appendingPathComponent("config.json"))
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any] else {
            throw IEXL3Failure("Invalid config.json.")
        }
        return try modelHidden(config: root)
    }

    static func modelHidden(config root: [String: Any]) throws -> Int {
        let text = root["text_config"] as? [String: Any] ?? root
        guard let hidden = text["hidden_size"] as? Int, (256...16384).contains(hidden), hidden.isMultiple(of: 256) else {
            throw IEXL3Failure("Expected hidden_size in config.json to be a multiple of 256 up to 16384.")
        }
        return hidden
    }

    public var positionDelta: Int { max(gridT, gridH / 2, gridW / 2) - rows }
    var tokens: [UInt32] { [248053] + Array(repeating: 248056, count: rows) + [248054] }

    static func withSpans<T>(_ images: [Self], firstPad: Int,
                             _ body: ([IEXL3VisionSpan]) throws -> T) rethrows -> T {
        let data = images.count == 1 ? images[0].words : images.flatMap(\.words)
        return try data.withUnsafeBufferPointer { buffer in
            var offset = firstPad
            var index = 0
            let spans = images.map { image in
                defer { offset += image.rows + 2; index += image.words.count }
                return IEXL3VisionSpan(data: buffer.baseAddress?.advanced(by: index), elements: image.words.count,
                                      offset: UInt32(offset), grid_t: UInt32(image.gridT), grid_h: UInt32(image.gridH),
                                      grid_w: UInt32(image.gridW), format: UInt32(image.format == .bf16 ? IEXL3_VISION_BF16 : IEXL3_VISION_FP16))
            }
            return try body(spans)
        }
    }
}

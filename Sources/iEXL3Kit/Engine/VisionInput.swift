import Foundation
import ImageIO
import iEXL3Core

public struct VisionInput: Sendable {
    public enum Format: Sendable { case bf16, fp16 }
    public let gridT, gridH, gridW, rows: Int
    public let format: Format
    let words: [UInt16]

    public static func estimatedTokens(for imageData: Data, maxPixels: Int = 589_824) -> (width: Int, height: Int, tokens: Int)? {
        guard !imageData.isEmpty,
              let source = CGImageSourceCreateWithData(imageData as CFData, nil),
              let oriented = ImagePreprocessor.orientedSourceDimensions(source) else { return nil }
        let target = ImagePreprocessor.dimensions(width: oriented.width, height: oriented.height, maxPixels: maxPixels)
        return (target.width, target.height, (target.width / 32) * (target.height / 32))
    }

    public static func encode(imageData: Data, directory: URL, library: URL? = nil, maxPixels: Int = 589_824,
                              progress: @escaping @Sendable (Double) -> Void = { _ in }) throws -> VisionInput {
        let prepared = try ImagePreprocessor.prepare(imageData, maxPixels: maxPixels)
        let hidden = try Self.modelHidden(directory: directory)
        let words = try prepared.encoded(hidden: hidden, progress: progress) {
            iexl3_encode_image_file(directory.path, library?.path, $0, UInt32(prepared.width), UInt32(prepared.height),
                                   $1, $2, $3, $4, &$5)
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

import CoreGraphics
import Foundation
import ImageIO

public struct PreparedImage: Sendable {
    public let rgb: [Float]
    public let width: Int
    public let height: Int
    public var gridH: Int { height / 16 }
    public var gridW: Int { width / 16 }
    public var mergedRows: Int { (height / 32) * (width / 32) }

    public init(rgb: [Float], width: Int, height: Int) {
        self.rgb = rgb
        self.width = width
        self.height = height
    }
}

public enum ImagePreprocessor {
    private static let patchMultiple = 32
    private static let pixelLimit = 1 << 24

    private static func budget(_ maxPixels: Int) -> Int {
        min(pixelLimit, max(patchMultiple * patchMultiple, maxPixels))
    }

    public static func dimensions(
        width: Int,
        height: Int,
        maxPixels: Int = 589_824
    ) -> (width: Int, height: Int) {
        let clampedMax = budget(maxPixels)
        guard width > 0, height > 0 else {
            return (patchMultiple, patchMultiple)
        }
        let w = Double(width)
        let h = Double(height)
        let pixels = w * h
        let scaledW: Double
        let scaledH: Double
        if pixels > Double(clampedMax) {
            let beta = (pixels / Double(clampedMax)).squareRoot()
            scaledW = w / beta
            scaledH = h / beta
        } else {
            scaledW = w
            scaledH = h
        }
        let factor = Double(patchMultiple)
        var outW = max(patchMultiple, Int((scaledW / factor).rounded()) * patchMultiple)
        var outH = max(patchMultiple, Int((scaledH / factor).rounded()) * patchMultiple)
        if outW * outH > clampedMax {
            let scale = (Double(clampedMax) / Double(outW * outH)).squareRoot()
            outW = max(patchMultiple, Int(floor(Double(outW) * scale / factor)) * patchMultiple)
            outH = max(patchMultiple, Int(floor(Double(outH) * scale / factor)) * patchMultiple)
            while outW * outH > clampedMax {
                if outW >= outH && outW > patchMultiple {
                    outW -= patchMultiple
                } else if outH > patchMultiple {
                    outH -= patchMultiple
                } else {
                    break
                }
            }
        }
        return (outW, outH)
    }

    public static func prepare(
        _ data: Data,
        maxPixels: Int = 589_824
    ) throws -> PreparedImage {
        guard !data.isEmpty else {
            throw IEXL3Failure("Empty image data.")
        }
        guard let source = CGImageSourceCreateWithData(data as CFData, nil),
              CGImageSourceGetCount(source) > 0 else {
            throw IEXL3Failure("Unsupported or corrupted image data.")
        }

        let target: (width: Int, height: Int)
        let cgImage: CGImage
        if let oriented = orientedSourceDimensions(source) {
            target = dimensions(width: oriented.width, height: oriented.height, maxPixels: maxPixels)
            let options: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceShouldCacheImmediately: true,
                kCGImageSourceThumbnailMaxPixelSize: max(target.width, target.height)
            ]
            guard let decoded = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary) else {
                throw IEXL3Failure("Failed to decode image.")
            }
            cgImage = decoded
        } else {
            let options: [CFString: Any] = [
                kCGImageSourceCreateThumbnailFromImageAlways: true,
                kCGImageSourceCreateThumbnailWithTransform: true,
                kCGImageSourceShouldCacheImmediately: true,
                kCGImageSourceThumbnailMaxPixelSize: Int(Double(budget(maxPixels)).squareRoot()) * 2
            ]
            guard let decoded = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary),
                  decoded.width > 0, decoded.height > 0 else {
                throw IEXL3Failure("Failed to decode image.")
            }
            target = dimensions(width: decoded.width, height: decoded.height, maxPixels: maxPixels)
            cgImage = decoded
        }

        let colorSpace = CGColorSpace(name: CGColorSpace.sRGB) ?? CGColorSpaceCreateDeviceRGB()
        let bytesPerRow = target.width * 4
        var rgba = [UInt8](repeating: 255, count: target.height * bytesPerRow)
        let bitmapInfo = CGImageAlphaInfo.noneSkipLast.rawValue | CGBitmapInfo.byteOrder32Big.rawValue
        let drawn = rgba.withUnsafeMutableBytes { buffer -> Bool in
            guard let base = buffer.baseAddress,
                  let context = CGContext(
                    data: base,
                    width: target.width,
                    height: target.height,
                    bitsPerComponent: 8,
                    bytesPerRow: bytesPerRow,
                    space: colorSpace,
                    bitmapInfo: bitmapInfo
                  ) else {
                return false
            }
            let rect = CGRect(x: 0, y: 0, width: target.width, height: target.height)
            context.setFillColor(red: 1, green: 1, blue: 1, alpha: 1)
            context.fill(rect)
            context.interpolationQuality = .high
            context.draw(cgImage, in: rect)
            return true
        }
        guard drawn else {
            throw IEXL3Failure("Failed to render image into RGB buffer.")
        }

        let pixelCount = target.width * target.height
        let scale: Float = 2.0 / 255.0
        var rgb = [Float](repeating: 0, count: pixelCount * 3)
        rgba.withUnsafeBufferPointer { src in
            rgb.withUnsafeMutableBufferPointer { dst in
                for index in 0..<pixelCount {
                    let s = index * 4
                    let d = index * 3
                    dst[d] = Float(src[s]) * scale - 1.0
                    dst[d + 1] = Float(src[s + 1]) * scale - 1.0
                    dst[d + 2] = Float(src[s + 2]) * scale - 1.0
                }
            }
        }

        return PreparedImage(rgb: rgb, width: target.width, height: target.height)
    }

    private static func orientedSourceDimensions(_ source: CGImageSource) -> (width: Int, height: Int)? {
        guard let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any],
              let rawWidth = (properties[kCGImagePropertyPixelWidth] as? NSNumber)?.intValue,
              let rawHeight = (properties[kCGImagePropertyPixelHeight] as? NSNumber)?.intValue,
              rawWidth > 0, rawHeight > 0 else {
            return nil
        }
        let orientation = (properties[kCGImagePropertyOrientation] as? NSNumber)?.uint32Value ?? 1
        if orientation >= 5 && orientation <= 8 {
            return (rawHeight, rawWidth)
        }
        return (rawWidth, rawHeight)
    }
}

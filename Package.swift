// swift-tools-version: 6.0
import PackageDescription

let package = Package(
    name: "iEXL3",
    platforms: [.macOS(.v14), .iOS(.v18)],
    products: [
        .library(name: "iEXL3Kit", targets: ["iEXL3Kit"]),
        .executable(name: "iexl3", targets: ["iEXL3CLI"])
    ],
    targets: [
        .target(name: "iEXL3Core", publicHeadersPath: "include",
                linkerSettings: [.linkedFramework("Metal"), .linkedFramework("Foundation")]),
        .target(name: "iEXL3Kit", dependencies: ["iEXL3Core"], resources: [.process("Resources")]),
        .target(name: "iEXL3Server", dependencies: ["iEXL3Kit"]),
        .executableTarget(name: "iEXL3CLI", dependencies: ["iEXL3Server", "iEXL3Kit", "iEXL3Core"]),
        .testTarget(name: "iEXL3CLITests", dependencies: ["iEXL3Server", "iEXL3Kit"]),
        .testTarget(name: "iEXL3KitTests", dependencies: ["iEXL3Kit"], resources: [.copy("Fixtures")])
    ],
    cxxLanguageStandard: .cxx20
)

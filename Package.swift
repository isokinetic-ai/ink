// swift-tools-version: 6.0
import PackageDescription

// No unsafeFlags here: SwiftPM refuses them in packages used as remote dependencies.
let package = Package(
    name: "ink",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "Ink", targets: ["Ink"]),
        .executable(name: "ink", targets: ["InkCLI"]),
        .executable(name: "ink-server", targets: ["InkServer"]),
    ],
    targets: [
        // Inkling 2 Mini inference engine (C/Objective-C++ + Metal). See docs/INKLING.md.
        .target(
            name: "Ink",
            linkerSettings: [.linkedFramework("Metal"), .linkedFramework("Foundation")]
        ),
        .executableTarget(name: "InkCLI", dependencies: ["Ink"], path: "Sources/ink-cli"),
        // OpenAI-compatible HTTP server (chat template, sampling, SSE streaming).
        .executableTarget(name: "InkServer", dependencies: ["Ink"], path: "Sources/ink-server"),
    ]
)

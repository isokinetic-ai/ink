// swift-tools-version: 6.0
import PackageDescription

// No unsafeFlags here: SwiftPM refuses them in packages used as remote dependencies.
let package = Package(
    name: "ink",
    platforms: [.macOS(.v15)],
    products: [
        .library(name: "Ink", targets: ["Ink"]),
        .library(name: "InkServer", targets: ["InkServer"]),
        .library(name: "InkHarness", targets: ["InkHarness"]),
        .executable(name: "ink", targets: ["InkHarnessCLI"]),
        .executable(name: "ink-server", targets: ["InkServerCLI"]),
        .executable(name: "ink-tool", targets: ["InkToolCLI"]),
    ],
    targets: [
        // Inkling 2 Mini inference engine (C/Objective-C++ + Metal). See docs/INKLING.md.
        .target(
            name: "Ink",
            linkerSettings: [.linkedFramework("Accelerate"), .linkedFramework("Metal"), .linkedFramework("Foundation"), .linkedFramework("IOSurface"), .linkedFramework("IOKit")]
        ),
        // Embeddable OpenAI-compatible server C core (chat template, continuous batching, KV cache, LoRA, suffix).
        .target(
            name: "InkServerCore",
            dependencies: ["Ink"],
            linkerSettings: [.linkedFramework("IOKit"), .linkedFramework("CoreFoundation")]
        ),
        // Idiomatic Swift wrapper around InkServerCore for embedding in macOS apps.
        .target(
            name: "InkServer",
            dependencies: ["InkServerCore"]
        ),
        // Minimalist FreeHand + JavaScriptCore Code Mode agent harness (embeddable Swift library).
        .target(
            name: "InkHarness",
            dependencies: ["InkServer"],
            resources: [.embedInCode("python_session.py"), .embedInCode("ink.py"), .embedInCode("ink_commands.py"), .embedInCode("neo_prompt.txt"), .embedInCode("node_compat.js")],
            linkerSettings: [.linkedFramework("JavaScriptCore"), .linkedFramework("Foundation")]
        ),
        .executableTarget(name: "InkHarnessCLI", dependencies: ["InkHarness", "InkServer"], path: "Sources/ink-harness"),
        .executableTarget(name: "InkServerCLI", dependencies: ["InkServerCore"], path: "Sources/ink-server"),
        .executableTarget(name: "InkToolCLI", dependencies: ["Ink"], path: "Sources/ink-tool"),
    ]
)

import CryptoKit
import Foundation

/// Compile a private snapshot. No package manifests, user flags, build scripts or app execution.
enum SwiftBuildTool {
    static var schema: [String: Any] {
        ["type": "function", "function": [
            "name": "build_swift",
            "description": "Compile and link all top-level Swift files as a macOS app. Call with {}. Read compiler diagnostics, fix errors and rebuild until successful.",
            "parameters": ["type": "object", "properties": [String: String](), "additionalProperties": false] as [String: Any]
        ] as [String: Any]]
    }

    static func run(_ arguments: String, root: URL) -> JSEvalResult {
        guard let args = try? JSONDecoder().decode([String:String].self, from: Data(arguments.utf8)),
              args.isEmpty else { return .failure("build_swift takes no arguments. Use {}.") }
        let fm = FileManager.default
        let start = Date()
        let scratch = fm.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        do {
            let names = try fm.contentsOfDirectory(atPath: root.path).filter { $0.hasSuffix(".swift") }.sorted()
            guard (1...12).contains(names.count) else { return .failure("Expected 1 to 12 Swift source files.") }
            try fm.createDirectory(at: scratch, withIntermediateDirectories: false)
            defer { try? fm.removeItem(at: scratch) }
            var digest = SHA256()
            for name in names {
                let src = root.appendingPathComponent(name)
                let info = try src.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey, .fileSizeKey])
                guard name.wholeMatch(of: /[A-Za-z_][A-Za-z0-9_]*\.swift/) != nil,
                      info.isRegularFile == true, info.isSymbolicLink != true,
                      let size = info.fileSize, size <= 65536 else { return .failure("Expected small regular Swift source files.") }
                let bytes = try Data(contentsOf: src)
                guard !bytes.contains(0), String(data: bytes, encoding: .utf8) != nil else { return .failure("Invalid source encoding.") }
                try bytes.write(to: scratch.appendingPathComponent(name))
                digest.update(data: Data((name + "\0").utf8))
                digest.update(data: bytes)
                digest.update(data: Data([0]))
            }
            let path = scratch.appendingPathComponent("diagnostics.txt")
            try Data().write(to: path)
            let log = try FileHandle(forWritingTo: path)
            defer { try? log.close() }
            let p = Process()
            p.executableURL = URL(fileURLWithPath: "/usr/bin/xcrun")
            p.currentDirectoryURL = scratch
            p.arguments = ["--sdk", "macosx", "swiftc", "-parse-as-library", "-o", "DeskApp"] + names
            p.standardInput = FileHandle.nullDevice
            p.standardOutput = log
            p.standardError = log
            try p.run()
            let deadline = DispatchTime.now() + 45
            while p.isRunning && DispatchTime.now() < deadline { usleep(20_000) }
            if p.isRunning {
                p.terminate()
                return .failure("Swift build timed out.")
            }
            let file = try FileHandle(forReadingFrom: path)
            defer { try? file.close() }
            let text = String(decoding: try file.read(upToCount: 8193) ?? Data(), as: UTF8.self)
                .replacingOccurrences(of: scratch.path + "/", with: "")
            let success = p.terminationStatus == 0 && fm.isExecutableFile(atPath: scratch.appendingPathComponent("DeskApp").path)
            let hash = digest.finalize().map { String(format: "%02x", $0) }.joined()
            return JSEvalResult(stdout: String(text.prefix(4096)), value: (success ? "Build succeeded" : "Build failed") + " sha256=" + hash,
                                error: nil, elapsedSeconds: Date().timeIntervalSince(start), truncated: text.count > 4096)
        } catch { return .failure(error.localizedDescription) }
    }
}

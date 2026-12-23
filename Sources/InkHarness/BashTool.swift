import Foundation

/// A shell tool for a caller-provided Apple container. Never fall back to a host shell.
enum BashTool {
    static var schema: [String: Any] {
        ["type": "function", "function": [
            "name": "bash",
            "description": "Run a Bash command in the task workspace and return its output.",
            "parameters": ["type": "object", "properties": ["command": ["type": "string"]],
                           "required": ["command"]]
        ] as [String: Any]]
    }

    static func run(_ command: String, sandbox: JSSandbox) -> JSEvalResult {
        guard case let .appleContainer(name, workdir, binary, _, setup) = sandbox.shellBackend,
              setup == nil, !command.utf8.contains(0) else {
            return .failure("Bash requires an Apple container without a setup command and valid command text.")
        }
        let start = Date()
        let timeout = sandbox.defaultTimeoutSeconds
        let process = Process()
        process.executableURL = URL(fileURLWithPath: "/usr/bin/env")
        process.arguments = [binary, "exec", "-w", workdir, name, "/usr/bin/timeout", "-k", "1",
                             String(timeout), "/bin/bash", "-c", command]
        let pipe = Pipe()
        process.standardInput = FileHandle.nullDevice
        process.standardOutput = pipe
        process.standardError = pipe
        do { try process.run() } catch { return .failure(error.localizedDescription) }
        let reader = pipe.fileHandleForReading.fileDescriptor
        _ = fcntl(reader, F_SETFL, O_NONBLOCK)
        var bytes = Data()
        var chunk = [UInt8](repeating: 0, count: 8192)
        let cap = min(max(1, sandbox.maxOutputChars), 16_777_216)
        let deadline = DispatchTime.now() + timeout + 3
        while DispatchTime.now() < deadline {
            let count = read(reader, &chunk, chunk.count)
            if count > 0 {
                bytes.append(contentsOf: chunk.prefix(min(count, max(0, cap * 4 + 1 - bytes.count))))
            } else if !process.isRunning { break }
            else { usleep(1000) }
        }
        if process.isRunning { kill(process.processIdentifier, SIGKILL) }
        process.waitUntilExit()
        let text = String(decoding: bytes, as: UTF8.self)
        let clipped = text.count > cap || bytes.count > cap * 4
        let status = process.terminationStatus
        return JSEvalResult(stdout: String(text.prefix(cap)) + (clipped ? "\n... [truncated]" : ""),
                            value: "", error: status == 0 ? nil : "Bash exited with status \(status)",
                            elapsedSeconds: Date().timeIntervalSince(start), truncated: clipped)
    }
}

import Foundation
import InkHarness
import InkServer

private func printUsage() {
    let msg = """
    usage: ink [--server http://127.0.0.1:8080 | --model MODEL.gguf]
               [--dir WORKSPACE] [--lora NAME] [--lora-scale 1.0] [--model-name inkling-2-mini]
               [--reasoning-effort low] [--max-turns 24] [--allow-exec] [--show-reasoning]
               [-p "PROMPT"]
    """
    FileHandle.standardError.write(Data((msg + "\n").utf8))
}

private func stderrPrint(_ s: String) {
    FileHandle.standardError.write(Data((s + "\n").utf8))
}

@main
struct InkHarnessCLI {
    static func main() async {
        let args = CommandLine.arguments
        var serverURLStr = "http://127.0.0.1:8080"
        var embeddedModelPath: String? = nil
        var dirPath = FileManager.default.currentDirectoryPath
        var loraName: String? = nil
        var loraScale = 1.0
        var modelName = "inkling-2-mini"
        var effort = "low"
        var maxTurns = 24
        var allowExec = false
        var showReasoning = false
        var prompt: String? = nil

        var i = 1
        while i < args.count {
            let a = args[i]
            switch a {
            case "--server":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                serverURLStr = args[i + 1]; i += 2
            case "--model":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                embeddedModelPath = args[i + 1]; i += 2
            case "--dir":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                dirPath = args[i + 1]; i += 2
            case "--lora":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                loraName = args[i + 1]; i += 2
            case "--lora-scale":
                guard i + 1 < args.count, let v = Double(args[i + 1]) else { printUsage(); exit(2) }
                loraScale = v; i += 2
            case "--model-name":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                modelName = args[i + 1]; i += 2
            case "--reasoning-effort":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                effort = args[i + 1]; i += 2
            case "--max-turns":
                guard i + 1 < args.count, let v = Int(args[i + 1]) else { printUsage(); exit(2) }
                maxTurns = max(1, v); i += 2
            case "--allow-exec":
                allowExec = true; i += 1
            case "--show-reasoning":
                showReasoning = true; i += 1
            case "-p", "--prompt":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                prompt = args[i + 1]; i += 2
            case "-h", "--help":
                printUsage(); exit(0)
            default:
                stderrPrint("ink: unknown argument \(a)")
                printUsage(); exit(2)
            }
        }

        let workspaceURL = URL(fileURLWithPath: dirPath).standardizedFileURL
        let cfg = InkHarnessConfiguration(
            workspaceRoot: workspaceURL,
            allowExec: allowExec,
            maxTurns: maxTurns
        )

        var embedded: InkServer? = nil
        let harness: InkHarness
        if let mpath = embeddedModelPath {
            do {
                let scfg = InkServer.Configuration(
                    modelPath: mpath,
                    port: 0,
                    slots: 2,
                    suffix: true,
                    seedDirs: [workspaceURL.path]
                )
                let srv = try InkServer(configuration: scfg)
                embedded = srv
                harness = InkHarness(
                    server: srv,
                    model: modelName,
                    lora: loraName,
                    loraScale: loraScale,
                    reasoningEffort: effort,
                    configuration: cfg
                )
            } catch {
                stderrPrint("ink: failed to start embedded server: \(error.localizedDescription)")
                exit(1)
            }
        } else {
            guard let url = URL(string: serverURLStr) else {
                stderrPrint("ink: invalid --server URL: \(serverURLStr)")
                exit(2)
            }
            harness = InkHarness(
                serverURL: url,
                model: modelName,
                lora: loraName,
                loraScale: loraScale,
                reasoningEffort: effort,
                configuration: cfg
            )
        }
        defer { embedded?.stop() }

        let showR = showReasoning
        let onEvent: @Sendable (HarnessEvent) -> Void = { ev in
            switch ev {
            case .textDelta(let s):
                FileHandle.standardOutput.write(Data(s.utf8))
            case .reasoningDelta(let s):
                if showR { FileHandle.standardError.write(Data(s.utf8)) }
            case .toolCall(let turn, let code):
                let preview = code.split(separator: "\n").prefix(6).joined(separator: "\n")
                stderrPrint("\n[turn \(turn) eval_js]\n\(preview)\(code.split(separator: "\n").count > 6 ? "\n..." : "")")
            case .toolResult(let turn, let res, let meter):
                let status = res.error != nil ? "ERR: \(res.error!)" : "ok (\(String(format: "%.0f", res.elapsedSeconds * 1000)) ms)"
                stderrPrint("[turn \(turn) result: \(status)] \(meter)")
            case .turnComplete:
                break
            case .finished(_, let turns, let dt):
                FileHandle.standardOutput.write(Data("\n".utf8))
                stderrPrint("[done in \(turns) turn(s), \(String(format: "%.2f", dt))s]")
            }
        }

        if let p = prompt {
            do {
                _ = try await harness.run(prompt: p, onEvent: onEvent)
            } catch {
                stderrPrint("ink: \(error.localizedDescription)")
                exit(1)
            }
            return
        }

        // Interactive REPL
        stderrPrint("ink: workspace \(workspaceURL.path) (type /reset to clear, /quit to exit)")
        while true {
            FileHandle.standardError.write(Data("\n> ".utf8))
            guard let line = readLine(strippingNewline: true) else { break }
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            if trimmed == "/quit" || trimmed == "/exit" { break }
            if trimmed == "/reset" { harness.reset(); stderrPrint("[session reset]"); continue }
            do {
                _ = try await harness.run(prompt: trimmed, onEvent: onEvent)
            } catch {
                stderrPrint("ink: \(error.localizedDescription)")
            }
        }
    }
}

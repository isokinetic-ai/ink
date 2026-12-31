import Foundation
import InkHarness
import InkServer

private func printUsage() {
    let msg = """
    usage: ink [--server http://127.0.0.1:8080 | --model MODEL.gguf [--helper-model LARGER.gguf]]
               [--dir WORKSPACE] [--lora NAME] [--lora-scale 1.0] [--model-name inkling-2-mini]
               [--reasoning-effort low] [--reasoning-budget 1500] [--temperature 0.0] [--top-k K] [--top-p P] [--min-p P]
               [--reasoning-rewind] [--reasoning-repeat-margin M] [--tool-temperature T] [--reasoning-loop-temperature T]
               [--presence-penalty N] [--frequency-penalty N] [--seed INT] [--max-tokens 4096]
               [--ctx 32768] [--max-turns 24] [--eval-timeout 10] [--max-output-chars 8192]
               [--container NAME] [--container-workdir /testbed]
               [--container-bin container] [--container-setup CMD]
               [--python | --python-ink | --bash] [--python-root /workspace] [--add-dir FOLDER[::PATH]]...
               [--commands | --commands-network | --command-runner PROGRAM] [--native-files] [--swift-build] [--detect-repeats] [--helper-server URL [--helper-turns N] [--helper-first N] [--helper-unsure N [--helper-thinks]] [--helper-random PER_1000_TOKENS]] [--redirect-reads] [--keep-history]
               [--system-prompt-file PATH] [--extra-system TEXT | --extra-system-file PATH]
               [--trace PATH.json] [--trace-jsonl PATH.jsonl] [--task-id ID] [--suite NAME]
               [--show-reasoning] [--quiet]
               [-p "PROMPT" | --prompt-file PATH]
    Without a choice of tools, ink uses --python --native-files. --container uses Bash inside that container.
    """
    FileHandle.standardError.write(Data((msg + "\n").utf8))
}

private func stderrPrint(_ s: String) {
    FileHandle.standardError.write(Data((s + "\n").utf8))
}

/// Where to keep the prompt state that every session starts with.
private func promptCacheDir() -> String? {
    guard let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask).first else { return nil }
    let dir = caches.appendingPathComponent("ink/prompts")
    do {
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true, attributes: [.posixPermissions: 0o700])
        return dir.path
    } catch { return nil }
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
        var sampling: SamplingOptions?
        var temperature = 0.0
        var seed: Int? = nil
        var maxTokens = 4096
        var contextLimit = 32768
        var maxTurns = 24
        var evalTimeout: Double? = nil
        var maxOutputChars = 8_192
        var containerName: String? = nil
        var containerWorkdir = "/testbed"
        var containerBin = "container"
        var containerSetup: String? = nil
        var systemPromptOverride: String? = nil
        var bash = false
        var pythonBridge = false
        var python = false
        var nativeFiles = false
        var swiftBuild = false
        var redirectReads = false
        var detectRepeats = false
        var helperURL: URL?
        var helperModel: String?
        var helperTurns = 3
        var helperFirst = 0
        var helperUnsure: Int?
        var helperRandom: Double?
        var helperThinks = false
        var keepHistory = false
        var extraSystem: String? = nil
        var pythonRoot: String?
        var folders: [SharedFolder] = []
        var commands: CommandBackend?
        var tracePath: String? = nil
        var traceJSONLPath: String? = nil
        var taskId: String? = nil
        var suiteName: String? = nil
        var showReasoning = false
        var quiet = false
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
            case "--temperature":
                guard i + 1 < args.count, let v = Double(args[i + 1]) else { printUsage(); exit(2) }
                temperature = v; i += 2
            case "--reasoning-rewind":
                var options = sampling ?? SamplingOptions()
                options.reasoningRewind = true
                sampling = options
                i += 1
            case "--reasoning-budget":
                guard i + 1 < args.count, let n = Int(args[i + 1]), (0...1_000_000).contains(n) else { printUsage(); exit(2) }
                var options = sampling ?? SamplingOptions()
                options.reasoningBudget = n
                sampling = options
                i += 2
            case "--top-k":
                guard i + 1 < args.count, let k = Int(args[i + 1]), (0...Int(Int32.max)).contains(k) else {
                    printUsage(); exit(2)
                }
                var options = sampling ?? SamplingOptions()
                options.topK = k
                sampling = options
                i += 2
            case "--top-p", "--min-p", "--tool-temperature", "--reasoning-loop-temperature", "--reasoning-repeat-margin", "--presence-penalty", "--frequency-penalty":
                guard i + 1 < args.count, let v = Double(args[i + 1]), v.isFinite else { printUsage(); exit(2) }
                var options = sampling ?? SamplingOptions()
                switch args[i] {
                case "--top-p" where v > 0 && v <= 1: options.topP = v
                case "--tool-temperature" where (0...2).contains(v): options.toolTemperature = v
                case "--reasoning-repeat-margin" where v > 0 && v <= 5: options.reasoningRepeatMargin = v
                case "--reasoning-loop-temperature" where v > 0 && v <= 2: options.reasoningLoopTemperature = v
                case "--min-p" where (0...1).contains(v): options.minP = v
                case "--presence-penalty" where (-2...2).contains(v): options.presencePenalty = v
                case "--frequency-penalty" where (-2...2).contains(v): options.frequencyPenalty = v
                default: printUsage(); exit(2)
                }
                sampling = options
                i += 2
            case "--seed":
                guard i + 1 < args.count, let v = Int(args[i + 1]) else { printUsage(); exit(2) }
                seed = v; i += 2
            case "--max-tokens":
                guard i + 1 < args.count, let v = Int(args[i + 1]) else { printUsage(); exit(2) }
                maxTokens = max(1, v); i += 2
            case "--ctx":
                guard i + 1 < args.count, let v = Int(args[i + 1]) else { printUsage(); exit(2) }
                contextLimit = max(512, v); i += 2
            case "--max-turns":
                guard i + 1 < args.count, let v = Int(args[i + 1]) else { printUsage(); exit(2) }
                maxTurns = max(1, v); i += 2
            case "--eval-timeout":
                guard i + 1 < args.count, let v = Double(args[i + 1]) else { printUsage(); exit(2) }
                evalTimeout = max(1.0, v); i += 2
            case "--max-output-chars":
                guard i + 1 < args.count, let v = Int(args[i + 1]) else { printUsage(); exit(2) }
                maxOutputChars = max(512, v); i += 2
            case "--container":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                containerName = args[i + 1]; bash = true; i += 2
            case "--container-workdir":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                containerWorkdir = args[i + 1]; i += 2
            case "--container-bin":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                containerBin = args[i + 1]; i += 2
            case "--container-setup":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                containerSetup = args[i + 1]; i += 2
            case "--bash":
                bash = true; i += 1
            case "--python-ink":
                pythonBridge = true; python = true; i += 1
            case "--python":
                python = true; i += 1
            case "--add-dir":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                guard let folder = SharedFolder(args[i + 1]) else {
                    stderrPrint("ink: --add-dir \(args[i + 1]): there is no such folder, or its path can't be used"); exit(2)
                }
                folders.append(folder); i += 2
            case "--commands":
                commands = .local(network: false); i += 1
            case "--commands-network":
                commands = .local(network: true); i += 1
            case "--command-runner":
                guard i + 1 < args.count, FileManager.default.isExecutableFile(atPath: args[i + 1]) else { printUsage(); exit(2) }
                commands = .runner(args[i + 1]); i += 2
            case "--python-root":
                guard i + 1 < args.count, InkHarnessConfiguration.canNamePythonRoot(args[i + 1]) else { printUsage(); exit(2) }
                pythonRoot = args[i + 1]; i += 2
            case "--swift-build":
                swiftBuild = true; i += 1
            case "--native-files":
                nativeFiles = true; i += 1
            case "--redirect-reads":
                redirectReads = true; i += 1
            case "--helper-server":
                guard i + 1 < args.count, let url = URL(string: args[i + 1]), url.scheme != nil else { printUsage(); exit(2) }
                helperURL = url; i += 2
            case "--helper-model":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                helperModel = args[i + 1]; i += 2
            case "--helper-turns":
                guard i + 1 < args.count, let n = Int(args[i + 1]), n > 0 else { printUsage(); exit(2) }
                helperTurns = n; i += 2
            case "--helper-first":
                guard i + 1 < args.count, let n = Int(args[i + 1]), n > 0 else { printUsage(); exit(2) }
                helperFirst = n; i += 2
            case "--helper-unsure":
                guard i + 1 < args.count, let n = Int(args[i + 1]), n > 0 else { printUsage(); exit(2) }
                helperUnsure = n; i += 2
            case "--helper-thinks":
                helperThinks = true; i += 1
            case "--helper-random":
                guard i + 1 < args.count, let n = Double(args[i + 1]), n > 0 else { printUsage(); exit(2) }
                helperRandom = n; i += 2
            case "--detect-repeats":
                detectRepeats = true; i += 1
            case "--keep-history":
                keepHistory = true; i += 1
            case "--system-prompt-file":
                guard systemPromptOverride == nil else { printUsage(); exit(2) }
                guard i + 1 < args.count else { printUsage(); exit(2) }
                guard let txt = try? String(contentsOfFile: args[i + 1], encoding: .utf8) else {
                    stderrPrint("ink: cannot read --system-prompt-file \(args[i + 1])")
                    exit(2)
                }
                systemPromptOverride = txt; i += 2
            case "--extra-system":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                extraSystem = args[i + 1]; i += 2
            case "--extra-system-file":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                guard let txt = try? String(contentsOfFile: args[i + 1], encoding: .utf8) else {
                    stderrPrint("ink: cannot read --extra-system-file \(args[i + 1])")
                    exit(2)
                }
                extraSystem = txt; i += 2
            case "--trace":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                tracePath = args[i + 1]; i += 2
            case "--trace-jsonl":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                traceJSONLPath = args[i + 1]; i += 2
            case "--task-id":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                taskId = args[i + 1]; i += 2
            case "--suite":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                suiteName = args[i + 1]; i += 2
            case "--show-reasoning":
                showReasoning = true; i += 1
            case "--quiet":
                quiet = true; i += 1
            case "-p", "--prompt":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                prompt = args[i + 1]; i += 2
            case "--prompt-file":
                guard i + 1 < args.count else { printUsage(); exit(2) }
                guard let txt = try? String(contentsOfFile: args[i + 1], encoding: .utf8) else {
                    stderrPrint("ink: cannot read --prompt-file \(args[i + 1])")
                    exit(2)
                }
                prompt = txt; i += 2
            case "-h", "--help":
                printUsage(); exit(0)
            default:
                stderrPrint("ink: unknown argument \(a)")
                printUsage(); exit(2)
            }
        }

        if let opts = sampling, opts.reasoningRewind == true,
           opts.reasoningLoopTemperature != nil || opts.reasoningRepeatMargin != nil ||
           (opts.presencePenalty ?? 0) != 0 || (opts.frequencyPenalty ?? 0) != 0 {
            stderrPrint("ink: --reasoning-rewind cannot be combined with penalties or adaptive temperature")
            exit(2)
        }
        if let loop = sampling?.reasoningLoopTemperature, loop <= temperature {
            stderrPrint("ink: --reasoning-loop-temperature must exceed --temperature")
            exit(2)
        }
        let workspaceURL = URL(fileURLWithPath: dirPath).standardizedFileURL
        let shellBackend: ShellBackend
        if let cname = containerName {
            shellBackend = .appleContainer(
                name: cname,
                workdir: containerWorkdir,
                binary: containerBin,
                setupCommand: containerSetup
            )
        } else {
            shellBackend = .local
        }
        // Python and the file tools are the default, and all there is outside a container.
        if !(python || bash) { python = true; nativeFiles = true }
        if swiftBuild && (!python || !nativeFiles || bash || containerName != nil) { stderrPrint("ink: --swift-build requires local --python --native-files"); exit(2) }
        if bash && (containerName == nil || python || nativeFiles || systemPromptOverride != nil) {
            stderrPrint("ink: --bash needs --container, which cannot be combined with custom prompts, --python or --native-files")
            exit(2)
        }
        if !folders.isEmpty && (containerName != nil || !(python || nativeFiles)) {
            stderrPrint("ink: --add-dir requires --python or --native-files, without a container"); exit(2)
        }
        if commands != nil && (!python || pythonBridge) { stderrPrint("ink: --commands requires --python"); exit(2) }
        if case .local? = commands {
            // Commands see the real folders, so Python must use the same paths.
            let real = workspaceURL.resolvingSymlinksInPath().path
            guard pythonRoot == nil, folders.allSatisfy({ $0.path == $0.location.path }), InkHarnessConfiguration.canNamePythonRoot(real) else {
                stderrPrint("ink: --commands can't be used with other names for folders (--python-root, --add-dir FOLDER::PATH)"); exit(2)
            }
            pythonRoot = real
        }
        var runtime: URL?
        if python {
            guard !pythonBridge || !nativeFiles else { stderrPrint("ink: choose --python-ink or --native-files"); exit(2) }
            guard let dir = Bundle.main.executableURL?.resolvingSymlinksInPath().deletingLastPathComponent().appendingPathComponent("InkPython"),
                  FileManager.default.isExecutableFile(atPath: dir.appendingPathComponent("wasmtime").path),
                  ["python.wasm", "python312.zip"].allSatisfy({ FileManager.default.isReadableFile(atPath: dir.appendingPathComponent($0).path) }) else {
                stderrPrint("ink: the Python tool is missing its InkPython folder next to ink. Run make ink-python.")
                exit(2)
            }
            runtime = dir
        }
        var cfg = InkHarnessConfiguration(
            workspaceRoot: workspaceURL,
            shellBackend: shellBackend,
            maxTurns: maxTurns,
            evalTimeoutSeconds: evalTimeout,
            maxOutputChars: maxOutputChars,
            systemPromptOverride: systemPromptOverride,
            extraSystemPrompt: extraSystem,
            bashTool: bash,
            pythonBridge: pythonBridge,
            pythonRuntime: runtime,
            nativeFileTools: nativeFiles,
            swiftBuild: swiftBuild,
            detectRepeatedActions: detectRepeats,
            redirectReads: redirectReads
        )
        cfg.compactsHistory = !keepHistory
        if let pythonRoot { cfg.pythonRoot = pythonRoot }
        cfg.folders = folders
        cfg.commands = commands
        cfg.guardBash = ProcessInfo.processInfo.environment["INK_GUARD_BASH"] == "1"
        cfg.bootstrapBash = ProcessInfo.processInfo.environment["INK_BOOTSTRAP_BASH"] == "1"

        if let helperURL {
            let helper = OpenAIHTTPTransport(baseURL: helperURL, model: modelName, temperature: temperature, sampling: sampling, seed: seed,
                                             maxTokens: maxTokens, reasoningEffort: effort, contextLimit: contextLimit)
            helper.asksHelper = true
            cfg.helper = helper
        }
        cfg.helperTurns = helperTurns
        cfg.helperFirst = helperFirst
        cfg.helperUnsure = helperUnsure
        cfg.helperRandom = helperRandom
        cfg.helperThinks = helperThinks

        var embedded: InkServer? = nil
        let harness: InkHarness
        if let mpath = embeddedModelPath {
            do {
                let scfg = InkServer.Configuration(
                    modelPath: mpath,
                    port: 0,
                    contextLength: contextLimit,
                    slots: 2,
                    suffix: true,
                    // Reading the system prompt and tools takes seconds on a small Mac, and they rarely change.
                    cacheDir: ProcessInfo.processInfo.environment["INK_KV_DIR"] ?? promptCacheDir(),
                    cacheMaxBytes: 1 << 30,
                    suffixFile: "",   // don't carry one project's text into another
                    seedDirs: [workspaceURL.path],
                    helperPath: helperModel
                )
                let srv = try InkServer(configuration: scfg)
                embedded = srv
                harness = InkHarness(
                    server: srv,
                    model: modelName,
                    lora: loraName,
                    loraScale: loraScale,
                    temperature: temperature,
                    sampling: sampling,
                    seed: seed,
                    maxTokens: maxTokens,
                    reasoningEffort: effort,
                    contextLimit: contextLimit,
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
                temperature: temperature,
                sampling: sampling,
                seed: seed,
                maxTokens: maxTokens,
                reasoningEffort: effort,
                contextLimit: contextLimit,
                configuration: cfg
            )
        }
        defer { embedded?.stop() }

        let toolLabel = nativeFiles ? "tool" : bash ? "bash" : "eval_python"
        let showR = showReasoning
        let isQuiet = quiet
        let onEvent: @Sendable (HarnessEvent) -> Void = { ev in
            switch ev {
            case .textDelta(let s):
                if !isQuiet { FileHandle.standardOutput.write(Data(s.utf8)) }
            case .reasoningDelta(let s):
                if showR && !isQuiet { FileHandle.standardError.write(Data(s.utf8)) }
            case .toolCall(let turn, let code):
                if !isQuiet {
                    let preview = code.split(separator: "\n").prefix(6).joined(separator: "\n")
                    stderrPrint("\n[turn \(turn) \(toolLabel)]\n\(preview)\(code.split(separator: "\n").count > 6 ? "\n..." : "")")
                }
            case .toolResult(let turn, let res, let meter):
                if !isQuiet {
                    let status = res.error != nil ? "ERR: \(res.error!)" : "ok (\(String(format: "%.0f", res.elapsedSeconds * 1000)) ms)"
                    stderrPrint("[turn \(turn) result: \(status)] \(meter)")
                }
            case .turnComplete:
                break
            case .historyTrimmed(_, let facts, let before, let after):
                if !isQuiet { stderrPrint("[history trimmed: about \(before) -> \(after) tokens, \(facts) facts noted]") }
            case .turnDropped(_, let unsure):
                if !isQuiet { stderrPrint("[unsure at \(unsure) points: the larger model takes over]") }
            case .helperCalled(_, let turns, let removed):
                if !isQuiet { stderrPrint("[stuck: \(removed) repeated turns removed, the larger model takes up to \(turns)]") }
            case .finished(_, let turns, let dt):
                if !isQuiet {
                    FileHandle.standardOutput.write(Data("\n".utf8))
                    stderrPrint("[done in \(turns) turn(s), \(String(format: "%.2f", dt))s]")
                }
            }
        }

        func persistTrace(_ trace: HarnessTrace?) {
            guard let trace else { return }
            if let tp = tracePath {
                do {
                    try trace.writeJSON(to: URL(fileURLWithPath: tp))
                } catch {
                    stderrPrint("ink: failed to write trace to \(tp): \(error.localizedDescription)")
                }
            }
            if let jp = traceJSONLPath {
                do {
                    try trace.appendJSONL(to: URL(fileURLWithPath: jp))
                } catch {
                    stderrPrint("ink: failed to append trace JSONL to \(jp): \(error.localizedDescription)")
                }
            }
        }

        if let p = prompt {
            do {
                let trace = try await harness.runWithTrace(
                    prompt: p,
                    taskId: taskId,
                    suite: suiteName,
                    onEvent: onEvent
                )
                persistTrace(trace)
            } catch {
                persistTrace(harness.lastTrace)
                harness.reset()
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
                let trace = try await harness.runWithTrace(
                    prompt: trimmed,
                    taskId: taskId,
                    suite: suiteName,
                    onEvent: onEvent
                )
                persistTrace(trace)
            } catch {
                persistTrace(harness.lastTrace)
                stderrPrint("ink: \(error.localizedDescription)")
            }
        }
    }
}

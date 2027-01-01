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
               [--web] [--no-transcript] [--no-checkpoints] [--show-reasoning] [--quiet]
               [-p "PROMPT" | --prompt-file PATH | --conversation-file PATH.json]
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
        var web = false
        var checkpointing = true
        var automaticTranscript = true
        var tracePath: String? = nil
        var traceJSONLPath: String? = nil
        var taskId: String? = nil
        var suiteName: String? = nil
        var showReasoning = false
        var quiet = false
        var prompt: String? = nil
        var replay: [String]?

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
            case "--web": web = true; i += 1
            case "--no-checkpoints": checkpointing = false; i += 1
            case "--no-transcript": automaticTranscript = false; i += 1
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
                guard replay == nil, i + 1 < args.count else { printUsage(); exit(2) }
                prompt = args[i + 1]; i += 2
            case "--conversation-file":
                guard i + 1 < args.count, prompt == nil,
                      let data = try? Data(contentsOf: URL(fileURLWithPath: args[i + 1])),
                      let prompts = try? JSONDecoder().decode([String].self, from: data),
                      !prompts.isEmpty, prompts.allSatisfy({ !$0.isEmpty }) else {
                    stderrPrint("ink: --conversation-file expects a nonempty JSON array of prompts")
                    exit(2)
                }
                replay = prompts
                prompt = prompts[0]
                i += 2
            case "--prompt-file":
                guard replay == nil, i + 1 < args.count else { printUsage(); exit(2) }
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
        cfg.allowsExploration = prompt == nil || replay != nil
        cfg.allowsWebResearch = web && prompt == nil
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

        let tui = prompt == nil && Terminal.styled && !quiet
        var embedded: InkServer? = nil
        let neoPair = embeddedModelPath.map { URL(fileURLWithPath: $0).lastPathComponent }.map { $0.contains("-Full-X100-") || $0.contains("-Full-X125-") || $0.contains("-Full-U26-") } ?? false
        let asPacked = embeddedModelPath?.contains("-Full-U26-") ?? false   // 2-bit, 4-bit or both kinds of dense weights
        if neoPair {
            if !args.contains("--ctx") { contextLimit = 16384 }
            if getenv("INK_CACHE_MB") == nil { setenv("INK_RAM_MB", "2560", 0) }
        }
        func load(_ mpath: String) throws -> InkHarness {
            if neoPair {
                let override = ProcessInfo.processInfo.environment["INK_SIDECAR"] ?? ""
                for path in [mpath, override.isEmpty ? mpath + ".inkx" : override] {
                    guard FileManager.default.isReadableFile(atPath: path) else {
                        throw CocoaError(.fileReadNoSuchFile, userInfo: [NSFilePathErrorKey: path])
                    }
                }
            }
            var scfg = InkServer.Configuration(
                modelPath: mpath,
                port: 0,
                contextLength: contextLimit,
                slots: neoPair ? 1 : 2,
                suffix: !neoPair,
                denseBits: neoPair && !asPacked && getenv("INK_DENSE") == nil ? 21 : 0, // INK_DENSE_S2
                // Reading the system prompt and tools takes seconds on a small Mac, and they rarely change.
                cacheDir: ProcessInfo.processInfo.environment["INK_KV_DIR"] ?? promptCacheDir(),
                cacheMaxBytes: 1 << 30,
                suffixFile: neoPair ? nil : "",   // don't carry one project's text into another
                seedDirs: neoPair ? [] : [workspaceURL.path],
                helperPath: helperModel
            )
            scfg.suppressRequestLog = tui
            let srv = try InkServer(configuration: scfg)
            embedded = srv
            return InkHarness(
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
        }
        var harness: InkHarness
        if let mpath = embeddedModelPath {
            do { harness = try load(mpath) }
            catch { stderrPrint("ink: cannot load \(mpath): \(error.localizedDescription)"); exit(1) }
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

        var transcripts = Transcripts(path: traceJSONLPath, workspace: workspaceURL)
        var sessionID = UUID().uuidString
        var conversation = 1
        if prompt == nil && Terminal.interactive && automaticTranscript && traceJSONLPath == nil {
            do { traceJSONLPath = try transcripts.create(id: sessionID) }
            catch { stderrPrint("ink: transcript unavailable: \(error.localizedDescription)") }
        }
        let toolLabel = nativeFiles ? "tool" : bash ? "bash" : "eval_python"
        let showR = showReasoning
        let isQuiet = quiet
        let onEvent: @Sendable (HarnessEvent) -> Void = { ev in
            switch ev {
            case .textDelta(let s):
                if !isQuiet { FileHandle.standardOutput.write(Data((tui ? Terminal.safe(s) : s).utf8)) }
            case .reasoningDelta(let s):
                if showR && !isQuiet { FileHandle.standardError.write(Data((tui ? Terminal.safe(s) : s).utf8)) }
            case .toolCall(let turn, let code):
                if !isQuiet {
                    let preview = code.split(separator: "\n").prefix(6).joined(separator: "\n")
                    if code.hasPrefix("explore › ") || code.hasPrefix("research › ") {
                        stderrPrint(Terminal.tint("  ↳ " + Terminal.safe(preview), 215))
                        return
                    }
                    if tui { stderrPrint(Terminal.tint("\n  ↳ \(toolLabel) · \(turn)", 215) + "\n" + Terminal.safe(preview)); return }
                    stderrPrint("\n[turn \(turn) \(toolLabel)]\n\(preview)\(code.split(separator: "\n").count > 6 ? "\n..." : "")")
                }
            case .toolResult(let turn, let res, let meter):
                if !isQuiet {
                    let status = res.error != nil ? "ERR: \(res.error!)" : "ok (\(String(format: "%.0f", res.elapsedSeconds * 1000)) ms)"
                    if tui { stderrPrint(Terminal.tint(Terminal.safe("  \(status) · \(meter)"), res.error == nil ? 114 : 203)); return }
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

        func makeCheckpoints() -> Checkpoints? {
            guard checkpointing, prompt == nil else { return nil }
            return Checkpoints(root: workspaceURL, transcript: traceJSONLPath, json: tracePath,
                               session: sessionID, conversation: conversation)
        }
        var checkpoints = makeCheckpoints()
        var feedbackTarget: String?
        func persistTrace(_ trace: HarnessTrace?) {
            guard var trace else { return }
            if prompt == nil || replay != nil {
                trace.sessionID = sessionID
                trace.conversation = conversation
                trace.modelPath = embeddedModelPath
            }
            do {
                if let count = try checkpoints?.finish(trace), count > 0 {
                    stderrPrint("  \(count) file change(s) · /diff · /undo")
                }
            } catch { stderrPrint("Checkpoint failed: " + error.localizedDescription) }
            if let destination = traceJSONLPath ?? tracePath {
                let folder = URL(fileURLWithPath: destination).appendingPathExtension("agents")
                for var child in harness.explorations {
                    guard let id = child.explorationID else { continue }
                    child.sessionID = sessionID
                    child.conversation = conversation
                    child.modelPath = embeddedModelPath
                    do {
                        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                               attributes: [.posixPermissions: 0o700])
                        try child.writeJSON(to: folder.appendingPathComponent(id + ".json"), pretty: false)
                    } catch { stderrPrint("Cannot save exploration: " + error.localizedDescription) }
                }
            }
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
                    feedbackTarget = trace.requestID
                } catch {
                    stderrPrint("ink: failed to append trace JSONL to \(jp): \(error.localizedDescription)")
                }
            }
        }

        if let p = prompt {
            do {
                for request in replay ?? [p] {
                    let trace = try await harness.runWithTrace(
                        prompt: request,
                        taskId: taskId,
                        suite: suiteName,
                        onEvent: onEvent
                    )
                    persistTrace(trace)
                }
            } catch {
                persistTrace(harness.lastTrace)
                harness.reset()
                stderrPrint("ink: \(error.localizedDescription)")
                exit(1)
            }
            return
        }

        var terminal = Terminal()
        if tui { terminal.welcome(workspaceURL.path) }
        else { stderrPrint("ink: workspace \(workspaceURL.path) (type /help for commands)") }
        if let path = traceJSONLPath { stderrPrint("  Recording full prompts and tool results · \(path)") }
        let levels = ["none", "minimal", "low", "medium", "high", "xhigh"]
        while true {
            let flash = embeddedModelPath.map { URL(fileURLWithPath: $0).lastPathComponent.contains("-Full-X100-") } ?? false
            let label = neoPair ? (asPacked ? "Mixed · 1 to 2 bits" : flash ? "Flash · 1 bit" : "Standard · 1.25 bit")
                : embeddedModelPath.map { URL(fileURLWithPath: $0).lastPathComponent } ?? modelName
            let status = "\(label)   ·   \(effort) effort   ·   ~\(harness.estimatedContextTokens)/\(contextLimit) ctx" + (traceJSONLPath == nil ? "" : "   ·   ● REC")
            if !tui { FileHandle.standardError.write(Data("\n> ".utf8)) }
            guard let line = tui ? terminal.prompt(status) : readLine() else { break }
            let trimmed = line.trimmingCharacters(in: .whitespacesAndNewlines)
            if trimmed.isEmpty { continue }
            if trimmed == "/quit" || trimmed == "/exit" { break }
            if trimmed == "/reset" { harness.reset(); feedbackTarget = nil; conversation += 1; checkpoints = makeCheckpoints(); stderrPrint("[session reset]"); continue }
            let words = trimmed.split(whereSeparator: { $0.isWhitespace })
            switch words.first {
            case "/help":
                stderrPrint("""
                  /effort \(levels.joined(separator: "|"))  (current: \(effort))
                  /flash [on|off]  switch embedded X100/X125 and reset conversation
                  /research QUESTION  public HTTPS research (--web, search needs BRAVE_SEARCH_API_KEY)
                  /explore QUESTION  investigate workspace files read-only
                  /checkpoint  start a new eval and undo range   /diff  list changes
                  /undo  restore last file changes   /export-eval [NEW DIRECTORY] [--hidden PATH[::DEST]]... [--test COMMAND]
                  /context   /compact   /good   /bad   /note TEXT
                  /agents  show the last request’s investigations
                  /new  start a fresh transcript    /reset  clear history in this file
                  /resume  list recent transcripts   /resume NUMBER|latest|PATH  continue
                  /status     /quit    ↑↓ history   Esc+Enter newline   Ctrl+D exit
                """)
                continue
            case "/checkpoint", "/diff", "/undo", "/export-eval":
                guard let checkpoints else { stderrPrint("Checkpoints disabled by --no-checkpoints."); continue }
                do {
                    let argument = trimmed.dropFirst(words[0].count).trimmingCharacters(in: .whitespacesAndNewlines)
                    guard argument.isEmpty || words.first == "/export-eval" else {
                        stderrPrint("Usage: \(words[0])"); continue
                    }
                    switch words.first {
                    case "/checkpoint":
                        let count = try checkpoints.mark()
                        stderrPrint("New eval and undo range · \(count) tracked files")
                    case "/diff": stderrPrint(Terminal.safe(try checkpoints.diff()))
                    case "/undo":
                        let report = try checkpoints.undo()
                        feedbackTarget = nil
                        stderrPrint(Terminal.safe(report) + "\nConversation retained. Files restored on disk.")
                    default:
                        let marker = argument.range(of: #"(?<!\S)--test(?=\s|$)"#, options: .regularExpression)
                        let options = marker.map { String(argument[..<$0.lowerBound]) } ?? argument
                        let parts = options.replacingOccurrences(of: #"(?<!\S)--hidden(?=\s|$)"#, with: "\0", options: .regularExpression)
                            .components(separatedBy: "\0").map { $0.trimmingCharacters(in: .whitespacesAndNewlines) }
                        let path = parts[0]
                        let hidden = Array(parts.dropFirst())
                        if !hidden.isEmpty && (marker == nil || hidden.contains("")) {
                            throw Transcripts.Problem("Usage: /export-eval [NEW DIRECTORY] --hidden PATH[::DEST] --test COMMAND")
                        }
                        var command = marker.map { argument[$0.upperBound...].trimmingCharacters(in: .whitespacesAndNewlines) }
                        if let raw = command, let quote = raw.first, (quote == "\"" || quote == "'"),
                           raw.count >= 2, raw.last == quote, !raw.dropFirst().dropLast().contains(quote) {
                            command = String(raw.dropFirst().dropLast())
                        }
                        if let command {
                            guard !command.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty else {
                                throw Transcripts.Problem("Usage: /export-eval [NEW DIRECTORY] --test COMMAND")
                            }
                            stderrPrint("Checking test against original and finished snapshots…")
                        }
                        let folder = try checkpoints.export(to: path, test: command, hidden: hidden) { stderrPrint(Terminal.safe($0)) }
                        stderrPrint(Terminal.safe("Exported automation pack · " + folder.path + "\nReview prompts and workspace files before sharing."))
                    }
                } catch { stderrPrint(Terminal.safe(error.localizedDescription)) }
                continue
            case "/context", "/compact":
                let before = harness.estimatedContextTokens
                if words.first == "/compact" { harness.compact() }
                let used = harness.estimatedContextTokens
                let bars = min(20, Int(20.0 * Double(used) / Double(max(1, contextLimit))))
                let bar = String(repeating: "█", count: bars) + String(repeating: "░", count: 20 - bars)
                let change = words.first == "/compact" ? " (was ~\(before))" : ""
                stderrPrint(Terminal.tint(bar) + " ~\(used)/\(contextLimit) tokens\(change) · \(harness.messages.count) active / \(harness.fullMessages.count) full messages")
                continue
            case "/good", "/bad", "/note":
                guard let path = traceJSONLPath, let target = feedbackTarget else {
                    stderrPrint("Feedback requires a recorded request."); continue
                }
                let kind = String(words[0].dropFirst())
                let note = trimmed.dropFirst(words[0].count).trimmingCharacters(in: .whitespacesAndNewlines)
                if kind == "note" && note.isEmpty { stderrPrint("Usage: /note TEXT"); continue }
                do {
                    try Transcripts.feedback(path: path, request: target, kind: kind, note: note)
                    stderrPrint("Saved feedback · " + kind)
                } catch { stderrPrint("Feedback failed: " + error.localizedDescription) }
                continue
            case "/research", "/explore":
                if words.first == "/research" && !web { stderrPrint("Start Ink with --web to enable public HTTPS research."); continue }
                if words.count < 2 { stderrPrint("Usage: \(words[0]) QUESTION"); continue }
            case "/agents":
                if harness.explorations.isEmpty { stderrPrint("No investigations on the last request.") }
                for child in harness.explorations {
                    stderrPrint(Terminal.safe("  \(child.prompt) · \(child.summary.toolCallsCount) calls · \(child.summary.peakContextTokens) peak tokens\n" + (child.error ?? child.finalAnswer)))
                }
                continue
            case "/new":
                do {
                    let id = UUID().uuidString
                    let path = try transcripts.create(id: id)
                    harness.reset()
                    terminal = Terminal()
                    feedbackTarget = nil
                    conversation = 1
                    sessionID = id
                    traceJSONLPath = path
                    checkpoints = makeCheckpoints()
                    stderrPrint("New transcript · " + path)
                } catch { stderrPrint("Cannot create transcript: \(error.localizedDescription)") }
                continue
            case "/resume":
                do {
                    let argument = trimmed.dropFirst("/resume".count).trimmingCharacters(in: .whitespaces)
                    if argument.isEmpty {
                        let rows = try transcripts.recent()
                        for row in rows { stderrPrint(Terminal.safe(row)) }
                        stderrPrint(rows.isEmpty ? "No transcripts for this workspace. Try /resume PATH."
                                    : "Continue with /resume NUMBER or /resume PATH.")
                        continue
                    }
                    let file = try transcripts.resolve(argument)
                    let saved = try transcripts.snapshot(file)
                    guard FileManager.default.isWritableFile(atPath: file.path) else {
                        throw Transcripts.Problem("Transcript is read-only.")
                    }
                    harness.resume(from: saved)
                    terminal = Terminal()
                    sessionID = saved.sessionID ?? UUID().uuidString
                    feedbackTarget = saved.requestID
                    conversation = saved.conversation ?? 1
                    traceJSONLPath = file.path
                    checkpoints = makeCheckpoints()
                    stderrPrint(Terminal.safe("Resumed · " + file.path + "\n  › " + String(saved.prompt.prefix(240))))
                    if !saved.finalAnswer.isEmpty { stderrPrint(Terminal.safe(String(saved.finalAnswer.prefix(600)))) }
                    stderrPrint("Using current model and effort. Tool runtime restarted. Recording to this transcript.")
                } catch { stderrPrint(Terminal.safe("Cannot resume: " + error.localizedDescription)) }
                continue
            case "/status":
                stderrPrint(status + "\n  " + (embeddedModelPath ?? serverURLStr) + "\n  JSONL: " + (traceJSONLPath ?? "off"))
                continue
            case "/effort":
                guard words.count == 2, levels.contains(String(words[1])) else {
                    stderrPrint("Effort: \(effort) · /effort " + levels.joined(separator: "|")); continue
                }
                effort = String(words[1])
                (harness.transport as? OpenAIHTTPTransport)?.reasoningEffort = effort
                stderrPrint("Effort: \(effort)")
                continue
            case "/flash":
                guard neoPair, !asPacked, let current = embeddedModelPath, (ProcessInfo.processInfo.environment["INK_SIDECAR"] ?? "").isEmpty else {
                    stderrPrint("Flash requires --model with paired Full-X100 / Full-X125 files and no INK_SIDECAR override."); continue
                }
                guard words.count == 1 || (words.count == 2 && ["on", "off"].contains(words[1])) else {
                    stderrPrint("Usage: /flash [on|off]"); continue
                }
                if words.count == 2 && (words[1] == "on") == flash { stderrPrint(status); continue }
                let url = URL(fileURLWithPath: current)
                let name = url.lastPathComponent.replacingOccurrences(of: flash ? "-Full-X100-" : "-Full-X125-",
                                                          with: flash ? "-Full-X125-" : "-Full-X100-")
                let target = url.deletingLastPathComponent().appendingPathComponent(name).path
                if let missing = [target, target + ".inkx"].first(where: { !FileManager.default.isReadableFile(atPath: $0) }) {
                    stderrPrint("Cannot switch: missing \(missing)"); continue
                }
                stderrPrint("Starting a new conversation with \(target)…")
                feedbackTarget = nil
                embedded?.stop()
                conversation += 1
                checkpoints = makeCheckpoints()
                do {
                    harness = try load(target)
                    embeddedModelPath = target
                } catch {
                    stderrPrint("Switch failed: \(error.localizedDescription). Reloading previous model.")
                    do { harness = try load(current) }
                    catch { stderrPrint("Reload failed: \(error.localizedDescription)"); exit(1) }
                }
                continue
            default: break
            }
            feedbackTarget = nil
            let agent = words.first == "/explore" || words.first == "/research"
            if !agent {
                do { try checkpoints?.begin() }
                catch { stderrPrint("Request will run without a checkpoint: " + error.localizedDescription) }
            }
            if tui { stderrPrint(Terminal.tint(agent ? "  ◆ " + words[0].dropFirst().capitalized : "  ◆ Ink")) }
            do {
                let trace = try await harness.runWithTrace(
                    prompt: agent ? String(words[0]) + " " + trimmed.dropFirst(words[0].count).trimmingCharacters(in: .whitespacesAndNewlines) : trimmed,
                    taskId: taskId,
                    suite: suiteName,
                    onEvent: onEvent
                )
                persistTrace(trace)
                if tui {
                    let stats = (agent ? harness.explorations.last?.summary : nil) ?? trace.summary
                    stderrPrint(Terminal.tint("  \(stats.totalCompletionTokens) tokens · \(String(format: "%.1f", stats.meanTokensPerSecond)) tok/s · \(stats.toolCallsCount) calls · \(stats.exitReason)", 111))
                }
            } catch {
                persistTrace(harness.lastTrace)
                stderrPrint("ink: \(error.localizedDescription)")
            }
        }
    }
}

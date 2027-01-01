import Foundation
import InkHarness

struct Transcripts {
    let folder: URL
    let workspace: URL
    private(set) var choices: [URL] = []

    init(path: String?, workspace: URL) {
        folder = path.map { URL(fileURLWithPath: $0).deletingLastPathComponent() }
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".ink/transcripts")
        self.workspace = workspace.resolvingSymlinksInPath()
    }

    func create(id: String) throws -> String {
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true,
                                                attributes: [.posixPermissions: 0o700])
        let file = folder.appendingPathComponent(id + ".jsonl")
        let fd = open(file.path, O_CREAT | O_EXCL | O_WRONLY, 0o600)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        close(fd)
        return file.path
    }

    struct Problem: LocalizedError {
        let errorDescription: String?
        init(_ message: String) { errorDescription = message }
    }

    // Each row already contains both histories. Decode only the last snapshot.
    func snapshot(_ file: URL) throws -> HarnessTrace {
        guard file.pathExtension == "jsonl",
              try file.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true else {
            throw Problem("Choose an Ink .jsonl file.")
        }
        let data = try Data(contentsOf: file, options: .mappedIfSafe)
        guard data.last == 10 else { throw Problem("Empty or incomplete transcript.") }
        let body = data.dropLast()
        let start = body.lastIndex(of: 10).map { $0 + 1 } ?? 0
        let trace = try JSONDecoder().decode(HarnessTrace.self, from: body[start...])
        guard trace.schemaVersion == 1, trace.messages.first?.role == "system",
              trace.fullMessages.first?.role == "system" else { throw Problem("Invalid Ink history.") }
        guard URL(fileURLWithPath: trace.workspaceRoot).resolvingSymlinksInPath().path == workspace.path else {
            throw Problem("Different workspace. Open Ink with --dir " + trace.workspaceRoot)
        }
        return trace
    }

    mutating func recent() throws -> [String] {
        choices = []
        guard FileManager.default.fileExists(atPath: folder.path) else { return [] }
        let files = try FileManager.default.contentsOfDirectory(at: folder,
            includingPropertiesForKeys: [.contentModificationDateKey, .isRegularFileKey], options: .skipsHiddenFiles)
        let sorted = files.filter { $0.pathExtension == "jsonl" && !$0.lastPathComponent.hasSuffix(".feedback.jsonl") }.map {
            ($0, (try? $0.resourceValues(forKeys: [.contentModificationDateKey]).contentModificationDate) ?? .distantPast)
        }.sorted { $0.1 > $1.1 }
        var rows = [String]()
        for (file, date) in sorted {
            guard let trace = try? snapshot(file) else { continue }
            choices.append(file)
            let title = trace.prompt.split(whereSeparator: { $0.isWhitespace }).joined(separator: " ").prefix(60)
            rows.append("  \(choices.count)  \(date.formatted())  \(title)  ·  \(file.lastPathComponent.prefix(8))")
            if choices.count == 10 { break }
        }
        return rows
    }

    mutating func resolve(_ argument: String) throws -> URL {
        if argument == "latest" { _ = try recent() }
        if let number = argument == "latest" ? 1 : Int(argument) {
            guard number > 0, number <= choices.count else { throw Problem("Use /resume to list available transcripts.") }
            return choices[number - 1]
        }
        return URL(fileURLWithPath: (argument as NSString).expandingTildeInPath)
    }
}

extension Transcripts {
    static func feedback(path: String, request: String, kind: String, note: String) throws {
        let file = URL(fileURLWithPath: path + ".feedback.jsonl")
        let record = ["request_id": request, "kind": kind, "note": note,
                      "created_at": ISO8601DateFormatter().string(from: Date())]
        var data = try JSONEncoder().encode(record)
        data.append(10)
        let fd = open(file.path, O_CREAT | O_WRONLY | O_APPEND | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO) }
        let handle = FileHandle(fileDescriptor: fd, closeOnDealloc: true)
        try handle.write(contentsOf: data)
    }
}

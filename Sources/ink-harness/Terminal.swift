import Foundation
import Darwin

struct Terminal {
    static let interactive = isatty(STDIN_FILENO) == 1 && isatty(STDERR_FILENO) == 1 && isatty(STDOUT_FILENO) == 1
    static let styled = interactive && getenv("TERM").map { String(cString: $0) } != "dumb"
    private static let color = styled && getenv("NO_COLOR") == nil
    static func tint(_ text: String, _ code: Int = 81) -> String {
        color ? "\u{1b}[38;5;\(code)m\(text)\u{1b}[0m" : text
    }
    static func safe(_ text: String) -> String {
        String(text.unicodeScalars.filter { $0 == "\n" || $0 == "\t" || !CharacterSet.controlCharacters.contains($0) })
    }
    private func write(_ text: String) {
        FileHandle.standardError.write(Data(text.utf8))
    }
    private var columns: Int {
        var size = winsize()
        return ioctl(STDERR_FILENO, TIOCGWINSZ, &size) == 0 ? Int(size.ws_col) : 80
    }
    func welcome(_ workspace: String) {
        let logo = [
            "              ▄█▀", "           ▄██▀", "         ▄█▀╱", "        ╱ ╱",
            "    ╭──╱─╱──╮", "    ╰┬─────┬╯", "   ╭─╯     ╰─╮", "   │ ░██████ │", "   ╰─────────╯"
        ]
        let pad = String(repeating: " ", count: max(0, (min(96, columns) - 36) / 2))
        write("\n")
        for (i, row) in logo.enumerated() {
            let label = i == 5 ? "     I N K" : i == 7 ? "  local coding" : ""
            write(pad + Self.tint(row, i < 4 ? 215 : i < 7 ? 81 : 111) + label + "\n")
        }
        write("\n  " + Self.safe(workspace) + "\n  /new   /resume   /effort   /flash   /help   /quit\n")
    }

    private var history: [String] = []
    mutating func prompt(_ status: String) -> String? {
        write("\n  " + Self.tint(Self.safe(status), 111) + "\n")
        let width = min(columns - 1, 96)
        var saved = termios()
        guard width >= 16, tcgetattr(0, &saved) == 0 else { write("> "); return readLine() }
        var mode = saved
        mode.c_lflag &= ~tcflag_t(ECHO | ICANON | ISIG | IEXTEN)
        mode.c_iflag &= ~tcflag_t(IXON | ICRNL)
        guard tcsetattr(0, TCSANOW, &mode) == 0 else { write("> "); return readLine() }
        defer {
            tcsetattr(0, TCSANOW, &saved)
            write("\u{1b}[?2004l")
        }
        let rule = String(repeating: "─", count: width - 2)
        write("\u{1b}[?2004h" + Self.tint("╭" + rule + "╮") + "\n\n" + Self.tint("╰" + rule + "╯") + "\u{1b}[1A")
        var line = [Character]()
        var cursor = 0, index = history.count
        var draft = ""
        func draw() {
            // Scroll horizontally in terminal cells, keeping the insertion point visible.
            var left = "", right = "", used = 0
            for c in line.prefix(cursor).reversed() {
                let n = cells(c)
                if used + n > width - 7 { break }
                used += n
                left.append(c)
            }
            let column = 5 + used
            for c in line.dropFirst(cursor) {
                let n = cells(c)
                if used + n > width - 6 { break }
                used += n
                right.append(c)
            }
            let visible = (String(left.reversed()) + right).replacingOccurrences(of: "\t", with: " ").replacingOccurrences(of: "\n", with: "↵")
            write("\r\u{1b}[2K" + Self.tint("│ › ") + visible + "\u{1b}[\(width)G" + Self.tint("│") + "\u{1b}[\(column)G")
        }
        func byte() -> UInt8? {
            var b: UInt8 = 0
            return read(0, &b, 1) == 1 ? b : nil
        }
        func insert(_ s: String) {
            line.insert(contentsOf: s, at: cursor)
            cursor += s.count
        }
        func finish() {
            write("\r\u{1b}[1A\u{1b}[J")
        }
        while true {
            draw()
            guard let b = byte() else { finish(); return nil }
            switch b {
            case 3: finish(); return ""
            case 4 where line.isEmpty: finish(); return nil
            case 10, 13:
                finish()
                let text = String(line)
                if !text.isEmpty {
                    if history.last != text { history.append(text) }
                    write(Self.tint("  › ") + text + "\n")
                }
                return text
            case 1: cursor = 0
            case 5: cursor = line.count
            case 2: cursor = max(0, cursor - 1)
            case 6: cursor = min(line.count, cursor + 1)
            case 8, 127:
                if cursor > 0 { cursor -= 1; line.remove(at: cursor) }
            case 4:
                if cursor < line.count { line.remove(at: cursor) }
            case 21: line.removeFirst(cursor); cursor = 0
            case 11: line.removeLast(line.count - cursor)
            case 27:
                var fd = pollfd(fd: 0, events: Int16(POLLIN), revents: 0)
                guard poll(&fd, 1, 60) > 0, let next = byte() else { continue }
                if next == 13 { insert("\n"); continue }
                guard next == 91 || next == 79 else { continue }
                var seq = ""
                while seq.count < 16, poll(&fd, 1, 100) > 0, let c = byte() {
                    seq.append(Character(UnicodeScalar(c)))
                    if c >= 64 { break }
                }
                switch seq {
                case "A", "B":
                    if index == history.count { draft = String(line) }
                    index = min(history.count, max(0, index + (seq == "A" ? -1 : 1)))
                    line = Array(index == history.count ? draft : history[index])
                    cursor = line.count
                case "C": cursor = min(line.count, cursor + 1)
                case "D": cursor = max(0, cursor - 1)
                case "H": cursor = 0
                case "F": cursor = line.count
                case "3~" where cursor < line.count: line.remove(at: cursor)
                case "200~":
                    var bytes = [UInt8]()
                    let end = Array("\u{1b}[201~".utf8)
                    while !bytes.suffix(end.count).elementsEqual(end) {
                        guard let c = byte(), c != 3 else { finish(); return "" }
                        bytes.append(c)
                    }
                    let s = String(decoding: bytes.dropLast(end.count), as: UTF8.self)
                    insert(Self.safe(s.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")))
                default: break
                }
            case 32...255:
                var bytes = [b]
                let length = b < 192 ? 1 : b < 224 ? 2 : b < 240 ? 3 : 4
                while bytes.count < length, let c = byte() { bytes.append(c) }
                insert(Self.safe(String(decoding: bytes, as: UTF8.self)))
            default: break
            }
        }
    }

    private func cells(_ c: Character) -> Int {
        if c == "\t" { return 1 }
        return max(1, Int(wcwidth(wchar_t(c.unicodeScalars.first!.value))))
    }
}

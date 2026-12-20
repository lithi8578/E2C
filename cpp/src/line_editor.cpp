#include "line_editor.hpp"

#include "utf8.hpp"

#include <cerrno>
#include <cstdint>
#include <iostream>
#include <poll.h>
#include <sys/ioctl.h>
#include <termios.h>
#include <unistd.h>

namespace e2c {

namespace {

constexpr int kInFd = STDIN_FILENO;
constexpr int kOutFd = STDERR_FILENO; // the REPL prompt has always lived on stderr
constexpr size_t kMaxHistory = 500;

uint32_t decode_codepoint(std::string_view s, size_t i, size_t len) {
    auto b = [&](size_t k) { return static_cast<uint32_t>(static_cast<unsigned char>(s[i + k])); };
    switch (len) {
        case 2: return ((b(0) & 0x1Fu) << 6) | (b(1) & 0x3Fu);
        case 3: return ((b(0) & 0x0Fu) << 12) | ((b(1) & 0x3Fu) << 6) | (b(2) & 0x3Fu);
        case 4: return ((b(0) & 0x07u) << 18) | ((b(1) & 0x3Fu) << 12) | ((b(2) & 0x3Fu) << 6) | (b(3) & 0x3Fu);
        default: return b(0);
    }
}

size_t codepoint_width(uint32_t cp) {
    if (cp < 0x20 || cp == 0x7F) return 0;
    if ((cp >= 0x0300 && cp <= 0x036F) || (cp >= 0x200B && cp <= 0x200F) || (cp >= 0xFE00 && cp <= 0xFE0F)) {
        return 0; // combining marks / zero-width / variation selectors
    }
    if ((cp >= 0x1100 && cp <= 0x115F) || (cp >= 0x2E80 && cp <= 0x303E) || (cp >= 0x3041 && cp <= 0x33FF) ||
        (cp >= 0x3400 && cp <= 0x4DBF) || (cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0xA000 && cp <= 0xA4CF) ||
        (cp >= 0xAC00 && cp <= 0xD7A3) || (cp >= 0xF900 && cp <= 0xFAFF) || (cp >= 0xFE30 && cp <= 0xFE4F) ||
        (cp >= 0xFF00 && cp <= 0xFF60) || (cp >= 0xFFE0 && cp <= 0xFFE6) || (cp >= 0x1F300 && cp <= 0x1F64F) ||
        (cp >= 0x1F900 && cp <= 0x1F9FF) || (cp >= 0x20000 && cp <= 0x3FFFD)) {
        return 2;
    }
    return 1;
}

void write_all(std::string_view s) {
    while (!s.empty()) {
        ssize_t n = ::write(kOutFd, s.data(), s.size());
        if (n < 0) {
            if (errno == EINTR) continue;
            return;
        }
        s.remove_prefix(static_cast<size_t>(n));
    }
}

int read_byte() {
    unsigned char c = 0;
    while (true) {
        ssize_t n = ::read(kInFd, &c, 1);
        if (n == 1) return c;
        if (n < 0 && errno == EINTR) continue;
        return -1;
    }
}

// True when more keystrokes are already waiting (fast typing or a paste): the redraw, and the
// preview decode it triggers, can be skipped until the input queue drains.
bool input_pending() {
    pollfd pfd{kInFd, POLLIN, 0};
    return ::poll(&pfd, 1, 0) > 0 && (pfd.revents & POLLIN) != 0;
}

size_t terminal_columns() {
    winsize ws{};
    if (ioctl(kOutFd, TIOCGWINSZ, &ws) == 0 && ws.ws_col > 0) return ws.ws_col;
    return 80;
}

size_t prev_char_start(const std::string& s, size_t pos) {
    if (pos == 0) return 0;
    --pos;
    while (pos > 0 && (static_cast<unsigned char>(s[pos]) & 0xC0u) == 0x80u) --pos;
    return pos;
}

size_t next_char_end(const std::string& s, size_t pos) {
    if (pos >= s.size()) return s.size();
    size_t len = utf8_char_byte_len(static_cast<unsigned char>(s[pos]));
    return std::min(s.size(), pos + len);
}

bool is_word_byte(char c) { return c != ' ' && c != '\t'; }

class RawMode {
public:
    RawMode() {
        if (tcgetattr(kInFd, &orig_) != 0) return;
        termios raw = orig_;
        raw.c_iflag &= ~static_cast<tcflag_t>(BRKINT | ICRNL | INPCK | ISTRIP | IXON);
        raw.c_lflag &= ~static_cast<tcflag_t>(ECHO | ICANON | IEXTEN | ISIG);
        raw.c_cc[VMIN] = 1;
        raw.c_cc[VTIME] = 0;
        // TCSANOW (not TCSAFLUSH) so pasted / typed-ahead input is not discarded.
        ok_ = tcsetattr(kInFd, TCSANOW, &raw) == 0;
    }
    ~RawMode() {
        if (ok_) tcsetattr(kInFd, TCSANOW, &orig_);
    }
    RawMode(const RawMode&) = delete;
    RawMode& operator=(const RawMode&) = delete;
    bool ok() const { return ok_; }

private:
    termios orig_{};
    bool ok_ = false;
};

struct EditState {
    std::string_view prompt;
    std::string buf;
    size_t pos = 0;          // byte offset of the cursor, always on a char boundary
    size_t cursor_row = 0;   // rows between the prompt's first row and the cursor (as last drawn)
    const PreviewFn* preview = nullptr;

    // Redraws the prompt + buffer, then (optionally) the preview lines below it, and puts the
    // cursor back. Everything under the prompt is erased first with ESC[J, so stale preview
    // rows from the previous draw disappear too.
    void refresh(bool with_preview = true) {
        const size_t cols = terminal_columns();
        const size_t total = utf8_display_width(prompt) + utf8_display_width(buf);
        const size_t at = utf8_display_width(prompt) + utf8_display_width(std::string_view(buf).substr(0, pos));

        std::string out;
        if (cursor_row > 0) out += "\x1b[" + std::to_string(cursor_row) + "A";
        out += "\r\x1b[J";
        out.append(prompt);
        out.append(buf);

        const size_t end_row = total / cols;
        if (total > 0 && total % cols == 0) {
            out += "\r\n"; // terminal leaves the cursor in a pending-wrap state; force the new row
        }

        size_t bottom_row = end_row; // row the terminal cursor is on after everything is written
        if (with_preview && preview != nullptr && *preview) {
            std::vector<std::string> lines;
            try {
                lines = (*preview)(buf, pos);
            } catch (...) {
                lines.clear(); // a failing preview must never break line editing
            }
            for (const auto& line : lines) {
                const size_t w = utf8_display_width(line);
                out += "\r\n\x1b[0m";
                out += line;
                out += "\x1b[0m";
                bottom_row += 1 + (w == 0 ? 0 : (w - 1) / cols);
            }
        }

        const size_t target_row = at / cols;
        const size_t target_col = at % cols;
        if (bottom_row > target_row) out += "\x1b[" + std::to_string(bottom_row - target_row) + "A";
        out += "\r";
        if (target_col > 0) out += "\x1b[" + std::to_string(target_col) + "C";
        cursor_row = target_row;
        write_all(out);
    }

    void insert(std::string_view bytes) {
        buf.insert(pos, bytes);
        pos += bytes.size();
    }
};

std::optional<std::string> read_line_fallback(std::string_view prompt) {
    std::cerr << prompt << std::flush;
    std::string line;
    if (!std::getline(std::cin, line)) return std::nullopt;
    if (!line.empty() && line.back() == '\r') line.pop_back();
    return line;
}

} // namespace

size_t utf8_display_width(std::string_view s) {
    size_t width = 0;
    size_t i = 0;
    while (i < s.size()) {
        if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[') { // CSI: ESC [ params final
            i += 2;
            while (i < s.size() && !(s[i] >= 0x40 && s[i] <= 0x7E)) ++i;
            ++i;
            continue;
        }
        size_t len = utf8_char_byte_len(static_cast<unsigned char>(s[i]));
        if (i + len > s.size()) len = s.size() - i;
        width += codepoint_width(decode_codepoint(s, i, len));
        i += len;
    }
    return width;
}

void LineEditor::add_history(const std::string& line) {
    if (line.empty()) return;
    if (!history_.empty() && history_.back() == line) return;
    history_.push_back(line);
    if (history_.size() > kMaxHistory) history_.erase(history_.begin());
}

std::optional<std::string> LineEditor::read_line(std::string_view prompt) {
    if (!isatty(kInFd) || !isatty(kOutFd)) return read_line_fallback(prompt);

    RawMode raw;
    if (!raw.ok()) return read_line_fallback(prompt);

    EditState st;
    st.prompt = prompt;
    st.preview = &preview_;
    size_t hist_idx = history_.size();
    std::string scratch; // the line being edited before browsing history

    auto load_history = [&](size_t idx) {
        st.buf = (idx == history_.size()) ? scratch : history_[idx];
        st.pos = st.buf.size();
    };
    auto history_up = [&] {
        if (hist_idx == 0) return;
        if (hist_idx == history_.size()) scratch = st.buf;
        load_history(--hist_idx);
    };
    auto history_down = [&] {
        if (hist_idx < history_.size()) load_history(++hist_idx);
    };

    st.refresh();
    while (true) {
        int c = read_byte();
        if (c < 0) {
            write_all("\r\n");
            return std::nullopt;
        }

        switch (c) {
            case '\r':
            case '\n':
                st.pos = st.buf.size();
                st.refresh(/*with_preview=*/false); // the preview is transient: leave only the input
                write_all("\r\n");
                return st.buf;

            case 0x03: // Ctrl+C: discard the line; on an empty line, quit
                write_all("^C\r\n");
                if (st.buf.empty()) return std::nullopt;
                st.buf.clear();
                st.pos = 0;
                st.cursor_row = 0;
                hist_idx = history_.size();
                scratch.clear();
                break;

            case 0x04: // Ctrl+D: EOF on empty line, else delete under cursor
                if (st.buf.empty()) {
                    write_all("\r\n");
                    return std::nullopt;
                }
                st.buf.erase(st.pos, next_char_end(st.buf, st.pos) - st.pos);
                break;

            case 0x7F:
            case 0x08: { // Backspace
                size_t start = prev_char_start(st.buf, st.pos);
                st.buf.erase(start, st.pos - start);
                st.pos = start;
                break;
            }

            case 0x01: st.pos = 0; break;                                   // Ctrl+A
            case 0x05: st.pos = st.buf.size(); break;                       // Ctrl+E
            case 0x02: st.pos = prev_char_start(st.buf, st.pos); break;     // Ctrl+B
            case 0x06: st.pos = next_char_end(st.buf, st.pos); break;       // Ctrl+F
            case 0x15: st.buf.erase(0, st.pos); st.pos = 0; break;          // Ctrl+U
            case 0x0B: st.buf.erase(st.pos); break;                         // Ctrl+K
            case 0x17: { // Ctrl+W: delete previous word
                size_t p = st.pos;
                while (p > 0 && !is_word_byte(st.buf[p - 1])) --p;
                while (p > 0 && is_word_byte(st.buf[p - 1])) --p;
                st.buf.erase(p, st.pos - p);
                st.pos = p;
                break;
            }
            case 0x0C: // Ctrl+L
                write_all("\x1b[H\x1b[2J");
                st.cursor_row = 0;
                break;
            case 0x10: history_up(); break;   // Ctrl+P
            case 0x0E: history_down(); break; // Ctrl+N
            case 0x1B: { // escape sequence: arrows, Home/End, Delete, ...
                std::string seq;
                int c1 = read_byte();
                if (c1 < 0) break;
                seq.push_back(static_cast<char>(c1));
                if (c1 == '[') {
                    while (true) {
                        int cn = read_byte();
                        if (cn < 0) break;
                        seq.push_back(static_cast<char>(cn));
                        if (cn >= 0x40 && cn <= 0x7E) break;
                    }
                } else if (c1 == 'O') {
                    int cn = read_byte();
                    if (cn >= 0) seq.push_back(static_cast<char>(cn));
                }

                if (seq == "[A" || seq == "OA") {
                    history_up();
                } else if (seq == "[B" || seq == "OB") {
                    history_down();
                } else if (seq == "[C" || seq == "OC") {
                    st.pos = next_char_end(st.buf, st.pos);
                } else if (seq == "[D" || seq == "OD") {
                    st.pos = prev_char_start(st.buf, st.pos);
                } else if (seq == "[H" || seq == "OH" || seq == "[1~" || seq == "[7~") {
                    st.pos = 0;
                } else if (seq == "[F" || seq == "OF" || seq == "[4~" || seq == "[8~") {
                    st.pos = st.buf.size();
                } else if (seq == "[3~") {
                    st.buf.erase(st.pos, next_char_end(st.buf, st.pos) - st.pos);
                }
                // any other escape sequence (F-keys, Ctrl+arrows, ...) is ignored
                break;
            }

            default:
                if (c < 0x20) break; // ignore other control keys (Tab, etc.)
                {
                    std::string ch(1, static_cast<char>(c));
                    size_t len = utf8_char_byte_len(static_cast<unsigned char>(c));
                    for (size_t k = 1; k < len; ++k) {
                        int cn = read_byte();
                        if (cn < 0) break;
                        ch.push_back(static_cast<char>(cn));
                    }
                    st.insert(ch);
                }
                break;
        }
        if (!input_pending()) st.refresh();
    }
}

} // namespace e2c

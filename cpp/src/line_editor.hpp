#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace e2c {

// Display width (terminal columns) of a UTF-8 string; CJK / full-width chars count as 2.
// ANSI CSI escape sequences (colors, reverse video) take no columns.
size_t utf8_display_width(std::string_view s);

// Produces the lines drawn under the input line on every redraw (live preview, issue #4).
// Receives the current buffer and the cursor's byte offset; an empty result draws nothing.
using PreviewFn = std::function<std::vector<std::string>(std::string_view buf, size_t cursor)>;

// Minimal dependency-free line editor for the interactive REPL.
// Supports: ← → Home End, Backspace / Delete, ↑ ↓ history,
// Ctrl+A/E/B/F/U/K/W/L, Ctrl+C (discard line), Ctrl+D (EOF on empty line).
// Falls back to std::getline when stdin is not a terminal.
class LineEditor {
public:
    // Returns std::nullopt on EOF.
    std::optional<std::string> read_line(std::string_view prompt);
    void add_history(const std::string& line);
    void set_preview(PreviewFn fn) { preview_ = std::move(fn); }

private:
    std::vector<std::string> history_;
    PreviewFn preview_;
};

} // namespace e2c

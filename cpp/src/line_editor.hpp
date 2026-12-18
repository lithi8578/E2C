#pragma once

#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace e2c {

// Display width (terminal columns) of a UTF-8 string; CJK / full-width chars count as 2.
size_t utf8_display_width(std::string_view s);

// Minimal dependency-free line editor for the interactive REPL.
// Supports: ← → Home End, Backspace / Delete, ↑ ↓ history,
// Ctrl+A/E/B/F/U/K/W/L, Ctrl+C (discard line), Ctrl+D (EOF on empty line).
// Falls back to std::getline when stdin is not a terminal.
class LineEditor {
public:
    // Returns std::nullopt on EOF.
    std::optional<std::string> read_line(std::string_view prompt);
    void add_history(const std::string& line);

private:
    std::vector<std::string> history_;
};

} // namespace e2c

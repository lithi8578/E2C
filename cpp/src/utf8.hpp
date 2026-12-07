#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace e2c {

inline size_t utf8_char_byte_len(unsigned char lead) {
    if ((lead & 0x80u) == 0x00u) return 1;
    if ((lead & 0xE0u) == 0xC0u) return 2;
    if ((lead & 0xF0u) == 0xE0u) return 3;
    if ((lead & 0xF8u) == 0xF0u) return 4;
    return 1; // fallback for malformed byte
}

inline std::vector<std::string> utf8_split_chars(std::string_view s) {
    std::vector<std::string> out;
    out.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        size_t len = utf8_char_byte_len(static_cast<unsigned char>(s[i]));
        if (i + len > s.size()) len = s.size() - i;
        out.emplace_back(s.substr(i, len));
        i += len;
    }
    return out;
}

inline size_t utf8_char_count(std::string_view s) {
    size_t count = 0;
    size_t i = 0;
    while (i < s.size()) {
        size_t len = utf8_char_byte_len(static_cast<unsigned char>(s[i]));
        if (i + len > s.size()) len = s.size() - i;
        i += len;
        ++count;
    }
    return count;
}

inline std::vector<std::pair<size_t, size_t>> utf8_char_byte_spans(std::string_view s) {
    std::vector<std::pair<size_t, size_t>> spans;
    spans.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        size_t len = utf8_char_byte_len(static_cast<unsigned char>(s[i]));
        if (i + len > s.size()) len = s.size() - i;
        spans.emplace_back(i, i + len);
        i += len;
    }
    return spans;
}

inline std::string utf8_slice_chars(
    std::string_view s,
    const std::vector<std::pair<size_t, size_t>>& spans,
    size_t start_char,
    size_t char_len
) {
    if (char_len == 0 || start_char >= spans.size()) return {};
    size_t end_char = start_char + char_len;
    if (end_char > spans.size()) end_char = spans.size();
    size_t b0 = spans[start_char].first;
    size_t b1 = spans[end_char - 1].second;
    return std::string(s.substr(b0, b1 - b0));
}

} // namespace e2c

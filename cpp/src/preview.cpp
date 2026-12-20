#include "preview.hpp"

#include "keymap.hpp"
#include "utf8.hpp"

#include <cctype>
#include <variant>

namespace e2c {

namespace {

constexpr std::string_view kInitialKeys = "1qaz2wsxedcrfv5tgbyhn";
constexpr std::string_view kMedialKeys = "ujm";
constexpr std::string_view kFinalKeys = "8ik,9ol.0p;/-";
constexpr std::string_view kToneKeys = " 6347";

// Category rank in a well-formed syllable; -1 for keys outside the Dachen map.
int key_rank(char ch) {
    if (kInitialKeys.find(ch) != std::string_view::npos) return 0;
    if (kMedialKeys.find(ch) != std::string_view::npos) return 1;
    if (kFinalKeys.find(ch) != std::string_view::npos) return 2;
    if (kToneKeys.find(ch) != std::string_view::npos) return 3;
    return -1;
}

bool is_tone(char ch) { return kToneKeys.find(ch) != std::string_view::npos; }
bool is_phonetic(char ch) {
    int r = key_rank(ch);
    return r >= 0 && r <= 2;
}

constexpr std::string_view kLabelZhuyin = "注音：";
constexpr std::string_view kLabelHanzi = "預覽：";

enum class Style { Plain, Invalid, Pending, Unknown };

// Wraps one piece of text in its style. With color off, markers make the state readable
// without ANSI colors; reverse video (cursor) is kept either way since it is not a color.
std::string styled(std::string_view text, Style style, bool highlight, bool color) {
    std::string body;
    std::string codes;
    if (color) {
        body.assign(text);
        if (style == Style::Invalid || style == Style::Unknown) codes = "31";
        if (style == Style::Pending) codes = "2";
    } else {
        if (style == Style::Invalid) {
            body = "[" + std::string(text) + "]!";
        } else if (style == Style::Pending) {
            body = "(" + std::string(text) + ")";
        } else {
            body.assign(text);
        }
    }
    if (highlight) codes += codes.empty() ? "7" : ";7";
    if (codes.empty() || body.empty()) return body;
    return "\x1b[" + codes + "m" + body + "\x1b[0m";
}

Style syllable_style(const PreviewToken& t) {
    if (t.invalid) return Style::Invalid;
    if (t.kind == PreviewToken::Kind::Pending) return Style::Pending;
    return Style::Plain;
}

} // namespace

bool is_valid_syllable_keys(std::string_view keys) {
    int last = -1;
    for (char raw : keys) {
        char ch = static_cast<char>(std::tolower(static_cast<unsigned char>(raw)));
        int r = key_rank(ch);
        if (r < 0 || r <= last) return false;
        last = r;
    }
    return last >= 0;
}

std::vector<PreviewToken> tokenize_preview(std::string_view raw) {
    std::vector<PreviewToken> out;
    bool in_literal = false;

    std::string buf; // phonetic keys of the syllable being collected
    size_t buf_begin = 0;
    std::string lit;
    size_t lit_begin = 0;

    auto close_syllable = [&](size_t end, PreviewToken::Kind kind) {
        if (buf.empty()) return;
        PreviewToken t;
        t.kind = kind;
        t.keys = buf;
        t.zhuyin = keys_to_zhuyin(buf, "");
        // A syllable closed by a backtick / unknown key gets an implicit first tone.
        t.invalid = !is_valid_syllable_keys(is_tone(buf.back()) ? buf : buf + " ");
        t.begin = buf_begin;
        t.end = end;
        out.push_back(std::move(t));
        buf.clear();
    };
    auto push_simple = [&](PreviewToken::Kind kind, std::string text, size_t begin, size_t end) {
        PreviewToken t;
        t.kind = kind;
        t.keys = std::move(text);
        t.begin = begin;
        t.end = end;
        out.push_back(std::move(t));
    };

    size_t i = 0;
    while (i < raw.size()) {
        const unsigned char uch = static_cast<unsigned char>(raw[i]);
        size_t len = utf8_char_byte_len(uch);
        if (i + len > raw.size()) len = raw.size() - i;

        if (raw[i] == '`') {
            if (in_literal) {
                if (!lit.empty()) push_simple(PreviewToken::Kind::Literal, std::move(lit), lit_begin, i);
                lit.clear();
            } else {
                close_syllable(i, PreviewToken::Kind::Syllable);
                lit_begin = i + 1;
            }
            in_literal = !in_literal;
            i += 1;
            continue;
        }

        if (in_literal) {
            lit.append(raw.substr(i, len));
            i += len;
            continue;
        }

        const char ch = static_cast<char>(std::tolower(uch));
        if (len == 1 && is_phonetic(ch)) {
            if (buf.empty()) buf_begin = i;
            buf.push_back(ch);
        } else if (len == 1 && is_tone(ch)) {
            if (!buf.empty()) {
                buf.push_back(ch);
                close_syllable(i + 1, PreviewToken::Kind::Syllable);
            } else if (ch != ' ') {
                // A tone key with no syllable before it is ignored by the decoder.
                push_simple(PreviewToken::Kind::Unknown, std::string(1, ch), i, i + 1);
            }
        } else {
            close_syllable(i, PreviewToken::Kind::Syllable);
            push_simple(PreviewToken::Kind::Unknown, std::string(raw.substr(i, len)), i, i + len);
        }
        i += len;
    }

    if (in_literal) {
        if (!lit.empty()) push_simple(PreviewToken::Kind::Literal, std::move(lit), lit_begin, raw.size());
    } else {
        close_syllable(raw.size(), PreviewToken::Kind::Pending);
    }
    return out;
}

size_t decodable_prefix_len(const std::vector<PreviewToken>& tokens, std::string_view raw_line) {
    if (!tokens.empty() && tokens.back().kind == PreviewToken::Kind::Pending) {
        return tokens.back().begin;
    }
    return raw_line.size();
}

void attach_hanzi(std::vector<PreviewToken>& tokens, const DecodeResult& decoded) {
    size_t ti = 0;
    auto next_syllable = [&]() -> PreviewToken* {
        while (ti < tokens.size() && tokens[ti].kind != PreviewToken::Kind::Syllable) ++ti;
        return ti < tokens.size() ? &tokens[ti++] : nullptr;
    };

    for (const auto& seg : decoded.segments) {
        const auto* chunk = std::get_if<ChunkResult>(&seg);
        if (chunk == nullptr) continue;

        auto chars = utf8_split_chars(chunk->default_text);
        const bool aligned = !chunk->length_mismatch && chars.size() == chunk->expected_len;
        for (size_t k = 0; k < chunk->expected_len; ++k) {
            PreviewToken* t = next_syllable();
            if (t == nullptr) return;
            if (aligned) {
                t->hanzi = chars[k];
            } else if (k == 0) {
                t->hanzi = chunk->default_text;
            }
        }
    }
}

std::vector<std::string> render_preview(
    const std::vector<PreviewToken>& tokens,
    size_t cursor,
    const PreviewOptions& opt
) {
    if (tokens.empty()) return {};

    // The cursor sits *after* the byte it just typed, so the syllable being edited is the one
    // containing the byte before it.
    const size_t target = cursor == 0 ? 0 : cursor - 1;
    auto is_current = [&](const PreviewToken& t) { return t.begin <= target && target < t.end; };

    std::string zy(kLabelZhuyin);
    std::string hz(kLabelHanzi);
    bool first = true;
    for (const auto& t : tokens) {
        const bool hl = is_current(t);
        if (!first) zy.push_back(' ');
        first = false;

        switch (t.kind) {
            case PreviewToken::Kind::Syllable:
                zy += styled(t.zhuyin, syllable_style(t), hl, opt.color);
                if (t.invalid && t.hanzi.empty()) {
                    // libchewing dropped it: keep the typo visible on the hanzi line too.
                    hz += styled(t.zhuyin, Style::Invalid, hl, opt.color);
                } else {
                    hz += styled(t.hanzi, t.invalid ? Style::Invalid : Style::Plain, hl, opt.color);
                }
                break;
            case PreviewToken::Kind::Pending:
                zy += styled(t.zhuyin, syllable_style(t), hl, opt.color);
                hz += styled(t.zhuyin, syllable_style(t), hl, opt.color);
                break;
            case PreviewToken::Kind::Unknown:
                zy += styled("?", Style::Unknown, hl, opt.color);
                hz += styled("?", Style::Unknown, hl, opt.color);
                break;
            case PreviewToken::Kind::Literal:
                zy += styled(t.keys, Style::Plain, hl, opt.color);
                hz += styled(t.keys, Style::Plain, hl, opt.color);
                break;
        }
    }

    std::vector<std::string> lines{std::move(zy)};
    if (opt.show_hanzi) lines.push_back(std::move(hz));
    return lines;
}

std::string strip_ansi(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        if (s[i] == '\x1b' && i + 1 < s.size() && s[i + 1] == '[') {
            i += 2;
            while (i < s.size() && !(s[i] >= 0x40 && s[i] <= 0x7E)) ++i;
            continue; // skips the final byte too
        }
        out.push_back(s[i]);
    }
    return out;
}

} // namespace e2c

#pragma once

#include "chewing_engine.hpp"

#include <cstddef>
#include <string>
#include <string_view>
#include <vector>

namespace e2c {

// One displayable piece of the live preview (GitHub issue #4).
// Tokenization mirrors parse_input() + split_keystrokes_to_syllables(), but keeps byte spans
// so the cursor can be mapped back to the syllable being edited.
struct PreviewToken {
    enum class Kind {
        Syllable, // complete syllable (closed by a tone key, a backtick or an unknown char)
        Pending,  // trailing syllable with no tone key yet; never sent to libchewing
        Unknown,  // a key outside the Dachen map (or an orphan tone key) that has no effect
        Literal,  // text inside `...`, shown verbatim
    };

    Kind kind = Kind::Syllable;
    std::string keys;      // raw text as typed (lower-cased for syllables)
    std::string zhuyin;    // Syllable / Pending only
    std::string hanzi;     // Syllable only, filled by attach_hanzi()
    bool invalid = false;  // Syllable / Pending whose structure is impossible (e.g. two initials)
    size_t begin = 0;      // byte span [begin, end) in the raw line
    size_t end = 0;

    bool operator==(const PreviewToken& other) const = default;
};

// Structural check only: at most one initial, one medial, one final and one tone, in that order.
// Does not check whether the combination exists in Mandarin (ㄅㄩ passes).
bool is_valid_syllable_keys(std::string_view keys);

std::vector<PreviewToken> tokenize_preview(std::string_view raw_line);

// Length of the raw-line prefix that can be decoded: everything except a trailing Pending syllable.
size_t decodable_prefix_len(const std::vector<PreviewToken>& tokens, std::string_view raw_line);

// Distributes libchewing's default text over the Syllable tokens. When a chunk's character count
// does not match its syllable count, the whole chunk text goes to its first syllable.
void attach_hanzi(std::vector<PreviewToken>& tokens, const DecodeResult& decoded);

struct PreviewOptions {
    bool show_hanzi = true; // false for --zhuyin-only
    bool color = true;      // false when NO_COLOR is set: use text markers instead
};

// Renders the preview lines (with ANSI SGR codes). `cursor` is the editor's byte offset.
// Returns no lines when there is nothing to preview.
std::vector<std::string> render_preview(
    const std::vector<PreviewToken>& tokens,
    size_t cursor,
    const PreviewOptions& opt
);

// Removes ANSI CSI escape sequences (used for width calculation and tests).
std::string strip_ansi(std::string_view s);

} // namespace e2c

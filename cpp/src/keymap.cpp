#include "keymap.hpp"

#include <cctype>
#include <unordered_map>

namespace e2c {

namespace {

const std::unordered_map<char, std::string_view>& key_to_zhuyin_map() {
    static const std::unordered_map<char, std::string_view> kMap = {
        // 21 initials
        {'1', "ㄅ"}, {'q', "ㄆ"}, {'a', "ㄇ"}, {'z', "ㄈ"},
        {'2', "ㄉ"}, {'w', "ㄊ"}, {'s', "ㄋ"}, {'x', "ㄌ"},
        {'e', "ㄍ"}, {'d', "ㄎ"}, {'c', "ㄏ"},
        {'r', "ㄐ"}, {'f', "ㄑ"}, {'v', "ㄒ"},
        {'5', "ㄓ"}, {'t', "ㄔ"}, {'g', "ㄕ"}, {'b', "ㄖ"},
        {'y', "ㄗ"}, {'h', "ㄘ"}, {'n', "ㄙ"},
        // 3 medials
        {'u', "ㄧ"}, {'j', "ㄨ"}, {'m', "ㄩ"},
        // 13 finals
        {'8', "ㄚ"}, {'i', "ㄛ"}, {'k', "ㄜ"}, {',', "ㄝ"},
        {'9', "ㄞ"}, {'o', "ㄟ"}, {'l', "ㄠ"}, {'.', "ㄡ"},
        {'0', "ㄢ"}, {'p', "ㄣ"}, {';', "ㄤ"}, {'/', "ㄥ"},
        {'-', "ㄦ"},
        // 5 tones
        {' ', ""}, {'6', "ˊ"}, {'3', "ˇ"}, {'4', "ˋ"}, {'7', "˙"},
    };
    return kMap;
}

bool is_tone_key(char ch) {
    return ch == ' ' || ch == '3' || ch == '4' || ch == '6' || ch == '7';
}

bool is_phonetic_key(char ch) {
    if (is_tone_key(ch)) return false;
    return key_to_zhuyin_map().contains(ch);
}

SyllableToken make_syllable(const std::string& buf) {
    const auto& kmap = key_to_zhuyin_map();
    std::string zy;
    zy.reserve(buf.size() * 3);
    for (char k : buf) {
        auto it = kmap.find(k);
        if (it != kmap.end()) {
            zy.append(it->second);
        }
    }
    return SyllableToken{buf, std::move(zy)};
}

} // namespace

std::vector<SyllableToken> split_keystrokes_to_syllables(std::string_view raw_keys) {
    std::vector<SyllableToken> syllables;
    std::string buf;

    for (unsigned char uch : raw_keys) {
        char ch = static_cast<char>(std::tolower(uch));
        if (is_phonetic_key(ch)) {
            buf.push_back(ch);
        } else if (is_tone_key(ch)) {
            if (buf.empty()) {
                continue;
            }
            buf.push_back(ch);
            syllables.push_back(make_syllable(buf));
            buf.clear();
        } else {
            if (!buf.empty()) {
                buf.push_back(' ');
                syllables.push_back(make_syllable(buf));
                buf.clear();
            }
        }
    }

    if (!buf.empty()) {
        buf.push_back(' ');
        syllables.push_back(make_syllable(buf));
    }

    return syllables;
}

std::string keys_to_zhuyin(std::string_view raw_keys, std::string_view sep) {
    auto syls = split_keystrokes_to_syllables(raw_keys);
    std::string out;
    for (size_t i = 0; i < syls.size(); ++i) {
        if (i > 0) out.append(sep);
        out.append(syls[i].zhuyin);
    }
    return out;
}

} // namespace e2c

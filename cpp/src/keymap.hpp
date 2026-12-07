#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace e2c {

struct SyllableToken {
    std::string keys;
    std::string zhuyin;

    bool operator==(const SyllableToken& other) const = default;
};

std::vector<SyllableToken> split_keystrokes_to_syllables(std::string_view raw_keys);
std::string keys_to_zhuyin(std::string_view raw_keys, std::string_view sep = " ");

} // namespace e2c

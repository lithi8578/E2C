#pragma once

#include <string>
#include <string_view>
#include <vector>

namespace e2c {

struct Segment {
    enum class Kind { Zhuyin, Literal };
    Kind kind;
    std::string text;

    bool operator==(const Segment& other) const = default;
};

std::vector<Segment> parse_input(std::string_view raw_line);

} // namespace e2c

#include "parser.hpp"

namespace e2c {

std::vector<Segment> parse_input(std::string_view raw_line) {
    std::vector<Segment> segments;
    std::string buf;
    bool in_literal = false;

    for (char ch : raw_line) {
        if (ch == '`') {
            if (!buf.empty()) {
                segments.push_back(Segment{
                    in_literal ? Segment::Kind::Literal : Segment::Kind::Zhuyin,
                    std::move(buf),
                });
                buf.clear();
            }
            in_literal = !in_literal;
        } else {
            buf.push_back(ch);
        }
    }

    if (!buf.empty()) {
        segments.push_back(Segment{
            in_literal ? Segment::Kind::Literal : Segment::Kind::Zhuyin,
            std::move(buf),
        });
    }

    return segments;
}

} // namespace e2c

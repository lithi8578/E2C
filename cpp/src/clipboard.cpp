#include "clipboard.hpp"

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <unistd.h>

namespace e2c {

std::string base64_encode(std::string_view data) {
    static constexpr char kTable[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    std::string out;
    out.reserve(((data.size() + 2) / 3) * 4);

    size_t i = 0;
    while (i + 3 <= data.size()) {
        uint32_t triple = (static_cast<uint32_t>(static_cast<unsigned char>(data[i])) << 16) |
                          (static_cast<uint32_t>(static_cast<unsigned char>(data[i + 1])) << 8) |
                          static_cast<uint32_t>(static_cast<unsigned char>(data[i + 2]));
        out.push_back(kTable[(triple >> 18) & 0x3Fu]);
        out.push_back(kTable[(triple >> 12) & 0x3Fu]);
        out.push_back(kTable[(triple >> 6) & 0x3Fu]);
        out.push_back(kTable[triple & 0x3Fu]);
        i += 3;
    }

    size_t rem = data.size() - i;
    if (rem == 1) {
        uint32_t v = static_cast<uint32_t>(static_cast<unsigned char>(data[i])) << 16;
        out.push_back(kTable[(v >> 18) & 0x3Fu]);
        out.push_back(kTable[(v >> 12) & 0x3Fu]);
        out.push_back('=');
        out.push_back('=');
    } else if (rem == 2) {
        uint32_t v = (static_cast<uint32_t>(static_cast<unsigned char>(data[i])) << 16) |
                     (static_cast<uint32_t>(static_cast<unsigned char>(data[i + 1])) << 8);
        out.push_back(kTable[(v >> 18) & 0x3Fu]);
        out.push_back(kTable[(v >> 12) & 0x3Fu]);
        out.push_back(kTable[(v >> 6) & 0x3Fu]);
        out.push_back('=');
    }

    return out;
}

std::string format_osc52(std::string_view text, std::optional<bool> tmux_passthrough) {
    std::string seq = "\033]52;c;" + base64_encode(text) + "\007";
    bool use_tmux = tmux_passthrough.has_value()
                        ? *tmux_passthrough
                        : (std::getenv("TMUX") != nullptr && std::getenv("TMUX")[0] != '\0');
    if (use_tmux) {
        seq = "\033Ptmux;\033" + seq + "\033\\";
    }
    return seq;
}

void copy_osc52(std::string_view text) {
    std::string seq = format_osc52(text);
    if (!isatty(STDOUT_FILENO)) {
        std::ofstream tty("/dev/tty", std::ios::binary);
        if (tty.is_open()) {
            tty.write(seq.data(), static_cast<std::streamsize>(seq.size()));
            tty.flush();
            return;
        }
    }
    std::cout.write(seq.data(), static_cast<std::streamsize>(seq.size()));
    std::cout.flush();
}

} // namespace e2c

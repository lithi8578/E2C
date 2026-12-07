#pragma once

#include <optional>
#include <string>
#include <string_view>

namespace e2c {

std::string base64_encode(std::string_view data);
std::string format_osc52(std::string_view text, std::optional<bool> tmux_passthrough = std::nullopt);
void copy_osc52(std::string_view text);

} // namespace e2c

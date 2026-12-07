#pragma once

#include "beam_decoder.hpp"

#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace e2c {

std::string default_daemon_socket_path();

struct DaemonDecodeResponse {
    bool ok = false;
    std::string error;
    double elapsed_ms = 0.0;
    size_t lm_evals = 0;
    std::vector<std::pair<double, std::string>> candidates;
};

struct DaemonStatus {
    bool running = false;
    int pid = 0;
    std::string model_name;
    int idle_timeout_sec = 0;
};

using DecodeHandler = std::function<BeamDecodeResult(std::string_view raw_line, size_t top_n)>;

// Starts blocking Unix domain socket server loop. Exits cleanly on STOP, SIGINT/SIGTERM,
// or after `idle_timeout_sec` seconds without requests (0 = never auto-exit).
// If `ready_fd >= 0`, writes "OK\n" once bound and ready, then closes `ready_fd`.
int run_daemon_server(
    const std::string& socket_path,
    const std::string& model_name,
    int idle_timeout_sec,
    const DecodeHandler& handler,
    int ready_fd = -1
);

DaemonStatus query_daemon_status(const std::string& socket_path);
bool stop_daemon(const std::string& socket_path);
std::optional<DaemonDecodeResponse> query_daemon_decode(
    const std::string& socket_path,
    std::string_view raw_line,
    size_t top_n
);

} // namespace e2c

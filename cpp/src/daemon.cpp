#include "daemon.hpp"

#include <cerrno>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <poll.h>
#include <sstream>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

namespace e2c {

namespace {

volatile sig_atomic_t g_stop_requested = 0;

void handle_signal(int /*sig*/) {
    g_stop_requested = 1;
}

bool write_all(int fd, std::string_view data) {
    size_t written = 0;
    while (written < data.size()) {
        ssize_t n = write(fd, data.data() + written, data.size() - written);
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        written += static_cast<size_t>(n);
    }
    return true;
}

bool read_line_fd(int fd, std::string& out, size_t max_bytes = 65536) {
    out.clear();
    char ch = 0;
    while (out.size() < max_bytes) {
        ssize_t n = read(fd, &ch, 1);
        if (n == 0) {
            return !out.empty();
        }
        if (n < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (ch == '\n') {
            if (!out.empty() && out.back() == '\r') out.pop_back();
            return true;
        }
        out.push_back(ch);
    }
    return false;
}

int connect_unix(const std::string& socket_path) {
    int fd = socket(AF_UNIX, SOCK_STREAM, 0);
    if (fd < 0) return -1;

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket_path.size() >= sizeof(addr.sun_path)) {
        close(fd);
        return -1;
    }
    std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);

    if (connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

std::string sanitize_single_line(std::string_view s) {
    std::string out;
    out.reserve(s.size());
    for (char c : s) {
        if (c == '\r' || c == '\n') continue;
        out.push_back(c);
    }
    return out;
}

} // namespace

std::string default_daemon_socket_path() {
    if (const char* xdg = std::getenv("XDG_RUNTIME_DIR"); xdg != nullptr && xdg[0] != '\0') {
        struct stat st{};
        if (stat(xdg, &st) == 0 && S_ISDIR(st.st_mode) && access(xdg, W_OK) == 0) {
            return std::string(xdg) + "/e2c.sock";
        }
    }
    return "/tmp/e2c-" + std::to_string(static_cast<unsigned long>(getuid())) + ".sock";
}

DaemonStatus query_daemon_status(const std::string& socket_path) {
    DaemonStatus st;
    int fd = connect_unix(socket_path);
    if (fd < 0) return st;

    if (write_all(fd, "PING\n")) {
        std::string line;
        if (read_line_fd(fd, line) && line.rfind("PONG\t", 0) == 0) {
            std::istringstream iss(line.substr(5));
            std::string pid_s, model_s, idle_s;
            if (std::getline(iss, pid_s, '\t') &&
                std::getline(iss, model_s, '\t') &&
                std::getline(iss, idle_s)) {
                st.running = true;
                st.pid = std::atoi(pid_s.c_str());
                st.model_name = model_s;
                st.idle_timeout_sec = std::atoi(idle_s.c_str());
            }
        }
    }
    close(fd);
    return st;
}

bool stop_daemon(const std::string& socket_path) {
    int fd = connect_unix(socket_path);
    if (fd < 0) return false;

    bool ok = write_all(fd, "STOP\n");
    std::string line;
    if (ok) {
        read_line_fd(fd, line);
    }
    close(fd);
    return ok;
}

std::optional<DaemonDecodeResponse> query_daemon_decode(
    const std::string& socket_path,
    std::string_view raw_line,
    size_t top_n
) {
    int fd = connect_unix(socket_path);
    if (fd < 0) return std::nullopt;

    std::string req = "DECODE\t" + std::to_string(top_n) + "\t" + sanitize_single_line(raw_line) + "\n";
    if (!write_all(fd, req)) {
        close(fd);
        return std::nullopt;
    }

    DaemonDecodeResponse resp;
    std::string header;
    if (!read_line_fd(fd, header)) {
        close(fd);
        return std::nullopt;
    }

    if (header.rfind("ERR\t", 0) == 0) {
        resp.ok = false;
        resp.error = header.substr(4);
        close(fd);
        return resp;
    }

    if (header.rfind("OK\t", 0) != 0) {
        close(fd);
        return std::nullopt;
    }

    std::istringstream hiss(header.substr(3));
    std::string cnt_s, ms_s, eval_s;
    if (!std::getline(hiss, cnt_s, '\t') ||
        !std::getline(hiss, ms_s, '\t') ||
        !std::getline(hiss, eval_s)) {
        close(fd);
        return std::nullopt;
    }

    size_t count = static_cast<size_t>(std::strtoull(cnt_s.c_str(), nullptr, 10));
    resp.elapsed_ms = std::strtod(ms_s.c_str(), nullptr);
    resp.lm_evals = static_cast<size_t>(std::strtoull(eval_s.c_str(), nullptr, 10));

    for (size_t i = 0; i < count; ++i) {
        std::string row;
        if (!read_line_fd(fd, row)) {
            close(fd);
            return std::nullopt;
        }
        size_t tab = row.find('\t');
        if (tab == std::string::npos) continue;
        double prob = std::strtod(row.substr(0, tab).c_str(), nullptr);
        std::string text = row.substr(tab + 1);
        resp.candidates.emplace_back(prob, std::move(text));
    }

    resp.ok = true;
    close(fd);
    return resp;
}

int run_daemon_server(
    const std::string& socket_path,
    const std::string& model_name,
    int idle_timeout_sec,
    const DecodeHandler& handler,
    int ready_fd
) {
    // Check if an active daemon is already listening on this socket
    if (query_daemon_status(socket_path).running) {
        if (ready_fd >= 0) {
            write_all(ready_fd, "ERR\t背景常駐已在執行中\n");
            close(ready_fd);
        }
        return 1;
    }
    unlink(socket_path.c_str());

    int srv = socket(AF_UNIX, SOCK_STREAM, 0);
    if (srv < 0) {
        if (ready_fd >= 0) {
            write_all(ready_fd, "ERR\tsocket() 失敗\n");
            close(ready_fd);
        }
        return 1;
    }

    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    if (socket_path.size() >= sizeof(addr.sun_path)) {
        close(srv);
        if (ready_fd >= 0) {
            write_all(ready_fd, "ERR\tsocket 路徑過長\n");
            close(ready_fd);
        }
        return 1;
    }
    std::strncpy(addr.sun_path, socket_path.c_str(), sizeof(addr.sun_path) - 1);

    if (bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::string err = "ERR\tbind() 失敗: " + std::string(std::strerror(errno)) + "\n";
        close(srv);
        if (ready_fd >= 0) {
            write_all(ready_fd, err);
            close(ready_fd);
        }
        return 1;
    }
    chmod(socket_path.c_str(), 0600);

    if (listen(srv, 16) != 0) {
        close(srv);
        unlink(socket_path.c_str());
        if (ready_fd >= 0) {
            write_all(ready_fd, "ERR\tlisten() 失敗\n");
            close(ready_fd);
        }
        return 1;
    }

    g_stop_requested = 0;
    std::signal(SIGINT, handle_signal);
    std::signal(SIGTERM, handle_signal);
    std::signal(SIGPIPE, SIG_IGN);

    if (ready_fd >= 0) {
        write_all(ready_fd, "OK\n");
        close(ready_fd);
    }

    while (!g_stop_requested) {
        pollfd pfd{};
        pfd.fd = srv;
        pfd.events = POLLIN;
        int timeout_ms = (idle_timeout_sec > 0) ? (idle_timeout_sec * 1000) : -1;
        int prc = poll(&pfd, 1, timeout_ms);
        if (prc == 0) {
            // Idle timeout reached -> exit cleanly to free RAM
            break;
        }
        if (prc < 0) {
            if (errno == EINTR) continue;
            break;
        }

        int client = accept(srv, nullptr, nullptr);
        if (client < 0) {
            if (errno == EINTR) continue;
            break;
        }

        std::string req;
        if (read_line_fd(client, req)) {
            if (req == "PING") {
                std::string pong = "PONG\t" + std::to_string(getpid()) + "\t" +
                                   model_name + "\t" + std::to_string(idle_timeout_sec) + "\n";
                write_all(client, pong);
            } else if (req == "STOP") {
                write_all(client, "BYE\n");
                close(client);
                break;
            } else if (req.rfind("DECODE\t", 0) == 0) {
                std::string body = req.substr(7);
                size_t tab = body.find('\t');
                size_t top_n = 3;
                std::string raw_line;
                if (tab != std::string::npos) {
                    top_n = static_cast<size_t>(std::strtoull(body.substr(0, tab).c_str(), nullptr, 10));
                    if (top_n == 0) top_n = 1;
                    raw_line = body.substr(tab + 1);
                } else {
                    raw_line = body;
                }
                try {
                    auto res = handler(raw_line, top_n);
                    std::ostringstream oss;
                    oss << "OK\t" << res.candidates.size() << "\t"
                        << res.elapsed_ms << "\t" << res.lm_eval_count << "\n";
                    for (const auto& c : res.candidates) {
                        oss << c.prob << "\t" << sanitize_single_line(c.text) << "\n";
                    }
                    write_all(client, oss.str());
                } catch (const std::exception& ex) {
                    write_all(client, "ERR\t" + sanitize_single_line(ex.what()) + "\n");
                }
            } else {
                write_all(client, "ERR\tunknown command\n");
            }
        }
        close(client);
    }

    close(srv);
    unlink(socket_path.c_str());
    return 0;
}

} // namespace e2c

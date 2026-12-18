#include "beam_decoder.hpp"
#include "chewing_engine.hpp"
#include "clipboard.hpp"
#include "daemon.hpp"
#include "keymap.hpp"
#include "line_editor.hpp"
#include "lm_scorer.hpp"
#include "models.hpp"
#include "parser.hpp"
#include "preview.hpp"
#include "utf8.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <unistd.h>
#include <vector>

namespace fs = std::filesystem;

namespace {

struct CliOptions {
    std::optional<std::string> model;
    bool no_model = false;
    bool no_download = false;
    bool list_models = false;
    size_t top_n = 3;
    bool copy = false;
    bool show_candidates = false;
    size_t top_k = 10;
    std::string prefix = "台灣繁體中文：\n";
    int threads = 0;
    int gpu_layers = 0;
    bool zhuyin_only = false;
    bool no_preview = false;
    std::optional<std::string> lib_path;
    bool verbose = false;

    // Opt-in daemon controls (DEFAULT OFF!)
    bool use_daemon = false;
    std::string daemon_cmd; // "", "start", "stop", "status"
    bool daemon_foreground = false;
    int idle_timeout_sec = 300;
    std::string socket_path = e2c::default_daemon_socket_path();

    // Built-in JSONL benchmark mode
    std::optional<std::string> bench_dataset;
    size_t bench_limit = 0;
};

void print_usage() {
    std::cout
        << "用法：e2c [選項] | e2c daemon <start|status|stop> [選項]\n\n"
        << "注音亂碼轉中文單一執行檔（libchewing + llama.cpp exp3d Logit Probing）\n\n"
        << "主要選項：\n"
        << "  -m, --model <路徑|代號>  指定 GGUF 模型路徑或代號（預設："
        << e2c::default_model_spec().key << "）\n"
        << "      --no-model           停用語言模型，只用純 libchewing 即時輸出\n"
        << "      --no-download        找不到模型時不自動下載，改退回純 libchewing\n"
        << "      --list-models        列出支援的預設模型清單與下載網址\n"
        << "  -n, --top-n <N>          輸出前 N 名候選句與相對機率（預設：3）\n"
        << "  -c, --copy               透過 OSC 52 將第一名結果複製到剪貼簿\n"
        << "      --candidates         顯示每個位置的詞級／字級候選與耗時細節\n"
        << "      --top-k <K>          搭配 --candidates 顯示前 K 個單字（預設：10）\n"
        << "      --prefix <文字>      語言模型前綴（預設：'台灣繁體中文：\\n'）\n"
        << "      --threads <N>        CPU 執行緒數（預設：自動，最多 6）\n"
        << "      --gpu-layers <N>     卸載至 GPU 層數（預設：0 純 CPU）\n"
        << "      --zhuyin-only        僅輸出大千按鍵對應的注音符號\n"
        << "      --no-preview         互動模式下不顯示打字時的即時預覽（設 NO_COLOR 則改用文字標記）\n"
        << "      --lib-path <路徑>    手動指定 libchewing.so.3 路徑\n\n"
        << "背景常駐（預設關閉，省記憶體）：\n"
        << "      --daemon             若常駐已啟動則透過 Unix socket 查詢（免冷啟動）\n"
        << "      --socket <路徑>      指定 Unix socket 路徑\n"
        << "  e2c daemon start [--idle-timeout 300] [--foreground]\n"
        << "  e2c daemon status\n"
        << "  e2c daemon stop\n\n"
        << "評測工具：\n"
        << "      --bench <jsonl>      對 dev/test.jsonl 跑純 CPU 準度與延遲評測\n"
        << "      --limit <N>          搭配 --bench 限制句數\n"
        << "  -h, --help               顯示此說明\n";
}

bool parse_args(int argc, char** argv, CliOptions& opt) {
    if (const char* env_d = std::getenv("E2C_USE_DAEMON");
        env_d != nullptr && std::string_view(env_d) == "1") {
        opt.use_daemon = true;
    }

    int i = 1;
    if (i < argc && std::string_view(argv[i]) == "daemon") {
        ++i;
        if (i >= argc) {
            std::cerr << "[錯誤] 請指定 daemon 子指令：start / status / stop\n";
            return false;
        }
        opt.daemon_cmd = argv[i++];
        if (opt.daemon_cmd != "start" && opt.daemon_cmd != "status" && opt.daemon_cmd != "stop") {
            std::cerr << "[錯誤] 未知的 daemon 子指令：" << opt.daemon_cmd << "\n";
            return false;
        }
    }

    auto require_val = [&](const char* flag) -> std::string {
        if (i + 1 >= argc) {
            throw std::runtime_error(std::string("選項 ") + flag + " 需要參數");
        }
        return argv[++i];
    };

    for (; i < argc; ++i) {
        std::string_view a = argv[i];
        if (a == "-h" || a == "--help") {
            print_usage();
            std::exit(0);
        } else if (a == "-m" || a == "--model") {
            opt.model = require_val(argv[i]);
        } else if (a == "--no-model") {
            opt.no_model = true;
        } else if (a == "--no-download") {
            opt.no_download = true;
        } else if (a == "--list-models") {
            opt.list_models = true;
        } else if (a == "-n" || a == "--top-n") {
            opt.top_n = static_cast<size_t>(std::stoul(require_val(argv[i])));
        } else if (a == "-c" || a == "--copy") {
            opt.copy = true;
        } else if (a == "--candidates") {
            opt.show_candidates = true;
        } else if (a == "--top-k") {
            opt.top_k = static_cast<size_t>(std::stoul(require_val(argv[i])));
        } else if (a == "--prefix") {
            opt.prefix = require_val(argv[i]);
        } else if (a == "--threads") {
            opt.threads = std::stoi(require_val(argv[i]));
        } else if (a == "--gpu-layers") {
            opt.gpu_layers = std::stoi(require_val(argv[i]));
        } else if (a == "--zhuyin-only") {
            opt.zhuyin_only = true;
        } else if (a == "--no-preview") {
            opt.no_preview = true;
        } else if (a == "--lib-path") {
            opt.lib_path = require_val(argv[i]);
        } else if (a == "--verbose") {
            opt.verbose = true;
        } else if (a == "--daemon") {
            opt.use_daemon = true;
        } else if (a == "--foreground") {
            opt.daemon_foreground = true;
        } else if (a == "--idle-timeout") {
            opt.idle_timeout_sec = std::stoi(require_val(argv[i]));
        } else if (a == "--socket") {
            opt.socket_path = require_val(argv[i]);
        } else if (a == "--bench") {
            opt.bench_dataset = require_val(argv[i]);
        } else if (a == "--limit") {
            opt.bench_limit = static_cast<size_t>(std::stoul(require_val(argv[i])));
        } else {
            std::cerr << "[錯誤] 未知選項：" << a << "（使用 --help 查看用法）\n";
            return false;
        }
    }
    return true;
}

std::optional<fs::path> resolve_or_download_model(const CliOptions& opt) {
    if (opt.no_model || opt.zhuyin_only) return std::nullopt;

    auto res = e2c::resolve_model_path(opt.model, opt.no_model);
    if (!res.notice.empty()) {
        std::cerr << res.notice << "\n";
    }
    if (res.path.has_value()) {
        if (!fs::is_regular_file(*res.path)) {
            throw std::runtime_error("找不到指定的模型檔案：" + res.path->string());
        }
        return res.path;
    }

    if (res.downloadable_spec != nullptr) {
        if (opt.no_download) {
            std::cerr << "[提示] 找不到本機模型 " << res.downloadable_spec->filename
                      << "（已指定 --no-download），改用純 libchewing 模式。\n";
            return std::nullopt;
        }
        try {
            return e2c::download_model(*res.downloadable_spec, e2c::default_model_install_dir());
        } catch (const std::exception& ex) {
            if (opt.model.has_value()) {
                throw; // User explicitly requested a preset model -> fail loudly
            }
            std::cerr << "[警告] " << ex.what() << "\n"
                      << "[提示] 暫時改用純 libchewing 模式執行。\n";
            return std::nullopt;
        }
    }

    return std::nullopt;
}

void print_candidates_detail(const e2c::DecodeResult& res, size_t top_k) {
    std::cout << "--- libchewing 候選細節 ---\n";
    for (const auto& seg_var : res.segments) {
        if (std::holds_alternative<e2c::Segment>(seg_var)) {
            const auto& seg = std::get<e2c::Segment>(seg_var);
            std::cout << "[原樣] '" << seg.text << "'\n";
            continue;
        }
        const auto& chunk = std::get<e2c::ChunkResult>(seg_var);
        for (const auto& p : chunk.positions) {
            std::cout << "  [" << std::setw(2) << std::setfill('0') << p.pos
                      << std::setfill(' ') << "] " << p.default_char << " ('"
                      << p.syllable.keys << "' -> " << p.syllable.zhuyin << ") | 詞: [";
            size_t pl = std::min<size_t>(5, p.phrase_candidates.size());
            if (pl == 0) {
                std::cout << "-";
            } else {
                for (size_t i = 0; i < pl; ++i) {
                    if (i > 0) std::cout << ", ";
                    std::cout << p.phrase_candidates[i];
                }
            }
            std::cout << "] | 字(前" << top_k << "): [";
            size_t cl = std::min(top_k, p.char_candidates.size());
            if (cl == 0) {
                std::cout << "-";
            } else {
                for (size_t i = 0; i < cl; ++i) {
                    if (i > 0) std::cout << ", ";
                    std::cout << p.char_candidates[i];
                }
            }
            std::cout << "]\n";
        }
    }
}

// "選字中…" status shown on stderr while the LM reranks (interactive preview mode only).
// Erased before any result is printed, so the scrollback keeps just the input and the result.
class BusyLine {
public:
    BusyLine(bool enabled, bool color) : active_(enabled) {
        if (active_) std::cerr << (color ? "\x1b[2m選字中…\x1b[0m" : "選字中…") << std::flush;
    }
    ~BusyLine() { clear(); }
    BusyLine(const BusyLine&) = delete;
    BusyLine& operator=(const BusyLine&) = delete;

    void clear() {
        if (!active_) return;
        std::cerr << "\r\x1b[K" << std::flush;
        active_ = false;
    }

private:
    bool active_;
};

void output_ranked_candidates(
    const std::vector<std::pair<double, std::string>>& cands,
    size_t top_n,
    bool copy
) {
    if (cands.empty()) return;
    if (top_n <= 1) {
        std::cout << cands.front().second << "\n";
    } else {
        size_t limit = std::min(top_n, cands.size());
        std::cout << std::fixed << std::setprecision(2);
        for (size_t i = 0; i < limit; ++i) {
            std::cout << "  " << std::setw(4) << cands[i].first << "  " << cands[i].second << "\n";
        }
    }
    std::cout.flush();
    if (copy && !cands.front().second.empty()) {
        e2c::copy_osc52(cands.front().second);
        std::cerr << "(已透過 OSC 52 複製第一名到剪貼簿)\n";
    }
}

// Minimal JSON string field extractor for benchmark JSONL lines ({"keys": "...", "text": "..."})
std::optional<std::string> extract_json_string(std::string_view line, std::string_view key) {
    std::string pattern = "\"" + std::string(key) + "\"";
    size_t pos = line.find(pattern);
    if (pos == std::string_view::npos) return std::nullopt;
    pos = line.find(':', pos + pattern.size());
    if (pos == std::string_view::npos) return std::nullopt;
    pos = line.find('"', pos + 1);
    if (pos == std::string_view::npos) return std::nullopt;

    std::string out;
    ++pos;
    while (pos < line.size()) {
        char c = line[pos++];
        if (c == '"') return out;
        if (c == '\\' && pos < line.size()) {
            char esc = line[pos++];
            switch (esc) {
                case '"': out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/': out.push_back('/'); break;
                case 'n': out.push_back('\n'); break;
                case 'r': out.push_back('\r'); break;
                case 't': out.push_back('\t'); break;
                case 'u': {
                    if (pos + 4 <= line.size()) {
                        unsigned int cp = static_cast<unsigned int>(
                            std::strtoul(std::string(line.substr(pos, 4)).c_str(), nullptr, 16)
                        );
                        pos += 4;
                        if (cp < 0x80) {
                            out.push_back(static_cast<char>(cp));
                        } else if (cp < 0x800) {
                            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
                        }
                    }
                    break;
                }
                default: out.push_back(esc); break;
            }
        } else {
            out.push_back(c);
        }
    }
    return std::nullopt;
}

int run_benchmark(const CliOptions& opt) {
    std::ifstream in(*opt.bench_dataset);
    if (!in.is_open()) {
        std::cerr << "[錯誤] 無法開啟資料集：" << *opt.bench_dataset << "\n";
        return 1;
    }

    struct Sample {
        std::string keys;
        std::string gold;
    };
    std::vector<Sample> samples;
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto keys = extract_json_string(line, "keys");
        auto text = extract_json_string(line, "text");
        if (keys && text) {
            samples.push_back(Sample{std::move(*keys), std::move(*text)});
            if (opt.bench_limit > 0 && samples.size() >= opt.bench_limit) break;
        }
    }

    auto model_path = resolve_or_download_model(opt);
    e2c::ChewingEngine engine(opt.lib_path);
    std::unique_ptr<e2c::LlamaScorer> scorer;
    if (model_path.has_value()) {
        scorer = std::make_unique<e2c::LlamaScorer>(
            model_path->string(), 512, opt.threads, opt.gpu_layers, opt.prefix, opt.verbose
        );
    }

    auto cfg = e2c::exp3d_default_config(std::max<size_t>(opt.top_n, 3));
    size_t base_exact = 0, pred_exact = 0, top3_exact = 0;
    size_t rescued = 0, broken = 0;
    size_t base_chars_ok = 0, pred_chars_ok = 0, total_chars = 0;
    size_t total_lm_evals = 0;
    std::vector<double> latencies;
    latencies.reserve(samples.size());

    for (size_t idx = 0; idx < samples.size(); ++idx) {
        const auto& s = samples[idx];
        auto dec = engine.decode_line(s.keys, /*with_candidates=*/(scorer != nullptr), 25);

        std::string pred = dec.default_text;
        bool in_top3 = (pred == s.gold);
        double ms = 0.0;

        if (scorer) {
            scorer->clear_cache();
            auto br = e2c::rerank_decode_result(dec, *scorer, cfg);
            pred = br.best_text;
            ms = br.elapsed_ms;
            total_lm_evals += br.lm_eval_count;
            in_top3 = false;
            for (size_t k = 0; k < std::min<size_t>(3, br.candidates.size()); ++k) {
                if (br.candidates[k].text == s.gold) {
                    in_top3 = true;
                    break;
                }
            }
        }
        latencies.push_back(ms);

        bool b_ok = (dec.default_text == s.gold);
        bool p_ok = (pred == s.gold);
        if (b_ok) ++base_exact;
        if (p_ok) ++pred_exact;
        if (in_top3) ++top3_exact;
        if (!b_ok && p_ok) ++rescued;
        if (b_ok && !p_ok) ++broken;

        auto g_chars = e2c::utf8_split_chars(s.gold);
        auto b_chars = e2c::utf8_split_chars(dec.default_text);
        auto p_chars = e2c::utf8_split_chars(pred);
        total_chars += g_chars.size();
        for (size_t j = 0; j < g_chars.size(); ++j) {
            if (j < b_chars.size() && b_chars[j] == g_chars[j]) ++base_chars_ok;
            if (j < p_chars.size() && p_chars[j] == g_chars[j]) ++pred_chars_ok;
        }

        if ((idx + 1) % 25 == 0 || idx + 1 == samples.size()) {
            double avg = std::accumulate(latencies.begin(), latencies.end(), 0.0) /
                         static_cast<double>(latencies.size());
            std::cerr << "    進度 " << (idx + 1) << "/" << samples.size()
                      << " | 平均 " << std::fixed << std::setprecision(1) << avg << " ms/句\n";
        }
    }

    std::sort(latencies.begin(), latencies.end());
    double avg_ms = latencies.empty()
                        ? 0.0
                        : std::accumulate(latencies.begin(), latencies.end(), 0.0) /
                              static_cast<double>(latencies.size());
    double p95_ms = latencies.empty()
                        ? 0.0
                        : latencies[static_cast<size_t>(0.95 * static_cast<double>(latencies.size() - 1))];

    double n = static_cast<double>(std::max<size_t>(samples.size(), 1));
    double tc = static_cast<double>(std::max<size_t>(total_chars, 1));
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== C++ e2c 評測結果 (" << *opt.bench_dataset << ", " << samples.size() << " 句) ===\n";
    if (scorer) {
        std::cout << "模型       : " << model_path->filename().string()
                  << " (冷啟動 load=" << scorer->load_time_ms() << " ms)\n";
    } else {
        std::cout << "模型       : 純 libchewing\n";
    }
    std::cout << "Baseline   : 整句 " << (100.0 * base_exact / n) << "% | 逐字 "
              << (100.0 * base_chars_ok / tc) << "%\n";
    std::cout << "C++ exp3d  : 整句 " << (100.0 * pred_exact / n) << "% (Top-3 "
              << (100.0 * top3_exact / n) << "%) | 逐字 " << (100.0 * pred_chars_ok / tc)
              << "% | 救回 +" << rescued << " / 改壞 -" << broken << "\n";
    std::cout << "CPU 延遲   : 平均 " << avg_ms << " ms | P95 " << p95_ms
              << " ms | 平均呼叫 " << (static_cast<double>(total_lm_evals) / n)
              << " | KV重用 " << (scorer ? scorer->kv_prefix_reused_tokens() : 0) << " tok\n";
    return 0;
}

int handle_daemon_subcommand(const CliOptions& opt) {
    if (opt.daemon_cmd == "status") {
        auto st = e2c::query_daemon_status(opt.socket_path);
        if (st.running) {
            std::cout << "e2c daemon 執行中 (pid=" << st.pid
                      << ", model=" << st.model_name
                      << ", idle_timeout=" << st.idle_timeout_sec << "s"
                      << ", socket=" << opt.socket_path << ")\n";
            return 0;
        }
        std::cout << "e2c daemon 未執行（預設關閉，不佔記憶體）\n";
        return 1;
    }

    if (opt.daemon_cmd == "stop") {
        if (e2c::stop_daemon(opt.socket_path)) {
            std::cout << "e2c daemon 已停止。\n";
            return 0;
        }
        std::cout << "e2c daemon 目前未執行。\n";
        return 0;
    }

    // daemon start
    if (e2c::query_daemon_status(opt.socket_path).running) {
        std::cout << "e2c daemon 已在執行中（socket=" << opt.socket_path << "）。\n";
        return 0;
    }

    auto model_path = resolve_or_download_model(opt);
    std::string model_name = model_path ? model_path->filename().string() : "pure-libchewing";

    auto start_server_body = [&](int ready_fd) -> int {
        e2c::ChewingEngine engine(opt.lib_path);
        std::unique_ptr<e2c::LlamaScorer> scorer;
        if (model_path.has_value()) {
            scorer = std::make_unique<e2c::LlamaScorer>(
                model_path->string(), 512, opt.threads, opt.gpu_layers, opt.prefix, opt.verbose
            );
        }
        return e2c::run_daemon_server(
            opt.socket_path,
            model_name,
            opt.idle_timeout_sec,
            [&](std::string_view raw_line, size_t top_n) -> e2c::BeamDecodeResult {
                auto dec = engine.decode_line(raw_line, scorer != nullptr, 25);
                if (!scorer) {
                    e2c::BeamDecodeResult r;
                    r.default_text = dec.default_text;
                    r.best_text = dec.default_text;
                    r.candidates.push_back(e2c::RankedCandidate{dec.default_text, 0.0, 0.0, 0.0, 1.0});
                    return r;
                }
                scorer->clear_cache();
                return e2c::rerank_decode_result(dec, *scorer, e2c::exp3d_default_config(top_n));
            },
            ready_fd
        );
    };

    if (opt.daemon_foreground) {
        std::cerr << "[daemon] 前景啟動中（model=" << model_name
                  << ", idle_timeout=" << opt.idle_timeout_sec
                  << "s, socket=" << opt.socket_path << "）...\n";
        return start_server_body(-1);
    }

    int pipefd[2];
    if (pipe(pipefd) != 0) {
        std::cerr << "[錯誤] pipe() 失敗\n";
        return 1;
    }

    pid_t pid = fork();
    if (pid < 0) {
        std::cerr << "[錯誤] fork() 失敗\n";
        return 1;
    }

    if (pid > 0) {
        // Parent: wait for daemon readiness signal
        close(pipefd[1]);
        char buf[256];
        ssize_t n = read(pipefd[0], buf, sizeof(buf) - 1);
        close(pipefd[0]);
        if (n > 0) {
            buf[n] = '\0';
            std::string msg(buf);
            if (msg.rfind("OK", 0) == 0) {
                std::cout << "e2c daemon 已啟動（model=" << model_name
                          << ", idle_timeout=" << opt.idle_timeout_sec
                          << "s, socket=" << opt.socket_path << "）\n"
                          << "提示：執行 `e2c --daemon` 即可共用常駐模型，閒置後會自動退出釋放記憶體。\n";
                return 0;
            }
            std::cerr << "[錯誤] 啟動 daemon 失敗：" << msg << "\n";
            return 1;
        }
        std::cerr << "[錯誤] daemon 啟動異常中止\n";
        return 1;
    }

    // Child: detach session and run server
    close(pipefd[0]);
    setsid();
    if (!freopen("/dev/null", "r", stdin)) {}
    if (!freopen("/dev/null", "w", stdout)) {}
    if (!freopen("/dev/null", "w", stderr)) {}
    try {
        int rc = start_server_body(pipefd[1]);
        _exit(rc);
    } catch (const std::exception& ex) {
        std::string err = "ERR\t" + std::string(ex.what()) + "\n";
        ssize_t ignored = write(pipefd[1], err.data(), err.size());
        (void)ignored;
        close(pipefd[1]);
        _exit(1);
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        CliOptions opt;
        if (!parse_args(argc, argv, opt)) {
            return 2;
        }

        if (opt.list_models) {
            for (const auto& spec : e2c::model_registry()) {
                std::cout << spec.key
                          << (spec.key == e2c::kDefaultModelKey ? " [預設]" : "")
                          << "  (" << spec.approx_size_mb << " MB)  " << spec.filename << "\n"
                          << "    " << spec.notes << "\n"
                          << "    " << spec.url << "\n";
            }
            return 0;
        }

        if (!opt.daemon_cmd.empty()) {
            return handle_daemon_subcommand(opt);
        }

        if (opt.bench_dataset.has_value()) {
            return run_benchmark(opt);
        }

        // Fast opt-in daemon client path (only when --daemon / E2C_USE_DAEMON=1 is explicitly enabled)
        bool daemon_available = false;
        if (opt.use_daemon && !opt.zhuyin_only && !opt.show_candidates && !opt.no_model) {
            if (e2c::query_daemon_status(opt.socket_path).running) {
                daemon_available = true;
            } else {
                std::cerr << "[提示] 背景常駐未啟動，改用本機單次模式（可執行 `e2c daemon start` 啟用常駐）。\n";
            }
        }

        // Live preview (issue #4): interactive terminal only; pipes keep their exact old behaviour.
        const bool preview_enabled = !opt.no_preview && isatty(STDIN_FILENO) && isatty(STDERR_FILENO);
        const char* no_color_env = std::getenv("NO_COLOR"); // https://no-color.org
        const bool use_color = no_color_env == nullptr || no_color_env[0] == '\0';

        std::unique_ptr<e2c::ChewingEngine> engine;
        std::unique_ptr<e2c::LlamaScorer> scorer;
        std::optional<fs::path> model_path;

        if (!opt.zhuyin_only) {
            if (!daemon_available) model_path = resolve_or_download_model(opt);
            // In daemon mode the preview still needs a local libchewing (~6 MB); the LM stays remote.
            if (!daemon_available || preview_enabled) {
                engine = std::make_unique<e2c::ChewingEngine>(opt.lib_path);
            }
            if (model_path.has_value()) {
                scorer = std::make_unique<e2c::LlamaScorer>(
                    model_path->string(), 512, opt.threads, opt.gpu_layers, opt.prefix, opt.verbose
                );
            }
        }

        auto beam_cfg = e2c::exp3d_default_config(opt.top_n);

        auto handle_line = [&](const std::string& line) {
            if (opt.zhuyin_only) {
                std::string out;
                for (const auto& seg : e2c::parse_input(line)) {
                    std::string piece = (seg.kind == e2c::Segment::Kind::Literal)
                                            ? seg.text
                                            : e2c::keys_to_zhuyin(seg.text);
                    if (!piece.empty()) {
                        if (!out.empty()) out.push_back(' ');
                        out.append(piece);
                    }
                }
                std::cout << out << "\n";
                std::cout.flush();
                if (opt.copy && !out.empty()) {
                    e2c::copy_osc52(out);
                    std::cerr << "(已透過 OSC 52 複製到剪貼簿)\n";
                }
                return;
            }

            if (daemon_available) {
                BusyLine busy(preview_enabled, use_color);
                auto resp = e2c::query_daemon_decode(opt.socket_path, line, opt.top_n);
                busy.clear();
                if (resp.has_value() && resp->ok) {
                    output_ranked_candidates(resp->candidates, opt.top_n, opt.copy);
                    return;
                }
                std::cerr << "[提示] 常駐連線中斷，改回本機執行。\n";
                daemon_available = false;
                // The engine may already exist (it serves the preview); the LM never does here.
                if (!scorer) {
                    model_path = resolve_or_download_model(opt);
                    if (model_path.has_value()) {
                        scorer = std::make_unique<e2c::LlamaScorer>(
                            model_path->string(), 512, opt.threads, opt.gpu_layers, opt.prefix, opt.verbose
                        );
                    }
                }
                if (!engine) engine = std::make_unique<e2c::ChewingEngine>(opt.lib_path);
            }

            bool need_cands = opt.show_candidates || (scorer != nullptr);
            BusyLine busy(preview_enabled && scorer != nullptr, use_color);
            auto res = engine->decode_line(line, need_cands, std::max<size_t>(opt.top_k, 25));

            if (scorer) {
                scorer->clear_cache();
                auto br = e2c::rerank_decode_result(res, *scorer, beam_cfg);
                busy.clear();
                std::vector<std::pair<double, std::string>> pairs;
                pairs.reserve(br.candidates.size());
                for (const auto& c : br.candidates) {
                    pairs.emplace_back(c.prob, c.text);
                }
                output_ranked_candidates(pairs, opt.top_n, opt.copy);
                if (opt.show_candidates) {
                    std::cerr << "--- 展開位置數: " << br.expanded_tiers.size()
                              << " | 耗時: " << std::fixed << std::setprecision(1) << br.elapsed_ms
                              << " ms | LM 呼叫: " << br.lm_eval_count << " ---\n";
                }
            } else {
                std::cout << res.default_text << "\n";
                std::cout.flush();
                if (opt.copy && !res.default_text.empty()) {
                    e2c::copy_osc52(res.default_text);
                    std::cerr << "(已透過 OSC 52 複製第一名到剪貼簿)\n";
                }
            }

            if (opt.show_candidates) {
                print_candidates_detail(res, opt.top_k);
            }
        };

        if (!isatty(STDIN_FILENO)) {
            std::string line;
            while (std::getline(std::cin, line)) {
                if (!line.empty() && line.back() == '\r') line.pop_back();
                if (!line.empty()) handle_line(line);
            }
            return 0;
        }

        std::string mode = daemon_available
                               ? "Daemon 常駐模式"
                               : (scorer && model_path ? ("LM Beam Search (" + model_path->filename().string() + ")")
                                                       : "純 libchewing");
        std::cerr << "E2C Native REPL [" << mode
                  << "]（輸入注音亂碼按 Enter，標點/英文用 `...` 包裹，Ctrl+D 離開）\n";

        e2c::LineEditor editor;
        if (preview_enabled) {
            const e2c::PreviewOptions popt{/*show_hanzi=*/engine != nullptr, use_color};
            editor.set_preview([&engine, popt](std::string_view buf, size_t cursor) {
                auto tokens = e2c::tokenize_preview(buf);
                if (tokens.empty()) return std::vector<std::string>{};
                if (engine) {
                    // ~10 ms per sentence: cheap enough for every keystroke. The pending
                    // (toneless) trailing syllable is left out so the preview does not flicker.
                    const size_t n = e2c::decodable_prefix_len(tokens, buf);
                    if (n > 0) e2c::attach_hanzi(tokens, engine->decode_line(buf.substr(0, n), false));
                }
                return e2c::render_preview(tokens, cursor, popt);
            });
        }
        while (true) {
            auto line = editor.read_line("> ");
            if (!line) break;
            if (line->empty()) continue;
            editor.add_history(*line);
            handle_line(*line);
        }
        return 0;
    } catch (const std::exception& ex) {
        std::cerr << "[錯誤] " << ex.what() << "\n";
        return 1;
    }
}

#include "beam_decoder.hpp"
#include "chewing_engine.hpp"
#include "clipboard.hpp"
#include "daemon.hpp"
#include "keymap.hpp"
#include "line_editor.hpp"
#include "models.hpp"
#include "parser.hpp"
#include "utf8.hpp"

#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <thread>
#include <unistd.h>

using namespace e2c;
namespace fs = std::filesystem;

#define CHECK(cond)                                                                           \
    do {                                                                                      \
        if (!(cond)) {                                                                        \
            std::cerr << "[FAIL] " << __FILE__ << ":" << __LINE__ << ": " #cond << std::endl; \
            std::abort();                                                                     \
        }                                                                                     \
    } while (0)

namespace {

void check_close(double a, double b, double eps = 1e-6) {
    CHECK(std::fabs(a - b) <= eps);
}

class MockScorer : public IScorer {
public:
    MockScorer(
        std::vector<CharScore> base_chars,
        std::unordered_map<std::string, double> scores,
        std::unordered_map<size_t, CandidateProbe> probes = {},
        bool probe_enabled = false
    )
        : base_chars_(std::move(base_chars)),
          scores_(std::move(scores)),
          probes_(std::move(probes)),
          probe_enabled_(probe_enabled) {}

    void clear_cache() override {}
    size_t score_calls() const override { return calls_; }
    bool supports_logit_probe() const override { return probe_enabled_; }

    SentenceScore score_sentence(std::string_view text, bool align_chars) override {
        ++calls_;
        std::string key(text);
        double lp = scores_.contains(key) ? scores_[key] : -80.0;
        SentenceScore s;
        s.text = key;
        s.total_logprob = lp;
        if (align_chars) s.chars = base_chars_;
        return s;
    }

    double score_logprob(std::string_view text) override {
        ++calls_;
        std::string key(text);
        if (scores_.contains(key)) return scores_[key];
        double best = -80.0;
        for (const auto& [target, val] : scores_) {
            if (target.rfind(key, 0) == 0) {
                double ratio = static_cast<double>(key.size()) / static_cast<double>(std::max<size_t>(target.size(), 1));
                best = std::max(best, val * ratio);
            }
        }
        return best;
    }

    std::pair<SentenceScore, std::unordered_map<size_t, CandidateProbe>>
    probe_candidates_single_pass(
        std::string_view text,
        const std::unordered_map<size_t, std::vector<std::string>>&
    ) override {
        return {score_sentence(text, true), probes_};
    }

private:
    std::vector<CharScore> base_chars_;
    std::unordered_map<std::string, double> scores_;
    std::unordered_map<size_t, CandidateProbe> probes_;
    bool probe_enabled_ = false;
    size_t calls_ = 0;
};

void test_keymap_and_parser() {
    auto syls = split_keystrokes_to_syllables("u/ jp6gj4y4xj04a83");
    CHECK(syls.size() == 6);
    CHECK(keys_to_zhuyin("u/ jp6gj4y4xj04a83") == "ㄧㄥ ㄨㄣˊ ㄕㄨˋ ㄗˋ ㄌㄨㄢˋ ㄇㄚˇ");
    CHECK(keys_to_zhuyin("u/ jp6u/") == "ㄧㄥ ㄨㄣˊ ㄧㄥ");

    auto segs = parse_input("rm4y7`,`u/ jp6`git status`");
    CHECK(segs.size() == 4);
    CHECK(segs[0].kind == Segment::Kind::Zhuyin && segs[0].text == "rm4y7");
    CHECK(segs[1].kind == Segment::Kind::Literal && segs[1].text == ",");
    CHECK(segs[2].kind == Segment::Kind::Zhuyin && segs[2].text == "u/ jp6");
    CHECK(segs[3].kind == Segment::Kind::Literal && segs[3].text == "git status");

    auto unclosed = parse_input("su3cl3`hello");
    CHECK(unclosed.size() == 2 && unclosed[1].kind == Segment::Kind::Literal && unclosed[1].text == "hello");
    std::cout << "[PASS] test_keymap_and_parser\n";
}

void test_osc52_and_traditional_filter() {
    std::string seq = format_osc52("英文數字亂碼", false);
    CHECK(seq == "\033]52;c;" + base64_encode("英文數字亂碼") + "\007");
    std::string tmux_seq = format_osc52("測試", true);
    CHECK(tmux_seq.rfind("\033Ptmux;\033\033]52;c;", 0) == 0);
    CHECK(tmux_seq.ends_with("\007\033\\"));

    for (const char* trad : {"寫", "個", "這", "隨", "亂", "滷", "截", "簿", "檔", "程式"}) {
        CHECK(is_traditional_text(trad));
    }
    for (const char* simp : {"写", "个", "这", "随", "乱", "选", "确", "复"}) {
        CHECK(!is_traditional_text(simp));
    }
    std::cout << "[PASS] test_osc52_and_traditional_filter\n";
}

void test_alignment_and_softmax() {
    // Split UTF-8 bytes
    std::string rare = "苺";
    CHECK(rare.size() == 3);
    auto [ts, cs] = align_token_logprobs_to_chars(
        "我苺",
        {10, 11, 12, 13},
        {"我", rare.substr(0, 1), rare.substr(1, 1), rare.substr(2, 1)},
        {-1.0, -3.0, -1.5, -0.5}
    );
    CHECK(cs.size() == 2);
    check_close(cs[0].surprisal, 1.0);
    check_close(cs[1].surprisal, 5.0);
    CHECK(!cs[1].is_merged_token);

    // Merged multi-char token
    auto [ts2, cs2] = align_token_logprobs_to_chars(
        "一個城市",
        {100, 200},
        {"一個", "城市"},
        {-2.0, -9.0}
    );
    CHECK(cs2.size() == 4);
    CHECK(cs2[2].is_merged_token && cs2[3].is_merged_token);
    check_close(cs2[2].surprisal, 4.5);
    check_close(cs2[2].span_surprisal, 9.0);

    auto p1 = softmax_scores({-10.0, -15.0}, 1.0);
    auto p3 = softmax_scores({-10.0, -15.0}, 3.0);
    check_close(p1[0] + p1[1], 1.0);
    check_close(p3[0] + p3[1], 1.0);
    CHECK(p1[0] > p3[0]);
    std::cout << "[PASS] test_alignment_and_softmax\n";
}

void test_exp3d_logit_probe_and_lookahead() {
    // 1. Skip high-surprisal correct start char while rescuing "這部會" -> "這不會"
    ChunkResult chunk;
    chunk.raw_keys = "5k41j4cjo4";
    chunk.default_text = "這部會";
    chunk.expected_len = 3;
    chunk.length_mismatch = false;
    chunk.positions = {
        PositionCandidates{0, "這", {"5k4", "ㄓㄜˋ"}, {}, {"這", "浙", "蔗"}, {}},
        PositionCandidates{1, "部", {"1j4", "ㄅㄨˋ"}, {"部會", "不會"}, {"不", "部", "布"}, {}},
        PositionCandidates{2, "會", {"cjo4", "ㄏㄨㄟˋ"}, {}, {"會", "惠", "繪"}, {}},
    };
    DecodeResult dec{"5k41j4cjo4", "這部會", {chunk}};

    std::vector<CharScore> base_chars = {
        {0, "這", 15.7, 15.7, {0, 1}, false},
        {1, "部", 6.0, 6.0, {1, 2}, false},
        {2, "會", 1.5, 1.5, {2, 3}, false},
    };
    std::unordered_map<size_t, CandidateProbe> probes = {
        {0, CandidateProbe{0, -6.0, "浙", false}},
        {1, CandidateProbe{1, +4.2, "不會", false}},
        {2, CandidateProbe{2, -3.5, "惠", false}},
    };
    MockScorer scorer(
        base_chars,
        {{"這不會", -15.0}, {"這部會", -23.0}, {"這布會", -35.0}},
        probes,
        /*probe_enabled=*/true
    );
    auto res = rerank_decode_result(dec, scorer, exp3d_default_config(3));
    CHECK(res.best_text == "這不會");
    CHECK(!res.expanded_tiers.contains(0));
    CHECK(res.expanded_tiers.contains(1));

    // 2. Lookahead backward-1 rescues "我不想再Linux" -> "我不想在Linux"
    ChunkResult c2;
    c2.raw_keys = "ji31j4vu;3y94";
    c2.default_text = "我不想再";
    c2.expected_len = 4;
    c2.positions = {
        PositionCandidates{0, "我", {"ji3", "ㄨㄛˇ"}, {}, {"我"}, {}},
        PositionCandidates{1, "不", {"1j4", "ㄅㄨˋ"}, {}, {"不", "部"}, {}},
        PositionCandidates{2, "想", {"vu;3", "ㄒㄧㄤˇ"}, {}, {"想"}, {}},
        PositionCandidates{3, "再", {"y94", "ㄗㄞˋ"}, {}, {"在", "再", "載"}, {}},
    };
    DecodeResult dec2{"ji31j4vu;3y94`Linux`", "我不想再Linux", {c2, Segment{Segment::Kind::Literal, "Linux"}}};
    std::vector<CharScore> base2 = {
        {0, "我", 2.0, 2.0, {0, 1}, false},
        {1, "不", 1.5, 1.5, {1, 2}, false},
        {2, "想", 2.0, 2.0, {2, 3}, false},
        {3, "再", 2.8, 2.8, {3, 4}, false},
        {4, "L", 3.9, 19.5, {4, 9}, true}, // eff = 19.5/sqrt(5) = 8.72 >= lookahead 8.5!
        {5, "i", 3.9, 19.5, {4, 9}, true},
        {6, "n", 3.9, 19.5, {4, 9}, true},
        {7, "u", 3.9, 19.5, {4, 9}, true},
        {8, "x", 3.9, 19.5, {4, 9}, true},
    };
    std::unordered_map<size_t, CandidateProbe> probes2 = {
        {0, CandidateProbe{0, -4.0, std::nullopt, false}},
        {1, CandidateProbe{1, -4.0, std::nullopt, false}},
        {2, CandidateProbe{2, -4.0, std::nullopt, false}},
        {3, CandidateProbe{3, -2.0, "在", false}},
    };
    MockScorer scorer2(
        base2,
        {{"我不想在Linux", -30.0}, {"我不想再Linux", -38.5}},
        probes2,
        true
    );
    auto res2 = rerank_decode_result(dec2, scorer2, exp3d_default_config(3));
    CHECK(res2.best_text == "我不想在Linux");
    CHECK(res2.expanded_tiers.contains(3));

    std::cout << "[PASS] test_exp3d_logit_probe_and_lookahead\n";
}

void test_model_registry_and_resolution() {
    CHECK(default_model_spec().key == "qwen3-0.6b");
    CHECK(default_model_spec().filename == "Qwen3-0.6B-Q4_K_M.gguf");

    std::string tmpl = "/tmp/e2c_model_test_XXXXXX";
    char* dir = mkdtemp(tmpl.data());
    CHECK(dir != nullptr);
    fs::path tmpdir(dir);
    std::vector<fs::path> dirs = {tmpdir};

    // Empty dir -> downloadable_spec points to default Qwen3-0.6B
    auto r0 = resolve_model_path(std::nullopt, false, std::string(""), &dirs);
    CHECK(!r0.path.has_value());
    CHECK(r0.downloadable_spec != nullptr && r0.downloadable_spec->key == "qwen3-0.6b");

    // Existing fallback qwen2.5-0.5b -> returns fallback with notice
    fs::path q25 = tmpdir / "qwen2.5-0.5b-instruct-q4_k_m.gguf";
    { std::ofstream f(q25); f << "dummy"; }
    auto r1 = resolve_model_path(std::nullopt, false, std::string(""), &dirs);
    CHECK(r1.path.has_value() && *r1.path == q25);
    CHECK(!r1.notice.empty());

    // Default model present -> preferred without notice
    fs::path q3 = tmpdir / "Qwen3-0.6B-Q4_K_M.gguf";
    { std::ofstream f(q3); f << "dummy"; }
    auto r2 = resolve_model_path(std::nullopt, false, std::string(""), &dirs);
    CHECK(r2.path.has_value() && *r2.path == q3);
    CHECK(r2.notice.empty());

    // --no-model -> nothing
    auto r3 = resolve_model_path(std::nullopt, true, std::string(""), &dirs);
    CHECK(!r3.path.has_value() && r3.downloadable_spec == nullptr);

    fs::remove_all(tmpdir);
    std::cout << "[PASS] test_model_registry_and_resolution\n";
}

void test_daemon_unix_socket_roundtrip() {
    std::string sock = "/tmp/e2c_test_daemon_" + std::to_string(getpid()) + ".sock";
    int pipefd[2];
    CHECK(pipe(pipefd) == 0);

    std::thread srv([&]() {
        run_daemon_server(
            sock,
            "mock-qwen3",
            30,
            [](std::string_view raw, size_t top_n) -> BeamDecodeResult {
                BeamDecodeResult r;
                r.default_text = std::string("DECODED:") + std::string(raw);
                r.best_text = r.default_text;
                r.elapsed_ms = 1.5;
                r.lm_eval_count = 3;
                r.candidates.push_back(RankedCandidate{r.best_text, -10.0, -10.0, 0.0, 0.92});
                if (top_n > 1) {
                    r.candidates.push_back(RankedCandidate{"ALT", -12.0, -12.0, 0.0, 0.08});
                }
                return r;
            },
            pipefd[1]
        );
    });

    char buf[32]{};
    ssize_t n = read(pipefd[0], buf, sizeof(buf) - 1);
    close(pipefd[0]);
    CHECK(n > 0 && std::string(buf).rfind("OK", 0) == 0);

    auto st = query_daemon_status(sock);
    CHECK(st.running && st.model_name == "mock-qwen3" && st.idle_timeout_sec == 30);

    auto resp = query_daemon_decode(sock, "u/ jp6", 2);
    CHECK(resp.has_value() && resp->ok);
    CHECK(resp->candidates.size() == 2);
    CHECK(resp->candidates[0].second == "DECODED:u/ jp6");

    CHECK(stop_daemon(sock));
    srv.join();
    CHECK(!query_daemon_status(sock).running);
    std::cout << "[PASS] test_daemon_unix_socket_roundtrip\n";
}

} // namespace

void test_line_editor_display_width() {
    CHECK(utf8_display_width("") == 0);
    CHECK(utf8_display_width("> u/ jp6") == 8);
    CHECK(utf8_display_width("你好") == 4);
    CHECK(utf8_display_width("ㄅㄆ") == 4);
    CHECK(utf8_display_width("a，b") == 4);
}

int main() {
    test_line_editor_display_width();
    test_keymap_and_parser();
    test_osc52_and_traditional_filter();
    test_alignment_and_softmax();
    test_exp3d_logit_probe_and_lookahead();
    test_model_registry_and_resolution();
    test_daemon_unix_socket_roundtrip();
    std::cout << "All C++ unit tests passed!\n";
    return 0;
}

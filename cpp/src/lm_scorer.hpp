#pragma once

#include "beam_decoder.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

struct llama_model;
struct llama_context;
struct llama_vocab;

namespace e2c {

class LlamaScorer final : public IScorer {
public:
    LlamaScorer(
        const std::string& model_path,
        int n_ctx = 512,
        int n_threads = 0,
        int n_gpu_layers = 0,
        std::string prefix = "台灣繁體中文：\n",
        bool verbose = false
    );
    ~LlamaScorer() override;

    LlamaScorer(const LlamaScorer&) = delete;
    LlamaScorer& operator=(const LlamaScorer&) = delete;

    void clear_cache() override;
    size_t score_calls() const override { return score_calls_; }
    bool supports_logit_probe() const override { return true; }

    SentenceScore score_sentence(std::string_view text, bool align_chars = true) override;
    double score_logprob(std::string_view text) override;

    std::pair<SentenceScore, std::unordered_map<size_t, CandidateProbe>>
    probe_candidates_single_pass(
        std::string_view text,
        const std::unordered_map<size_t, std::vector<std::string>>& candidates_by_pos
    ) override;

    double load_time_ms() const { return load_time_ms_; }
    size_t kv_prefix_reused_tokens() const { return kv_prefix_reused_tokens_; }
    size_t cache_hits() const { return cache_hits_; }

private:
    std::vector<int32_t> tokenize(std::string_view text, bool add_special, bool parse_special) const;
    const std::vector<int32_t>& tokenize_piece_cached(const std::string& piece);
    std::string detokenize_single(int32_t token_id) const;
    double row_lse(const float* row) const;
    std::vector<double> eval_and_score_tokens(const std::vector<int32_t>& full_tokens);

    std::string model_path_;
    std::string prefix_;
    int n_ctx_;
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    int32_t n_vocab_ = 0;

    std::vector<int32_t> prefix_tokens_;
    std::vector<int32_t> last_tokens_;
    std::vector<double> last_token_lps_;
    std::unordered_map<std::string, double> sentence_lp_cache_;
    std::unordered_map<std::string, std::vector<int32_t>> piece_tok_cache_;

    double load_time_ms_ = 0.0;
    size_t score_calls_ = 0;
    size_t cache_hits_ = 0;
    size_t kv_prefix_reused_tokens_ = 0;
};

} // namespace e2c

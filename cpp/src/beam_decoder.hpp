#pragma once

#include "chewing_engine.hpp"

#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>
#include <vector>

namespace e2c {

struct TokenScore {
    size_t token_index = 0;
    int32_t token_id = 0;
    std::string raw_bytes;
    std::pair<size_t, size_t> byte_span{0, 0};
    std::pair<size_t, size_t> char_span{0, 0};
    double logprob = 0.0;
    double surprisal = 0.0;
};

struct CharScore {
    size_t char_index = 0;
    std::string ch;
    double surprisal = 0.0;
    double span_surprisal = 0.0;
    std::pair<size_t, size_t> token_char_span{0, 0};
    bool is_merged_token = false;
};

struct CandidateProbe {
    size_t char_index = 0;
    std::optional<double> best_delta;
    std::optional<std::string> best_candidate;
    bool has_unprobed = false;
};

struct SentenceScore {
    std::string text;
    double total_logprob = 0.0;
    double mean_surprisal_per_char = 0.0;
    double mean_surprisal_per_token = 0.0;
    double elapsed_ms = 0.0;
    std::vector<TokenScore> tokens;
    std::vector<CharScore> chars;
};

std::vector<double> softmax_scores(const std::vector<double>& scores, double temperature = 1.0);

std::pair<std::vector<TokenScore>, std::vector<CharScore>> align_token_logprobs_to_chars(
    std::string_view text,
    const std::vector<int32_t>& token_ids,
    const std::vector<std::string>& token_bytes_list,
    const std::vector<double>& token_logprobs
);

class IScorer {
public:
    virtual ~IScorer() = default;
    virtual void clear_cache() = 0;
    virtual size_t score_calls() const = 0;
    virtual bool supports_logit_probe() const { return false; }
    virtual SentenceScore score_sentence(std::string_view text, bool align_chars = true) = 0;
    virtual double score_logprob(std::string_view text) = 0;
    virtual std::pair<SentenceScore, std::unordered_map<size_t, CandidateProbe>>
    probe_candidates_single_pass(
        std::string_view text,
        const std::unordered_map<size_t, std::vector<std::string>>& candidates_by_pos
    ) {
        (void)candidates_by_pos;
        return {score_sentence(text, true), {}};
    }
};

struct BeamConfig {
    std::string name = "exp3d_logit_probe_top3";
    bool use_logit_probe = true;
    double t_low = 5.5;
    double t_high = 9.0;
    double probe_delta_threshold = -0.5;
    double lookahead_surprisal = 8.5;
    double unprobed_fallback_surprisal = 9.0;
    size_t top_k_low = 3;
    size_t top_k_high = 3;
    bool use_phrases = true;
    size_t max_phrases_low = 3;
    size_t max_phrases_high = 3;
    size_t spread_backward = 0;
    size_t spread_forward = 0;
    size_t max_expanded_positions = 6;
    size_t beam_width = 4;
    double prior_weight = 0.35;
    double temperature = 2.5;
    size_t top_n = 3;
};

BeamConfig exp3d_default_config(size_t top_n = 3);

struct RankedCandidate {
    std::string text;
    double score = 0.0;
    double lm_logprob = 0.0;
    double prior_score = 0.0;
    double prob = 0.0;
};

struct BeamDecodeResult {
    std::string default_text;
    std::string best_text;
    std::vector<RankedCandidate> candidates;
    std::map<size_t, int> expanded_tiers;
    double elapsed_ms = 0.0;
    size_t lm_eval_count = 0;
};

BeamDecodeResult rerank_decode_result(
    const DecodeResult& decode_res,
    IScorer& scorer,
    const BeamConfig& config = exp3d_default_config()
);

} // namespace e2c

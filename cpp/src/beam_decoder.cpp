#include "beam_decoder.hpp"
#include "utf8.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace e2c {

std::vector<double> softmax_scores(const std::vector<double>& scores, double temperature) {
    if (scores.empty()) return {};
    if (temperature <= 0.0) {
        throw std::invalid_argument("temperature must be > 0");
    }
    std::vector<double> scaled(scores.size());
    double max_v = -1e300;
    for (size_t i = 0; i < scores.size(); ++i) {
        scaled[i] = scores[i] / temperature;
        if (scaled[i] > max_v) max_v = scaled[i];
    }
    double denom = 0.0;
    std::vector<double> exps(scores.size());
    for (size_t i = 0; i < scores.size(); ++i) {
        exps[i] = std::exp(scaled[i] - max_v);
        denom += exps[i];
    }
    for (double& e : exps) {
        e /= denom;
    }
    return exps;
}

std::pair<std::vector<TokenScore>, std::vector<CharScore>> align_token_logprobs_to_chars(
    std::string_view text,
    const std::vector<int32_t>& token_ids,
    const std::vector<std::string>& token_bytes_list,
    const std::vector<double>& token_logprobs
) {
    if (token_ids.size() != token_bytes_list.size() || token_ids.size() != token_logprobs.size()) {
        throw std::invalid_argument("token_ids, token_bytes_list, and token_logprobs must have equal length");
    }

    auto chars = utf8_split_chars(text);
    const size_t n_chars = chars.size();
    std::vector<size_t> byte_to_char;
    byte_to_char.reserve(text.size());
    for (size_t ci = 0; ci < n_chars; ++ci) {
        for (size_t b = 0; b < chars[ci].size(); ++b) {
            byte_to_char.push_back(ci);
        }
    }

    const size_t total_bytes = byte_to_char.size();
    std::vector<double> char_surprisal_acc(n_chars, 0.0);
    std::vector<double> char_span_surprisal(n_chars, 0.0);
    std::vector<std::pair<size_t, size_t>> char_token_span(n_chars);
    for (size_t i = 0; i < n_chars; ++i) char_token_span[i] = {i, i + 1};
    std::vector<bool> char_is_merged(n_chars, false);

    std::vector<TokenScore> token_scores;
    token_scores.reserve(token_ids.size());
    size_t t_cursor = 0;

    for (size_t ti = 0; ti < token_ids.size(); ++ti) {
        const std::string& raw_b = token_bytes_list[ti];
        size_t b0 = t_cursor;
        size_t b1 = t_cursor + raw_b.size();
        t_cursor = b1;

        double lp = token_logprobs[ti];
        double surprisal = -lp;

        size_t clamped_b0 = std::min(b0, total_bytes);
        size_t clamped_b1 = std::min(b1, total_bytes);
        size_t c_start = n_chars;
        size_t c_end = n_chars;
        if (clamped_b0 < clamped_b1) {
            c_start = byte_to_char[clamped_b0];
            c_end = byte_to_char[clamped_b1 - 1] + 1;
        }

        token_scores.push_back(TokenScore{
            ti,
            token_ids[ti],
            raw_b,
            {b0, b1},
            {c_start, c_end},
            lp,
            surprisal,
        });

        size_t span_len = (c_end > c_start) ? (c_end - c_start) : 0;
        if (span_len == 1) {
            size_t ci = c_start;
            char_surprisal_acc[ci] += surprisal;
            char_span_surprisal[ci] += surprisal;
            char_token_span[ci] = {ci, ci + 1};
        } else if (span_len > 1) {
            double per_char = surprisal / static_cast<double>(span_len);
            for (size_t ci = c_start; ci < c_end; ++ci) {
                char_surprisal_acc[ci] += per_char;
                char_span_surprisal[ci] = std::max(char_span_surprisal[ci], surprisal);
                char_token_span[ci] = {c_start, c_end};
                char_is_merged[ci] = true;
            }
        }
    }

    std::vector<CharScore> char_scores;
    char_scores.reserve(n_chars);
    for (size_t ci = 0; ci < n_chars; ++ci) {
        char_scores.push_back(CharScore{
            ci,
            chars[ci],
            char_surprisal_acc[ci],
            char_span_surprisal[ci],
            char_token_span[ci],
            char_is_merged[ci],
        });
    }

    return {std::move(token_scores), std::move(char_scores)};
}

BeamConfig exp3d_default_config(size_t top_n) {
    BeamConfig cfg;
    cfg.top_n = top_n;
    return cfg;
}

namespace {

struct FlatSlot {
    size_t sent_idx = 0;
    std::string default_char;
    bool is_zhuyin = false;
    const PositionCandidates* pos_cands = nullptr;
    size_t chunk_end = 0;
};

std::vector<FlatSlot> flatten_decode_result(const DecodeResult& decode_res) {
    std::vector<FlatSlot> slots;
    size_t offset = 0;
    for (const auto& seg_var : decode_res.segments) {
        if (std::holds_alternative<Segment>(seg_var)) {
            const auto& seg = std::get<Segment>(seg_var);
            for (const auto& ch : utf8_split_chars(seg.text)) {
                slots.push_back(FlatSlot{offset, ch, false, nullptr, offset + 1});
                ++offset;
            }
        } else {
            const auto& chunk = std::get<ChunkResult>(seg_var);
            auto chars = utf8_split_chars(chunk.default_text);
            size_t chunk_end = offset + chars.size();
            for (size_t local_idx = 0; local_idx < chars.size(); ++local_idx) {
                const PositionCandidates* pc =
                    (local_idx < chunk.positions.size()) ? &chunk.positions[local_idx] : nullptr;
                slots.push_back(FlatSlot{offset, chars[local_idx], true, pc, chunk_end});
                ++offset;
            }
        }
    }
    return slots;
}

std::vector<double> effective_surprisals(const SentenceScore& base_score) {
    std::vector<double> eff;
    eff.reserve(base_score.chars.size());
    for (const auto& cs : base_score.chars) {
        if (cs.is_merged_token) {
            size_t span_len = (cs.token_char_span.second > cs.token_char_span.first)
                                  ? (cs.token_char_span.second - cs.token_char_span.first)
                                  : 1;
            eff.push_back(cs.span_surprisal / std::sqrt(static_cast<double>(span_len)));
        } else {
            eff.push_back(cs.surprisal);
        }
    }
    return eff;
}

std::map<size_t, int> select_tiers_logit_probe(
    const std::vector<FlatSlot>& slots,
    const SentenceScore& base_score,
    const std::unordered_map<size_t, CandidateProbe>& probes,
    const BeamConfig& config
) {
    const size_t n = slots.size();
    if (base_score.chars.size() != n) return {};

    auto eff = effective_surprisals(base_score);
    std::map<size_t, int> tiers;
    std::unordered_map<size_t, double> priority;

    auto bump_priority = [&](size_t idx, double val) {
        auto it = priority.find(idx);
        if (it == priority.end() || val > it->second) {
            priority[idx] = val;
        }
    };

    for (size_t i = 0; i < n; ++i) {
        if (slots[i].is_zhuyin) {
            auto it = probes.find(i);
            if (it != probes.end()) {
                const auto& probe = it->second;
                if (probe.best_delta.has_value() && *probe.best_delta >= config.probe_delta_threshold) {
                    tiers[i] = 1;
                    bump_priority(i, *probe.best_delta + 5.0);
                } else if (probe.has_unprobed && eff[i] >= config.unprobed_fallback_surprisal) {
                    tiers[i] = 1;
                    bump_priority(i, eff[i] - config.unprobed_fallback_surprisal);
                }
            }
        }

        if (eff[i] >= config.lookahead_surprisal && i >= 1 && slots[i - 1].is_zhuyin) {
            size_t prev_i = i - 1;
            tiers[prev_i] = 1;
            bump_priority(prev_i, eff[i] - config.lookahead_surprisal);
        }
    }

    if (config.max_expanded_positions > 0 && tiers.size() > config.max_expanded_positions) {
        std::vector<size_t> ranked;
        ranked.reserve(tiers.size());
        for (const auto& [idx, _] : tiers) ranked.push_back(idx);
        std::sort(ranked.begin(), ranked.end(), [&](size_t a, size_t b) {
            double pa = priority.contains(a) ? priority[a] : 0.0;
            double pb = priority.contains(b) ? priority[b] : 0.0;
            if (pa != pb) return pa > pb;
            return a < b;
        });
        std::map<size_t, int> kept;
        for (size_t k = 0; k < config.max_expanded_positions; ++k) {
            kept[ranked[k]] = tiers[ranked[k]];
        }
        tiers = std::move(kept);
    }

    return tiers;
}

std::map<size_t, int> select_tiers_surprisal(
    const std::vector<FlatSlot>& slots,
    const SentenceScore& base_score,
    const BeamConfig& config
) {
    const size_t n = slots.size();
    if (base_score.chars.size() != n) return {};

    auto eff = effective_surprisals(base_score);
    std::map<size_t, int> tiers;

    for (size_t i = 0; i < n; ++i) {
        if (eff[i] < config.t_low) continue;
        int tier = (eff[i] >= config.t_high) ? 2 : 1;
        if (slots[i].is_zhuyin) {
            tiers[i] = std::max(tiers[i], tier);
        }
        for (size_t d = 1; d <= config.spread_backward && i >= d; ++d) {
            size_t j = i - d;
            if (slots[j].is_zhuyin) tiers[j] = std::max(tiers[j], 1);
        }
        for (size_t d = 1; d <= config.spread_forward && i + d < n; ++d) {
            size_t j = i + d;
            if (slots[j].is_zhuyin) tiers[j] = std::max(tiers[j], 1);
        }
    }

    if (config.max_expanded_positions > 0 && tiers.size() > config.max_expanded_positions) {
        std::vector<size_t> ranked;
        ranked.reserve(tiers.size());
        for (const auto& [idx, _] : tiers) ranked.push_back(idx);
        std::sort(ranked.begin(), ranked.end(), [&](size_t a, size_t b) {
            if (tiers[a] != tiers[b]) return tiers[a] > tiers[b];
            if (eff[a] != eff[b]) return eff[a] > eff[b];
            return a < b;
        });
        std::map<size_t, int> kept;
        for (size_t k = 0; k < config.max_expanded_positions; ++k) {
            kept[ranked[k]] = tiers[ranked[k]];
        }
        tiers = std::move(kept);
    }

    return tiers;
}

struct Transition {
    std::string piece;
    size_t step_len;
    double prior_delta;
};

std::vector<Transition> options_for_slot(const FlatSlot& slot, int tier, const BeamConfig& config) {
    if (!slot.is_zhuyin || tier == 0 || slot.pos_cands == nullptr) {
        return {Transition{slot.default_char, 1, 0.0}};
    }

    const auto& pc = *slot.pos_cands;
    size_t max_chars = (tier >= 2) ? config.top_k_high : config.top_k_low;
    size_t max_phrases = (tier >= 2) ? config.max_phrases_high : config.max_phrases_low;

    auto prior_fn = [&](size_t rank_1based, bool is_default = false) -> double {
        if (config.prior_weight == 0.0) return 0.0;
        double val = -config.prior_weight * std::log(static_cast<double>(std::max<size_t>(rank_1based, 1)));
        if (is_default) val += config.prior_weight * 0.25;
        return val;
    };

    std::vector<Transition> options;
    std::unordered_set<std::string> seen;

    size_t default_rank = max_chars + 1;
    for (size_t i = 0; i < pc.char_candidates.size(); ++i) {
        if (pc.char_candidates[i] == slot.default_char) {
            default_rank = i + 1;
            break;
        }
    }
    options.push_back(Transition{slot.default_char, 1, prior_fn(default_rank, true)});
    seen.insert(slot.default_char);

    size_t char_limit = std::min(max_chars, pc.char_candidates.size());
    for (size_t i = 0; i < char_limit; ++i) {
        const auto& ch = pc.char_candidates[i];
        if (utf8_char_count(ch) == 1 && !seen.contains(ch)) {
            seen.insert(ch);
            options.push_back(Transition{ch, 1, prior_fn(i + 1)});
        }
    }

    if (config.use_phrases && max_phrases > 0) {
        size_t max_span = slot.chunk_end - slot.sent_idx;
        size_t ph_limit = std::min(max_phrases, pc.phrase_candidates.size());
        for (size_t i = 0; i < ph_limit; ++i) {
            const auto& ph = pc.phrase_candidates[i];
            size_t plen = utf8_char_count(ph);
            if (plen > 1 && plen <= max_span && !seen.contains(ph)) {
                seen.insert(ph);
                options.push_back(Transition{ph, plen, prior_fn(i + 1)});
            }
        }
    }

    return options;
}

} // namespace

BeamDecodeResult rerank_decode_result(
    const DecodeResult& decode_res,
    IScorer& scorer,
    const BeamConfig& config
) {
    using Clock = std::chrono::steady_clock;
    auto t0 = Clock::now();
    auto elapsed_ms_now = [&]() -> double {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    };

    BeamDecodeResult out;
    out.default_text = decode_res.default_text;
    out.best_text = decode_res.default_text;
    if (decode_res.default_text.empty()) {
        return out;
    }

    bool has_mismatch = false;
    for (const auto& seg : decode_res.segments) {
        if (std::holds_alternative<ChunkResult>(seg) && std::get<ChunkResult>(seg).length_mismatch) {
            has_mismatch = true;
            break;
        }
    }
    if (has_mismatch) {
        SentenceScore base = scorer.score_sentence(decode_res.default_text, false);
        out.candidates.push_back(RankedCandidate{
            decode_res.default_text,
            base.total_logprob,
            base.total_logprob,
            0.0,
            1.0,
        });
        out.elapsed_ms = elapsed_ms_now();
        out.lm_eval_count = 1;
        return out;
    }

    size_t before_calls = scorer.score_calls();
    auto slots = flatten_decode_result(decode_res);
    const size_t L = slots.size();

    SentenceScore base_score;
    std::map<size_t, int> tiers;

    if (config.use_logit_probe && scorer.supports_logit_probe()) {
        std::unordered_map<size_t, std::vector<std::string>> candidates_by_pos;
        for (const auto& slot : slots) {
            if (!slot.is_zhuyin || slot.pos_cands == nullptr) continue;
            std::vector<std::string> cands;
            size_t cl = std::min(config.top_k_low, slot.pos_cands->char_candidates.size());
            for (size_t i = 0; i < cl; ++i) {
                cands.push_back(slot.pos_cands->char_candidates[i]);
            }
            if (config.use_phrases && config.max_phrases_low > 0) {
                size_t max_span = slot.chunk_end - slot.sent_idx;
                size_t pl = std::min(config.max_phrases_low, slot.pos_cands->phrase_candidates.size());
                for (size_t i = 0; i < pl; ++i) {
                    const auto& ph = slot.pos_cands->phrase_candidates[i];
                    size_t plen = utf8_char_count(ph);
                    if (plen > 1 && plen <= max_span) {
                        cands.push_back(ph);
                    }
                }
            }
            candidates_by_pos.emplace(slot.sent_idx, std::move(cands));
        }
        auto [bs, probes] = scorer.probe_candidates_single_pass(decode_res.default_text, candidates_by_pos);
        base_score = std::move(bs);
        tiers = select_tiers_logit_probe(slots, base_score, probes, config);
    } else {
        base_score = scorer.score_sentence(decode_res.default_text, true);
        tiers = select_tiers_surprisal(slots, base_score, config);
    }

    if (tiers.empty()) {
        out.candidates.push_back(RankedCandidate{
            decode_res.default_text,
            base_score.total_logprob,
            base_score.total_logprob,
            0.0,
            1.0,
        });
        out.elapsed_ms = elapsed_ms_now();
        out.lm_eval_count = scorer.score_calls() - before_calls;
        return out;
    }

    // beams[pos] maps prefix_text -> best_prior_sum (std::map keeps keys lexicographically sorted
    // for maximum KV-cache prefix sharing)
    std::unordered_map<size_t, std::map<std::string, double>> beams;
    beams[0][""] = 0.0;

    for (size_t pos = 0; pos < L; ++pos) {
        auto it = beams.find(pos);
        if (it == beams.end() || it->second.empty()) continue;
        auto layer = std::move(it->second);
        beams.erase(it);

        std::vector<std::pair<std::string, double>> surviving;
        if (layer.size() > config.beam_width) {
            struct ScoredPrefix {
                double total;
                std::string text;
                double prior;
            };
            std::vector<ScoredPrefix> scored;
            scored.reserve(layer.size());
            for (const auto& [prefix_text, prior_sum] : layer) {
                double lm_lp = scorer.score_logprob(prefix_text);
                scored.push_back(ScoredPrefix{lm_lp + prior_sum, prefix_text, prior_sum});
            }
            std::sort(scored.begin(), scored.end(), [](const ScoredPrefix& a, const ScoredPrefix& b) {
                return a.total > b.total;
            });
            size_t keep = std::min(config.beam_width, scored.size());
            surviving.reserve(keep);
            for (size_t i = 0; i < keep; ++i) {
                surviving.emplace_back(std::move(scored[i].text), scored[i].prior);
            }
        } else {
            surviving.reserve(layer.size());
            for (auto& [prefix_text, prior_sum] : layer) {
                surviving.emplace_back(prefix_text, prior_sum);
            }
        }

        auto tier_it = tiers.find(pos);
        int tier = (tier_it != tiers.end()) ? tier_it->second : 0;
        auto transitions = options_for_slot(slots[pos], tier, config);

        for (const auto& [prefix_text, prior_sum] : surviving) {
            for (const auto& tr : transitions) {
                size_t next_pos = pos + tr.step_len;
                if (next_pos > L) continue;
                std::string next_text = prefix_text + tr.piece;
                double next_prior = prior_sum + tr.prior_delta;
                auto& next_layer = beams[next_pos];
                auto prev_it = next_layer.find(next_text);
                if (prev_it == next_layer.end() || next_prior > prev_it->second) {
                    next_layer[std::move(next_text)] = next_prior;
                }
            }
        }
    }

    auto& final_layer = beams[L];
    if (!final_layer.contains(decode_res.default_text)) {
        final_layer[decode_res.default_text] = 0.0;
    }

    struct ScoredFinal {
        double total;
        double lm_lp;
        double prior;
        std::string text;
    };
    std::vector<ScoredFinal> scored_final;
    scored_final.reserve(final_layer.size());
    for (const auto& [full_text, prior_sum] : final_layer) {
        double lm_lp = (full_text == decode_res.default_text)
                           ? base_score.total_logprob
                           : scorer.score_logprob(full_text);
        scored_final.push_back(ScoredFinal{lm_lp + prior_sum, lm_lp, prior_sum, full_text});
    }

    std::sort(scored_final.begin(), scored_final.end(), [](const ScoredFinal& a, const ScoredFinal& b) {
        return a.total > b.total;
    });

    size_t top_n = std::min(std::max<size_t>(config.top_n, 1), scored_final.size());
    std::vector<double> raw_scores;
    raw_scores.reserve(top_n);
    for (size_t i = 0; i < top_n; ++i) raw_scores.push_back(scored_final[i].total);
    auto probs = softmax_scores(raw_scores, config.temperature);

    out.candidates.reserve(top_n);
    for (size_t i = 0; i < top_n; ++i) {
        out.candidates.push_back(RankedCandidate{
            scored_final[i].text,
            scored_final[i].total,
            scored_final[i].lm_lp,
            scored_final[i].prior,
            probs[i],
        });
    }
    if (!out.candidates.empty()) {
        out.best_text = out.candidates.front().text;
    }
    out.expanded_tiers = std::move(tiers);
    out.elapsed_ms = elapsed_ms_now();
    out.lm_eval_count = scorer.score_calls() - before_calls;
    return out;
}

} // namespace e2c

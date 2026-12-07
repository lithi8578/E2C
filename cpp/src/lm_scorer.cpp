#include "lm_scorer.hpp"
#include "utf8.hpp"

#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <mutex>
#include <stdexcept>
#include <thread>

namespace e2c {

namespace {

void quiet_llama_log(enum ggml_log_level /*level*/, const char* /*text*/, void* /*user_data*/) {
}

void ensure_llama_backend_init(bool verbose) {
    static std::once_flag flag;
    std::call_once(flag, [verbose]() {
        if (!verbose) {
            llama_log_set(quiet_llama_log, nullptr);
        }
        llama_backend_init();
    });
}

} // namespace

LlamaScorer::LlamaScorer(
    const std::string& model_path,
    int n_ctx,
    int n_threads,
    int n_gpu_layers,
    std::string prefix,
    bool verbose
)
    : model_path_(model_path),
      prefix_(std::move(prefix)),
      n_ctx_(n_ctx) {
    ensure_llama_backend_init(verbose);

    int hw = static_cast<int>(std::thread::hardware_concurrency());
    if (hw <= 0) hw = 4;
    int threads = (n_threads > 0) ? n_threads : std::min(hw, 6);

    auto t0 = std::chrono::steady_clock::now();

    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = n_gpu_layers;

    model_ = llama_model_load_from_file(model_path_.c_str(), mparams);
    if (!model_) {
        throw std::runtime_error("無法載入 GGUF 模型：" + model_path_);
    }

    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = static_cast<uint32_t>(n_ctx_);
    cparams.n_batch = static_cast<uint32_t>(n_ctx_);
    cparams.n_ubatch = static_cast<uint32_t>(n_ctx_);
    cparams.n_seq_max = 1;
    cparams.n_outputs_max = static_cast<uint32_t>(n_ctx_);
    cparams.n_threads = threads;
    cparams.n_threads_batch = threads;
    cparams.no_perf = true;

    ctx_ = llama_init_from_model(model_, cparams);
    if (!ctx_) {
        llama_model_free(model_);
        model_ = nullptr;
        throw std::runtime_error("llama_init_from_model() 失敗：" + model_path_);
    }

    vocab_ = llama_model_get_vocab(model_);
    n_vocab_ = llama_vocab_n_tokens(vocab_);

    load_time_ms_ = std::chrono::duration<double, std::milli>(
                        std::chrono::steady_clock::now() - t0)
                        .count();

    prefix_tokens_ = tokenize(prefix_, /*add_special=*/true, /*parse_special=*/true);
    if (prefix_tokens_.empty()) {
        int32_t bos = llama_vocab_bos(vocab_);
        if (bos >= 0) {
            prefix_tokens_.push_back(bos);
        } else {
            prefix_tokens_ = tokenize("\n", false, false);
        }
    }
}

LlamaScorer::~LlamaScorer() {
    if (ctx_) {
        llama_free(ctx_);
        ctx_ = nullptr;
    }
    if (model_) {
        llama_model_free(model_);
        model_ = nullptr;
    }
}

void LlamaScorer::clear_cache() {
    sentence_lp_cache_.clear();
    last_tokens_.clear();
    last_token_lps_.clear();
}

std::vector<int32_t> LlamaScorer::tokenize(
    std::string_view text,
    bool add_special,
    bool parse_special
) const {
    if (text.empty()) return {};
    int32_t cap = static_cast<int32_t>(text.size()) + 16;
    std::vector<int32_t> toks(static_cast<size_t>(cap));
    int32_t n = llama_tokenize(
        vocab_,
        text.data(),
        static_cast<int32_t>(text.size()),
        toks.data(),
        cap,
        add_special,
        parse_special
    );
    if (n < 0) {
        cap = -n;
        toks.resize(static_cast<size_t>(cap));
        n = llama_tokenize(
            vocab_,
            text.data(),
            static_cast<int32_t>(text.size()),
            toks.data(),
            cap,
            add_special,
            parse_special
        );
    }
    if (n < 0) {
        throw std::runtime_error("llama_tokenize() 失敗");
    }
    toks.resize(static_cast<size_t>(n));
    return toks;
}

const std::vector<int32_t>& LlamaScorer::tokenize_piece_cached(const std::string& piece) {
    auto it = piece_tok_cache_.find(piece);
    if (it != piece_tok_cache_.end()) return it->second;
    auto toks = tokenize(piece, /*add_special=*/false, /*parse_special=*/false);
    auto [ins, _] = piece_tok_cache_.emplace(piece, std::move(toks));
    return ins->second;
}

std::string LlamaScorer::detokenize_single(int32_t token_id) const {
    char stack_buf[64];
    int32_t n = llama_token_to_piece(vocab_, token_id, stack_buf, sizeof(stack_buf), 0, false);
    if (n >= 0) {
        return std::string(stack_buf, static_cast<size_t>(n));
    }
    std::string heap_buf(static_cast<size_t>(-n), '\0');
    int32_t n2 = llama_token_to_piece(vocab_, token_id, heap_buf.data(), -n, 0, false);
    if (n2 < 0) return {};
    heap_buf.resize(static_cast<size_t>(n2));
    return heap_buf;
}

double LlamaScorer::row_lse(const float* row) const {
    float max_v = row[0];
    for (int32_t i = 1; i < n_vocab_; ++i) {
        if (row[i] > max_v) max_v = row[i];
    }
    double sum = 0.0;
    for (int32_t i = 0; i < n_vocab_; ++i) {
        sum += std::exp(static_cast<double>(row[i] - max_v));
    }
    return static_cast<double>(max_v) + std::log(sum);
}

std::vector<double> LlamaScorer::eval_and_score_tokens(const std::vector<int32_t>& full_tokens) {
    const size_t total = full_tokens.size();
    const size_t prefix_len = prefix_tokens_.size();
    if (total <= 1) return {};
    if (static_cast<int>(total) > n_ctx_) {
        throw std::runtime_error("句子 token 數超過 n_ctx 上限 (" + std::to_string(n_ctx_) + ")");
    }

    size_t common = 0;
    size_t max_common = std::min(last_tokens_.size(), total - 1);
    while (common < max_common && last_tokens_[common] == full_tokens[common]) {
        ++common;
    }

    llama_memory_t mem = llama_get_memory(ctx_);
    size_t keep_n = (common >= 1) ? (common - 1) : 0;
    bool reused = false;

    if (keep_n >= 1 && last_token_lps_.size() >= keep_n) {
        if (llama_memory_seq_rm(mem, 0, static_cast<llama_pos>(keep_n), -1)) {
            reused = true;
        }
    }

    if (!reused) {
        llama_memory_clear(mem, false);
        keep_n = 0;
    }

    const size_t suffix_len = total - keep_n;
    llama_batch batch = llama_batch_init(static_cast<int32_t>(suffix_len), 0, 1);
    batch.n_tokens = static_cast<int32_t>(suffix_len);
    for (size_t i = 0; i < suffix_len; ++i) {
        size_t abs_pos = keep_n + i;
        batch.token[i] = full_tokens[abs_pos];
        batch.pos[i] = static_cast<llama_pos>(abs_pos);
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        bool need_logit = (abs_pos + 1 < total) && (abs_pos + 1 >= prefix_len);
        batch.logits[i] = need_logit ? 1 : 0;
    }

    int rc = llama_decode(ctx_, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        last_tokens_.clear();
        last_token_lps_.clear();
        throw std::runtime_error("llama_decode() 失敗 (rc=" + std::to_string(rc) + ")");
    }

    std::vector<double> lps(total - 1, 0.0);
    if (reused) {
        for (size_t i = 0; i < keep_n; ++i) {
            lps[i] = last_token_lps_[i];
        }
        kv_prefix_reused_tokens_ += keep_n;
    }

    for (size_t i = 0; i + 1 < suffix_len; ++i) {
        size_t abs_pos = keep_n + i;
        if (abs_pos + 1 < prefix_len) continue;
        const float* row = llama_get_logits_ith(ctx_, static_cast<int32_t>(i));
        double lse = row_lse(row);
        int32_t target_id = full_tokens[abs_pos + 1];
        lps[abs_pos] = static_cast<double>(row[target_id]) - lse;
    }

    last_tokens_ = full_tokens;
    last_token_lps_ = lps;
    return lps;
}

SentenceScore LlamaScorer::score_sentence(std::string_view text, bool align_chars) {
    auto t0 = std::chrono::steady_clock::now();
    SentenceScore out;
    out.text = std::string(text);
    if (text.empty()) return out;

    auto text_tokens = tokenize(text, false, false);
    if (text_tokens.empty()) return out;

    std::vector<int32_t> full_tokens = prefix_tokens_;
    full_tokens.insert(full_tokens.end(), text_tokens.begin(), text_tokens.end());

    auto all_lps = eval_and_score_tokens(full_tokens);
    const size_t prefix_len = prefix_tokens_.size();
    std::vector<double> token_lps(
        all_lps.begin() + static_cast<std::ptrdiff_t>(prefix_len - 1),
        all_lps.end()
    );

    double total_lp = 0.0;
    for (double lp : token_lps) total_lp += lp;

    sentence_lp_cache_[out.text] = total_lp;
    ++score_calls_;

    out.total_logprob = total_lp;
    size_t n_chars = std::max<size_t>(utf8_char_count(text), 1);
    out.mean_surprisal_per_char = -total_lp / static_cast<double>(n_chars);
    out.mean_surprisal_per_token = -total_lp / static_cast<double>(std::max<size_t>(text_tokens.size(), 1));

    if (align_chars) {
        std::vector<std::string> tok_bytes;
        tok_bytes.reserve(text_tokens.size());
        for (int32_t tid : text_tokens) {
            tok_bytes.push_back(detokenize_single(tid));
        }
        auto [t_scores, c_scores] = align_token_logprobs_to_chars(text, text_tokens, tok_bytes, token_lps);
        out.tokens = std::move(t_scores);
        out.chars = std::move(c_scores);
    }

    out.elapsed_ms = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
    return out;
}

double LlamaScorer::score_logprob(std::string_view text) {
    if (text.empty()) return 0.0;
    std::string key(text);
    if (auto it = sentence_lp_cache_.find(key); it != sentence_lp_cache_.end()) {
        ++cache_hits_;
        return it->second;
    }

    auto text_tokens = tokenize(text, false, false);
    if (text_tokens.empty()) return 0.0;

    std::vector<int32_t> full_tokens = prefix_tokens_;
    full_tokens.insert(full_tokens.end(), text_tokens.begin(), text_tokens.end());

    auto all_lps = eval_and_score_tokens(full_tokens);
    const size_t prefix_len = prefix_tokens_.size();
    double total_lp = 0.0;
    for (size_t i = prefix_len - 1; i < all_lps.size(); ++i) {
        total_lp += all_lps[i];
    }

    sentence_lp_cache_.emplace(std::move(key), total_lp);
    ++score_calls_;
    return total_lp;
}

std::pair<SentenceScore, std::unordered_map<size_t, CandidateProbe>>
LlamaScorer::probe_candidates_single_pass(
    std::string_view text,
    const std::unordered_map<size_t, std::vector<std::string>>& candidates_by_pos
) {
    auto t0 = std::chrono::steady_clock::now();
    SentenceScore sent;
    sent.text = std::string(text);
    if (text.empty()) return {sent, {}};

    auto text_tokens = tokenize(text, false, false);
    if (text_tokens.empty()) return {sent, {}};

    std::vector<int32_t> full_tokens = prefix_tokens_;
    full_tokens.insert(full_tokens.end(), text_tokens.begin(), text_tokens.end());

    const size_t total = full_tokens.size();
    const size_t prefix_len = prefix_tokens_.size();
    if (static_cast<int>(total) > n_ctx_) {
        throw std::runtime_error("句子 token 數超過 n_ctx 上限 (" + std::to_string(n_ctx_) + ")");
    }

    llama_memory_t mem = llama_get_memory(ctx_);
    llama_memory_clear(mem, false);

    llama_batch batch = llama_batch_init(static_cast<int32_t>(total), 0, 1);
    batch.n_tokens = static_cast<int32_t>(total);
    for (size_t i = 0; i < total; ++i) {
        batch.token[i] = full_tokens[i];
        batch.pos[i] = static_cast<llama_pos>(i);
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (i + 1 >= prefix_len && i + 1 < total) ? 1 : 0;
    }

    int rc = llama_decode(ctx_, batch);
    llama_batch_free(batch);
    if (rc != 0) {
        last_tokens_.clear();
        last_token_lps_.clear();
        throw std::runtime_error("llama_decode() in probe_candidates_single_pass 失敗");
    }

    std::vector<double> all_lps(total - 1, 0.0);
    std::unordered_map<size_t, std::pair<const float*, double>> row_cache;
    row_cache.reserve(text_tokens.size());

    for (size_t pos = prefix_len; pos < total; ++pos) {
        size_t row_idx = pos - 1;
        const float* row = llama_get_logits_ith(ctx_, static_cast<int32_t>(row_idx));
        double lse = row_lse(row);
        row_cache.emplace(row_idx, std::make_pair(row, lse));
        all_lps[row_idx] = static_cast<double>(row[full_tokens[pos]]) - lse;
    }

    last_tokens_ = full_tokens;
    last_token_lps_ = all_lps;

    std::vector<double> token_lps(
        all_lps.begin() + static_cast<std::ptrdiff_t>(prefix_len - 1),
        all_lps.end()
    );
    double total_lp = 0.0;
    for (double lp : token_lps) total_lp += lp;

    sentence_lp_cache_[sent.text] = total_lp;
    ++score_calls_;

    std::vector<std::string> tok_bytes;
    tok_bytes.reserve(text_tokens.size());
    for (int32_t tid : text_tokens) {
        tok_bytes.push_back(detokenize_single(tid));
    }
    auto [t_scores, c_scores] = align_token_logprobs_to_chars(text, text_tokens, tok_bytes, token_lps);

    std::unordered_map<size_t, const TokenScore*> start_char_to_token;
    for (const auto& ts : t_scores) {
        if (ts.char_span.first < ts.char_span.second && !start_char_to_token.contains(ts.char_span.first)) {
            start_char_to_token.emplace(ts.char_span.first, &ts);
        }
    }

    auto char_spans = utf8_char_byte_spans(text);
    const size_t n_chars = c_scores.size();
    std::unordered_map<size_t, CandidateProbe> probes;
    probes.reserve(candidates_by_pos.size());

    for (const auto& [char_idx, cand_list] : candidates_by_pos) {
        auto ts_it = start_char_to_token.find(char_idx);
        if (ts_it == start_char_to_token.end()) {
            probes.emplace(char_idx, CandidateProbe{char_idx, std::nullopt, std::nullopt, true});
            continue;
        }
        size_t row_idx = prefix_len + ts_it->second->token_index - 1;
        auto [row, lse] = row_cache.at(row_idx);

        std::optional<double> best_delta;
        std::optional<std::string> best_cand;
        bool has_unprobed = false;

        for (const auto& cand : cand_list) {
            size_t clen = utf8_char_count(cand);
            if (clen == 0 || char_idx + clen > n_chars) continue;
            if (utf8_slice_chars(text, char_spans, char_idx, clen) == cand) continue;

            const auto& cand_ids = tokenize_piece_cached(cand);
            if (cand_ids.size() != 1) {
                has_unprobed = true;
                continue;
            }
            int32_t cid = cand_ids[0];
            if (cid < 0 || cid >= n_vocab_) continue;

            double cand_lp = static_cast<double>(row[cid]) - lse;
            double curr_lp = 0.0;
            for (size_t j = char_idx; j < char_idx + clen; ++j) {
                curr_lp -= c_scores[j].surprisal;
            }
            double delta = cand_lp - curr_lp;
            if (!best_delta.has_value() || delta > *best_delta) {
                best_delta = delta;
                best_cand = cand;
            }
        }

        probes.emplace(char_idx, CandidateProbe{char_idx, best_delta, best_cand, has_unprobed});
    }

    sent.total_logprob = total_lp;
    sent.mean_surprisal_per_char = -total_lp / static_cast<double>(std::max<size_t>(n_chars, 1));
    sent.mean_surprisal_per_token = -total_lp / static_cast<double>(std::max<size_t>(text_tokens.size(), 1));
    sent.tokens = std::move(t_scores);
    sent.chars = std::move(c_scores);
    sent.elapsed_ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();

    return {std::move(sent), std::move(probes)};
}

} // namespace e2c

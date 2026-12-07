#pragma once

#include "keymap.hpp"
#include "parser.hpp"

#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace e2c {

bool is_traditional_text(std::string_view text);

struct PositionCandidates {
    size_t pos = 0;
    std::string default_char;
    SyllableToken syllable;
    std::vector<std::string> phrase_candidates;
    std::vector<std::string> char_candidates;
    std::vector<std::string> all_candidates;
};

struct ChunkResult {
    std::string raw_keys;
    std::string default_text;
    std::vector<PositionCandidates> positions;
    size_t expected_len = 0;
    bool length_mismatch = false;
};

using DecodeSegment = std::variant<Segment, ChunkResult>;

struct DecodeResult {
    std::string raw_input;
    std::string default_text;
    std::vector<DecodeSegment> segments;
};

class ChewingEngine {
public:
    static constexpr size_t kDefaultChunkSize = 28;

    explicit ChewingEngine(
        const std::optional<std::string>& lib_path = std::nullopt,
        int max_chi_symbol_len = 39,
        size_t chunk_size = kDefaultChunkSize,
        bool isolated_user_dict = true,
        bool filter_simplified = true
    );
    ~ChewingEngine();

    ChewingEngine(const ChewingEngine&) = delete;
    ChewingEngine& operator=(const ChewingEngine&) = delete;

    ChunkResult decode_chunk(
        const std::vector<SyllableToken>& syllables,
        bool with_candidates = true,
        size_t max_candidates = 30
    );

    DecodeResult decode_line(
        std::string_view raw_line,
        bool with_candidates = true,
        size_t max_candidates = 30
    );

private:
    struct LibApi;

    void load_library(const std::optional<std::string>& lib_path);
    void create_context(bool isolated_user_dict);
    void configure_context();
    std::string read_buffer_string();
    void feed_syllables(const std::vector<SyllableToken>& syllables);
    void collect_candidates_at_cursor(
        size_t max_per_bucket,
        std::vector<std::string>& phrases,
        std::vector<std::string>& chars,
        std::vector<std::string>& all_cands
    );

    void* handle_ = nullptr;
    LibApi* api_ = nullptr;
    void* ctx_ = nullptr;
    std::string temp_dir_;
    int max_chi_symbol_len_;
    size_t chunk_size_;
    bool filter_simplified_;
};

} // namespace e2c

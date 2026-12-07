#include "chewing_engine.hpp"
#include "utf8.hpp"

#include <algorithm>
#include <cstring>
#include <dlfcn.h>
#include <filesystem>
#include <iconv.h>
#include <stdexcept>
#include <unordered_set>

namespace e2c {

namespace fs = std::filesystem;

namespace {

bool has_simplified_collision_char(std::string_view text) {
    // Archaic Big5 variants that collide with common Simplified Chinese characters: 确, 复
    return text.find("\xe7\xa1\xae") != std::string_view::npos || // 确
           text.find("\xe5\xa4\x8d") != std::string_view::npos;   // 复
}

struct IconvCp950 {
    iconv_t cd = reinterpret_cast<iconv_t>(-1);
    IconvCp950() {
        cd = iconv_open("CP950", "UTF-8");
        if (cd == reinterpret_cast<iconv_t>(-1)) {
            cd = iconv_open("BIG5", "UTF-8");
        }
    }
    ~IconvCp950() {
        if (cd != reinterpret_cast<iconv_t>(-1)) {
            iconv_close(cd);
        }
    }
};

} // namespace

bool is_traditional_text(std::string_view text) {
    if (text.empty()) return true;
    if (has_simplified_collision_char(text)) return false;

    thread_local IconvCp950 conv;
    if (conv.cd == reinterpret_cast<iconv_t>(-1)) {
        return true; // Fallback if iconv CP950 table unavailable
    }

    // Reset iconv shift state
    iconv(conv.cd, nullptr, nullptr, nullptr, nullptr);

    std::string in_buf(text);
    char* in_ptr = in_buf.data();
    size_t in_left = in_buf.size();

    std::vector<char> out_buf(in_buf.size() * 4 + 16);
    char* out_ptr = out_buf.data();
    size_t out_left = out_buf.size();

    size_t rc = iconv(conv.cd, &in_ptr, &in_left, &out_ptr, &out_left);
    if (rc == static_cast<size_t>(-1) || in_left != 0) {
        return false;
    }
    return true;
}

struct ChewingEngine::LibApi {
    void* (*chewing_new)() = nullptr;
    void* (*chewing_new2)(const char*, const char*, void*, void*) = nullptr;
    void (*chewing_delete)(void*) = nullptr;
    int (*chewing_Reset)(void*) = nullptr;
    void (*chewing_free)(void*) = nullptr;
    void (*chewing_set_maxChiSymbolLen)(void*, int) = nullptr;
    void (*chewing_set_candPerPage)(void*, int) = nullptr;
    void (*chewing_set_phraseChoiceRearward)(void*, int) = nullptr;
    void (*chewing_set_autoShiftCur)(void*, int) = nullptr;
    int (*chewing_set_KBType)(void*, int) = nullptr;

    int (*chewing_handle_Default)(void*, int) = nullptr;
    int (*chewing_handle_Space)(void*) = nullptr;
    int (*chewing_handle_Home)(void*) = nullptr;
    int (*chewing_handle_Right)(void*) = nullptr;

    int (*chewing_buffer_Len)(void*) = nullptr;
    char* (*chewing_buffer_String)(void*) = nullptr;

    int (*chewing_cand_open)(void*) = nullptr;
    int (*chewing_cand_close)(void*) = nullptr;
    int (*chewing_cand_TotalChoice)(void*) = nullptr;
    const char* (*chewing_cand_string_by_index_static)(void*, int) = nullptr;
    int (*chewing_cand_list_first)(void*) = nullptr;
    int (*chewing_cand_list_next)(void*) = nullptr;
    int (*chewing_cand_list_has_next)(void*) = nullptr;
};

namespace {

template <typename Fn>
void load_sym(void* handle, const char* name, Fn& out, bool required = true) {
    void* ptr = dlsym(handle, name);
    if (!ptr && required) {
        throw std::runtime_error(std::string("libchewing 缺少必要符號: ") + name);
    }
    out = reinterpret_cast<Fn>(ptr);
}

} // namespace

ChewingEngine::ChewingEngine(
    const std::optional<std::string>& lib_path,
    int max_chi_symbol_len,
    size_t chunk_size,
    bool isolated_user_dict,
    bool filter_simplified
)
    : max_chi_symbol_len_(max_chi_symbol_len),
      chunk_size_(chunk_size),
      filter_simplified_(filter_simplified) {
    api_ = new LibApi();
    try {
        load_library(lib_path);
        create_context(isolated_user_dict);
        if (!ctx_) {
            throw std::runtime_error("chewing_new() / chewing_new2() returned NULL");
        }
        configure_context();
    } catch (...) {
        if (ctx_ && api_->chewing_delete) api_->chewing_delete(ctx_);
        if (handle_) dlclose(handle_);
        if (!temp_dir_.empty()) {
            std::error_code ec;
            fs::remove_all(temp_dir_, ec);
        }
        delete api_;
        throw;
    }
}

ChewingEngine::~ChewingEngine() {
    if (ctx_ && api_ && api_->chewing_delete) {
        api_->chewing_delete(ctx_);
        ctx_ = nullptr;
    }
    if (handle_) {
        dlclose(handle_);
        handle_ = nullptr;
    }
    if (!temp_dir_.empty()) {
        std::error_code ec;
        fs::remove_all(temp_dir_, ec);
        temp_dir_.clear();
    }
    delete api_;
    api_ = nullptr;
}

void ChewingEngine::load_library(const std::optional<std::string>& lib_path) {
    std::vector<std::string> candidates;
    if (lib_path.has_value() && !lib_path->empty()) {
        candidates.push_back(*lib_path);
    }
    candidates.push_back("libchewing.so.3");
    candidates.push_back("libchewing.so");
    candidates.push_back("/usr/lib/x86_64-linux-gnu/libchewing.so.3");
    candidates.push_back("/usr/lib/aarch64-linux-gnu/libchewing.so.3");
    candidates.push_back("/usr/lib/libchewing.so.3");
    candidates.push_back("/usr/local/lib/libchewing.so.3");

    std::string last_err;
    for (const auto& c : candidates) {
        handle_ = dlopen(c.c_str(), RTLD_LAZY);
        if (handle_) break;
        const char* err = dlerror();
        if (err) last_err = err;
    }
    if (!handle_) {
        throw std::runtime_error(
            "找不到 libchewing 共享函式庫（" + last_err +
            "）。\nUbuntu/Debian 請安裝：sudo apt install -y libchewing3 libchewing3-data\n"
            "Arch Linux 請安裝：sudo pacman -S libchewing"
        );
    }

    load_sym(handle_, "chewing_new", api_->chewing_new);
    load_sym(handle_, "chewing_new2", api_->chewing_new2, /*required=*/false);
    load_sym(handle_, "chewing_delete", api_->chewing_delete);
    load_sym(handle_, "chewing_Reset", api_->chewing_Reset);
    load_sym(handle_, "chewing_free", api_->chewing_free);
    load_sym(handle_, "chewing_set_maxChiSymbolLen", api_->chewing_set_maxChiSymbolLen);
    load_sym(handle_, "chewing_set_candPerPage", api_->chewing_set_candPerPage);
    load_sym(handle_, "chewing_set_phraseChoiceRearward", api_->chewing_set_phraseChoiceRearward);
    load_sym(handle_, "chewing_set_autoShiftCur", api_->chewing_set_autoShiftCur);
    load_sym(handle_, "chewing_set_KBType", api_->chewing_set_KBType);
    load_sym(handle_, "chewing_handle_Default", api_->chewing_handle_Default);
    load_sym(handle_, "chewing_handle_Space", api_->chewing_handle_Space);
    load_sym(handle_, "chewing_handle_Home", api_->chewing_handle_Home);
    load_sym(handle_, "chewing_handle_Right", api_->chewing_handle_Right);
    load_sym(handle_, "chewing_buffer_Len", api_->chewing_buffer_Len);
    load_sym(handle_, "chewing_buffer_String", api_->chewing_buffer_String);
    load_sym(handle_, "chewing_cand_open", api_->chewing_cand_open);
    load_sym(handle_, "chewing_cand_close", api_->chewing_cand_close);
    load_sym(handle_, "chewing_cand_TotalChoice", api_->chewing_cand_TotalChoice);
    load_sym(handle_, "chewing_cand_string_by_index_static", api_->chewing_cand_string_by_index_static);
    load_sym(handle_, "chewing_cand_list_first", api_->chewing_cand_list_first);
    load_sym(handle_, "chewing_cand_list_next", api_->chewing_cand_list_next);
    load_sym(handle_, "chewing_cand_list_has_next", api_->chewing_cand_list_has_next);
}

void ChewingEngine::create_context(bool isolated_user_dict) {
    if (isolated_user_dict && api_->chewing_new2) {
        ctx_ = api_->chewing_new2(nullptr, ":memory:", nullptr, nullptr);
        if (ctx_) return;

        std::string tmpl = "/tmp/e2c_chewing_XXXXXX";
        if (char* dir = mkdtemp(tmpl.data()); dir != nullptr) {
            temp_dir_ = dir;
            std::string user_path = (fs::path(temp_dir_) / "uhash.dat").string();
            ctx_ = api_->chewing_new2(nullptr, user_path.c_str(), nullptr, nullptr);
            if (ctx_) return;
        }
    }
    ctx_ = api_->chewing_new();
}

void ChewingEngine::configure_context() {
    api_->chewing_set_KBType(ctx_, 0);
    api_->chewing_set_maxChiSymbolLen(ctx_, max_chi_symbol_len_);
    api_->chewing_set_candPerPage(ctx_, 10);
    api_->chewing_set_phraseChoiceRearward(ctx_, 0);
    api_->chewing_set_autoShiftCur(ctx_, 0);
}

std::string ChewingEngine::read_buffer_string() {
    char* ptr = api_->chewing_buffer_String(ctx_);
    if (!ptr) return {};
    std::string out(ptr);
    api_->chewing_free(ptr);
    return out;
}

void ChewingEngine::feed_syllables(const std::vector<SyllableToken>& syllables) {
    api_->chewing_Reset(ctx_);
    configure_context();
    for (const auto& syl : syllables) {
        for (unsigned char ch : syl.keys) {
            if (ch == ' ') {
                api_->chewing_handle_Space(ctx_);
            } else {
                api_->chewing_handle_Default(ctx_, static_cast<int>(ch));
            }
        }
    }
}

void ChewingEngine::collect_candidates_at_cursor(
    size_t max_per_bucket,
    std::vector<std::string>& phrases,
    std::vector<std::string>& chars,
    std::vector<std::string>& all_cands
) {
    phrases.clear();
    chars.clear();
    all_cands.clear();

    if (api_->chewing_cand_open(ctx_) != 0) {
        return;
    }

    std::unordered_set<std::string> seen;
    api_->chewing_cand_list_first(ctx_);
    for (int bucket = 0; bucket < 16; ++bucket) {
        int total = api_->chewing_cand_TotalChoice(ctx_);
        int limit = std::min(total, static_cast<int>(max_per_bucket));
        for (int idx = 0; idx < limit; ++idx) {
            const char* raw = api_->chewing_cand_string_by_index_static(ctx_, idx);
            if (!raw || raw[0] == '\0') continue;
            std::string cand(raw);
            if (seen.contains(cand)) continue;
            if (filter_simplified_ && !is_traditional_text(cand)) continue;
            seen.insert(cand);
            all_cands.push_back(cand);
            if (utf8_char_count(cand) > 1) {
                phrases.push_back(std::move(cand));
            } else {
                chars.push_back(std::move(cand));
            }
        }
        if (!api_->chewing_cand_list_has_next(ctx_)) break;
        if (api_->chewing_cand_list_next(ctx_) != 0) break;
    }

    api_->chewing_cand_close(ctx_);
}

ChunkResult ChewingEngine::decode_chunk(
    const std::vector<SyllableToken>& syllables,
    bool with_candidates,
    size_t max_candidates
) {
    ChunkResult res;
    if (syllables.empty()) return res;

    feed_syllables(syllables);
    res.default_text = read_buffer_string();
    auto default_chars = utf8_split_chars(res.default_text);
    int buf_len = api_->chewing_buffer_Len(ctx_);

    if (with_candidates && buf_len > 0) {
        api_->chewing_handle_Home(ctx_);
        res.positions.reserve(static_cast<size_t>(buf_len));
        for (int pos = 0; pos < buf_len; ++pos) {
            PositionCandidates pc;
            pc.pos = static_cast<size_t>(pos);
            pc.default_char = (pc.pos < default_chars.size()) ? default_chars[pc.pos] : "";
            pc.syllable = (pc.pos < syllables.size()) ? syllables[pc.pos] : SyllableToken{"", ""};
            collect_candidates_at_cursor(
                max_candidates,
                pc.phrase_candidates,
                pc.char_candidates,
                pc.all_candidates
            );
            res.positions.push_back(std::move(pc));
            api_->chewing_handle_Right(ctx_);
        }
    }

    for (const auto& s : syllables) {
        res.raw_keys.append(s.keys);
    }
    res.expected_len = syllables.size();
    res.length_mismatch = (default_chars.size() != syllables.size());
    return res;
}

DecodeResult ChewingEngine::decode_line(
    std::string_view raw_line,
    bool with_candidates,
    size_t max_candidates
) {
    DecodeResult out;
    out.raw_input = std::string(raw_line);
    auto parsed = parse_input(raw_line);

    for (const auto& seg : parsed) {
        if (seg.kind == Segment::Kind::Literal) {
            out.default_text.append(seg.text);
            out.segments.emplace_back(seg);
        } else {
            auto syllables = split_keystrokes_to_syllables(seg.text);
            for (size_t start = 0; start < syllables.size(); start += chunk_size_) {
                size_t end = std::min(start + chunk_size_, syllables.size());
                std::vector<SyllableToken> sub(
                    syllables.begin() + static_cast<std::ptrdiff_t>(start),
                    syllables.begin() + static_cast<std::ptrdiff_t>(end)
                );
                ChunkResult chunk = decode_chunk(sub, with_candidates, max_candidates);
                out.default_text.append(chunk.default_text);
                out.segments.emplace_back(std::move(chunk));
            }
        }
    }

    return out;
}

} // namespace e2c

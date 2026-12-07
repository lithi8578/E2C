#include "models.hpp"

#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

namespace e2c {

namespace fs = std::filesystem;

const std::vector<ModelSpec>& model_registry() {
    static const std::vector<ModelSpec> kModels = {
        {
            "qwen3-0.6b",
            "Qwen3-0.6B-Q4_K_M.gguf",
            "unsloth/Qwen3-0.6B-GGUF",
            "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
            378,
            "Phase 5 預設模型：test.jsonl 逐字 98.09%、體積最小且 CPU 延遲優於 Qwen2.5-0.5B",
        },
        {
            "qwen2.5-0.5b",
            "qwen2.5-0.5b-instruct-q4_k_m.gguf",
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
            "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
            469,
            "Phase 2/3 驗證基準模型（test.jsonl 整句 64.0%、逐字 97.95%）",
        },
        {
            "qwen2.5-1.5b",
            "qwen2.5-1.5b-instruct-q4_k_m.gguf",
            "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
            "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
            986,
            "高準度候選：體積約 1 GB，適合較強 CPU 或 GPU 環境",
        },
        {
            "gemma-3-270m",
            "gemma-3-270m-it-Q4_K_M.gguf",
            "unsloth/gemma-3-270m-it-GGUF",
            "https://huggingface.co/unsloth/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q4_K_M.gguf",
            240,
            "極輕量對照候選",
        },
        {
            "gemma-3-1b",
            "gemma-3-1b-it-Q4_K_M.gguf",
            "unsloth/gemma-3-1b-it-GGUF",
            "https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf",
            806,
            "中等體積對照候選",
        },
    };
    return kModels;
}

const ModelSpec* find_model_spec(std::string_view key) {
    for (const auto& spec : model_registry()) {
        if (spec.key == key) return &spec;
    }
    return nullptr;
}

const ModelSpec& default_model_spec() {
    const auto* spec = find_model_spec(kDefaultModelKey);
    if (!spec) {
        throw std::logic_error("Default model key not found in registry");
    }
    return *spec;
}

fs::path default_model_install_dir() {
    if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg != nullptr && xdg[0] != '\0') {
        return fs::path(xdg) / "e2c" / "models";
    }
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        return fs::path(home) / ".local" / "share" / "e2c" / "models";
    }
    return fs::current_path() / "models";
}

std::vector<fs::path> default_model_search_dirs() {
    std::vector<fs::path> dirs;
    dirs.push_back(default_model_install_dir());
    if (const char* home = std::getenv("HOME"); home != nullptr && home[0] != '\0') {
        fs::path fallback_home = fs::path(home) / ".local" / "share" / "e2c" / "models";
        if (fallback_home != dirs.front()) {
            dirs.push_back(std::move(fallback_home));
        }
    }
    dirs.push_back(fs::current_path() / "models");
    return dirs;
}

ModelResolution resolve_model_path(
    const std::optional<std::string>& explicit_arg,
    bool no_model,
    const std::optional<std::string>& env_override,
    const std::vector<fs::path>* custom_search_dirs
) {
    ModelResolution res;
    if (no_model) {
        return res;
    }

    const std::vector<fs::path> dirs =
        custom_search_dirs ? *custom_search_dirs : default_model_search_dirs();

    if (explicit_arg.has_value() && !explicit_arg->empty()) {
        fs::path p(*explicit_arg);
        if (fs::is_regular_file(p)) {
            res.path = p;
            return res;
        }
        if (const auto* spec = find_model_spec(*explicit_arg)) {
            for (const auto& d : dirs) {
                fs::path cand = d / spec->filename;
                if (fs::is_regular_file(cand)) {
                    res.path = cand;
                    return res;
                }
            }
            res.downloadable_spec = spec;
            return res;
        }
        res.path = p;
        return res;
    }

    std::string env_val;
    if (env_override.has_value()) {
        env_val = *env_override;
    } else if (const char* e = std::getenv("E2C_MODEL"); e != nullptr) {
        env_val = e;
    }
    if (!env_val.empty() && fs::is_regular_file(fs::path(env_val))) {
        res.path = fs::path(env_val);
        return res;
    }

    const auto& def = default_model_spec();
    for (const auto& d : dirs) {
        fs::path cand = d / def.filename;
        if (fs::is_regular_file(cand)) {
            res.path = cand;
            return res;
        }
    }

    for (const auto& spec : model_registry()) {
        if (spec.key == def.key) continue;
        for (const auto& d : dirs) {
            fs::path cand = d / spec.filename;
            if (fs::is_regular_file(cand)) {
                res.path = cand;
                res.notice = "[提示] 找不到預設模型 " + def.filename + "，暫時改用已存在的 " + spec.filename;
                return res;
            }
        }
    }

    res.downloadable_spec = &def;
    return res;
}

fs::path download_model(const ModelSpec& spec, const fs::path& dest_dir) {
    std::error_code ec;
    fs::create_directories(dest_dir, ec);
    if (ec) {
        throw std::runtime_error("無法建立模型目錄 " + dest_dir.string() + ": " + ec.message());
    }

    fs::path final_path = dest_dir / spec.filename;
    if (fs::is_regular_file(final_path)) {
        return final_path;
    }

    fs::path part_path = dest_dir / (spec.filename + ".part");
    std::cerr << "[下載] 找不到本機模型 " << spec.filename
              << "（約 " << spec.approx_size_mb << " MB），正在自動下載...\n"
              << "       來源：" << spec.url << "\n"
              << "       目標：" << final_path.string() << std::endl;

    std::string part_str = part_path.string();
    std::string url_str = spec.url;

    pid_t pid = fork();
    if (pid < 0) {
        throw std::runtime_error("fork() 失敗，無法啟動 curl 下載模型");
    }
    if (pid == 0) {
        // Redirect curl stdout to stderr so stdout stays clean for piped CLI output
        dup2(STDERR_FILENO, STDOUT_FILENO);
        const char* argv[] = {
            "curl",
            "-fL",
            "--progress-bar",
            "--retry", "3",
            "-C", "-",
            "-o", part_str.c_str(),
            url_str.c_str(),
            nullptr,
        };
        execvp("curl", const_cast<char* const*>(argv));
        _exit(127);
    }

    int status = 0;
    while (waitpid(pid, &status, 0) < 0) {
        if (errno != EINTR) {
            throw std::runtime_error("等待 curl 下載時發生錯誤");
        }
    }

    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
        throw std::runtime_error(
            "自動下載模型失敗（curl exit=" + std::to_string(code) +
            "）。你也可以手動下載：\n  curl -fL -o " + final_path.string() + " " + spec.url
        );
    }

    if (!fs::is_regular_file(part_path) || fs::file_size(part_path, ec) < 1024 * 1024) {
        fs::remove(part_path, ec);
        throw std::runtime_error("下載的模型檔案過小或毀損，已清除暫存檔：" + part_str);
    }

    fs::rename(part_path, final_path, ec);
    if (ec) {
        throw std::runtime_error("無法將下載完成的模型移動至 " + final_path.string() + ": " + ec.message());
    }

    std::cerr << "[下載] 模型已就緒：" << final_path.string() << std::endl;
    return final_path;
}

} // namespace e2c

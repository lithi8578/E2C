#pragma once

#include <filesystem>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace e2c {

struct ModelSpec {
    std::string key;
    std::string filename;
    std::string repo_id;
    std::string url;
    int approx_size_mb;
    std::string notes;
};

constexpr const char* kDefaultModelKey = "qwen3-0.6b";

const std::vector<ModelSpec>& model_registry();
const ModelSpec* find_model_spec(std::string_view key);
const ModelSpec& default_model_spec();

std::vector<std::filesystem::path> default_model_search_dirs();
std::filesystem::path default_model_install_dir();

struct ModelResolution {
    std::optional<std::filesystem::path> path;
    std::string notice;
    const ModelSpec* downloadable_spec = nullptr;
};

ModelResolution resolve_model_path(
    const std::optional<std::string>& explicit_arg,
    bool no_model,
    const std::optional<std::string>& env_override = std::nullopt,
    const std::vector<std::filesystem::path>* custom_search_dirs = nullptr
);

// Downloads `spec` into `dest_dir / spec.filename` atomically using curl (no shell).
// Returns the final downloaded path, or throws std::runtime_error on failure.
std::filesystem::path download_model(
    const ModelSpec& spec,
    const std::filesystem::path& dest_dir
);

} // namespace e2c

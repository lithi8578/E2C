"""Centralized GGUF model registry and resolution helpers for E2C."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence


@dataclass(frozen=True)
class ModelSpec:
    """Metadata for a supported GGUF scoring model."""

    key: str
    filename: str
    repo_id: str
    url: str
    approx_size_mb: int
    min_llama_cpp_python: str
    notes: str


MODEL_REGISTRY: dict[str, ModelSpec] = {
    "qwen3-0.6b": ModelSpec(
        key="qwen3-0.6b",
        filename="Qwen3-0.6B-Q4_K_M.gguf",
        repo_id="unsloth/Qwen3-0.6B-GGUF",
        url="https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q4_K_M.gguf",
        approx_size_mb=397,
        min_llama_cpp_python="0.3.9",
        notes="Phase 5 預設候選：約 400 MB、36T 語料預訓練、151k 中文詞表高度契合 exp3d Logit Probing",
    ),
    "qwen2.5-0.5b": ModelSpec(
        key="qwen2.5-0.5b",
        filename="qwen2.5-0.5b-instruct-q4_k_m.gguf",
        repo_id="Qwen/Qwen2.5-0.5B-Instruct-GGUF",
        url="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf",
        approx_size_mb=398,
        min_llama_cpp_python="0.2.90",
        notes="Phase 2/3 驗證基準：CPU 速度略快、相容舊版 llama-cpp-python",
    ),
    "qwen2.5-1.5b": ModelSpec(
        key="qwen2.5-1.5b",
        filename="qwen2.5-1.5b-instruct-q4_k_m.gguf",
        repo_id="Qwen/Qwen2.5-1.5B-Instruct-GGUF",
        url="https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf",
        approx_size_mb=986,
        min_llama_cpp_python="0.2.90",
        notes="高準度候選：體積約 1 GB，適合較強 CPU 或 GPU 環境",
    ),
    "gemma-3-270m": ModelSpec(
        key="gemma-3-270m",
        filename="gemma-3-270m-it-Q4_K_M.gguf",
        repo_id="unsloth/gemma-3-270m-it-GGUF",
        url="https://huggingface.co/unsloth/gemma-3-270m-it-GGUF/resolve/main/gemma-3-270m-it-Q4_K_M.gguf",
        approx_size_mb=240,
        min_llama_cpp_python="0.3.9",
        notes="極輕量對照候選",
    ),
    "gemma-3-1b": ModelSpec(
        key="gemma-3-1b",
        filename="gemma-3-1b-it-Q4_K_M.gguf",
        repo_id="unsloth/gemma-3-1b-it-GGUF",
        url="https://huggingface.co/unsloth/gemma-3-1b-it-GGUF/resolve/main/gemma-3-1b-it-Q4_K_M.gguf",
        approx_size_mb=806,
        min_llama_cpp_python="0.3.9",
        notes="中等體積對照候選",
    ),
}

DEFAULT_MODEL_KEY = "qwen3-0.6b"
DEFAULT_MODEL = MODEL_REGISTRY[DEFAULT_MODEL_KEY]
DEFAULT_MODEL_NAME = DEFAULT_MODEL.filename


def default_search_dirs(
    *,
    home: Path | None = None,
    cwd: Path | None = None,
) -> list[Path]:
    """Standard directories searched when auto-discovering local GGUF models."""
    resolved_home = home if home is not None else Path.home()
    resolved_cwd = cwd if cwd is not None else Path.cwd()
    return [
        resolved_home / ".local" / "share" / "e2c" / "models",
        resolved_cwd / "models",
    ]


def resolve_model_path(
    explicit: str | None,
    *,
    no_model: bool = False,
    env_model: str | None = None,
    search_dirs: Sequence[Path] | None = None,
    model_key: str = DEFAULT_MODEL_KEY,
) -> tuple[str | None, str | None]:
    """Resolve a GGUF model path and return `(path, notice)`.

    Resolution order:
      1. `--no-model` -> `(None, None)`
      2. Explicit `--model`: accepts either a file path or a preset key (e.g. `qwen3-0.6b`).
      3. `E2C_MODEL` environment variable (if it points to an existing file).
      4. Auto-discover default model (`Qwen3-0.6B-Q4_K_M.gguf`) in standard model dirs.
      5. Fallback to any other registered model already present locally (with notice).
    """
    if no_model:
        return None, None

    dirs = list(search_dirs) if search_dirs is not None else default_search_dirs()

    if explicit:
        explicit_path = Path(explicit)
        if explicit_path.is_file():
            return str(explicit_path), None
        if explicit in MODEL_REGISTRY:
            spec = MODEL_REGISTRY[explicit]
            for d in dirs:
                candidate = d / spec.filename
                if candidate.is_file():
                    return str(candidate), None
            raise FileNotFoundError(
                f"找不到模型預設 '{explicit}' ({spec.filename})。\n"
                f"請先下載到 models/ 或 ~/.local/share/e2c/models/：\n"
                f"  curl -L -o models/{spec.filename} {spec.url}"
            )
        return explicit, None

    env_val = env_model if env_model is not None else os.environ.get("E2C_MODEL")
    if env_val and Path(env_val).is_file():
        return env_val, None

    target_spec = MODEL_REGISTRY[model_key]
    for d in dirs:
        candidate = d / target_spec.filename
        if candidate.is_file():
            return str(candidate), None

    # Graceful fallback if an earlier registered model (e.g. qwen2.5-0.5b) is already installed locally
    for key, spec in MODEL_REGISTRY.items():
        if key == model_key:
            continue
        for d in dirs:
            candidate = d / spec.filename
            if candidate.is_file():
                notice = (
                    f"[提示] 找不到預設模型 {target_spec.filename}，"
                    f"暫時改用已存在的 {spec.filename}"
                )
                return str(candidate), notice

    return None, None

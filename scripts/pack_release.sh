#!/usr/bin/env bash
# Package E2C from WSL into a portable tarball for Omarchy (Arch Linux).
# Note: Do NOT bundle .venv (glibc/Python/CPU differ across Ubuntu WSL and Arch).
set -euo pipefail

INCLUDE_MODEL=1
OUT_FILE="e2c-omarchy-bundle.tar.gz"

for arg in "$@"; do
  case "$arg" in
    --no-model) INCLUDE_MODEL=0 ;;
    *) OUT_FILE="$arg" ;;
  esac
done

STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT

PKG_ROOT="$STAGE_DIR/e2c-bundle"
mkdir -p "$PKG_ROOT/e2c"

cp pyproject.toml install_omarchy.sh "$PKG_ROOT/"
cp e2c/*.py "$PKG_ROOT/e2c/"
chmod +x "$PKG_ROOT/install_omarchy.sh"

MODEL_NAME="${E2C_MODEL_NAME:-Qwen3-0.6B-Q4_K_M.gguf}"
MODEL_PATH="models/${MODEL_NAME}"
if [[ "$INCLUDE_MODEL" -eq 1 && -f "$MODEL_PATH" ]]; then
  mkdir -p "$PKG_ROOT/models"
  cp "$MODEL_PATH" "$PKG_ROOT/models/"
  echo "[pack] 已包含模型：$MODEL_PATH"
else
  echo "[pack] 未包含模型（安裝時會自動從 Hugging Face 下載）"
fi

# Ensure LF line endings for shell scripts
sed -i 's/\r$//' "$PKG_ROOT/install_omarchy.sh"

tar -czf "$OUT_FILE" -C "$STAGE_DIR" e2c-bundle
ls -lh "$OUT_FILE"
echo "[pack] 打包完成：$OUT_FILE"

#!/usr/bin/env bash
# Package native C++ E2C into a portable tarball for Omarchy (Arch Linux) / Linux.
set -euo pipefail

INCLUDE_MODEL=1
PREBUILT_BIN=""
OUT_FILE="e2c-omarchy-bundle.tar.gz"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --no-model) INCLUDE_MODEL=0; shift ;;
    --with-bin) PREBUILT_BIN="$2"; shift 2 ;;
    *) OUT_FILE="$1"; shift ;;
  esac
done

STAGE_DIR="$(mktemp -d)"
trap 'rm -rf "$STAGE_DIR"' EXIT

PKG_ROOT="$STAGE_DIR/e2c-bundle"
mkdir -p "$PKG_ROOT/cpp/src" "$PKG_ROOT/cpp/tests"

cp install_omarchy.sh "$PKG_ROOT/"
cp cpp/CMakeLists.txt "$PKG_ROOT/cpp/"
cp cpp/src/* "$PKG_ROOT/cpp/src/"
cp cpp/tests/* "$PKG_ROOT/cpp/tests/"
chmod +x "$PKG_ROOT/install_omarchy.sh"

if [[ -n "$PREBUILT_BIN" && -x "$PREBUILT_BIN" ]]; then
  mkdir -p "$PKG_ROOT/bin"
  cp "$PREBUILT_BIN" "$PKG_ROOT/bin/e2c"
  chmod +x "$PKG_ROOT/bin/e2c"
  echo "[pack] 已包含預編譯單一執行檔：$PREBUILT_BIN"
fi

MODEL_NAME="${E2C_MODEL_NAME:-Qwen3-0.6B-Q4_K_M.gguf}"
MODEL_PATH="models/${MODEL_NAME}"
if [[ "$INCLUDE_MODEL" -eq 1 && -f "$MODEL_PATH" ]]; then
  mkdir -p "$PKG_ROOT/models"
  cp "$MODEL_PATH" "$PKG_ROOT/models/"
  echo "[pack] 已包含模型：$MODEL_PATH"
else
  echo "[pack] 未包含模型（首次執行 e2c 時會自動從 Hugging Face 下載）"
fi

# Ensure LF line endings for shell scripts
sed -i 's/\r$//' "$PKG_ROOT/install_omarchy.sh"

tar -czf "$OUT_FILE" -C "$STAGE_DIR" e2c-bundle
ls -lh "$OUT_FILE"
echo "[pack] 打包完成：$OUT_FILE"

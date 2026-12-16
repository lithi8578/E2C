#!/usr/bin/env bash
# One-step native C++ installer for Omarchy / Arch Linux (tuned for 8GB RAM, Core i5 11th Gen).
# Builds a single self-contained `e2c` ELF binary (static llama.cpp + dlopen libchewing.so.3).
# Daemon is OFF by default so it consumes 0 MB RAM when idle.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="$HOME/.local/share/e2c"
MODEL_DIR="$INSTALL_DIR/models"
BIN_DIR="$HOME/.local/bin"
MODEL_NAME="${E2C_MODEL_NAME:-Qwen3-0.6B-Q4_K_M.gguf}"

CLEANUP_BUILD=0
if [[ -n "${E2C_BUILD_DIR:-}" ]]; then
  BUILD_DIR="$E2C_BUILD_DIR"
else
  BUILD_DIR="$(mktemp -d /tmp/e2c-build-XXXXXX)"
  CLEANUP_BUILD=1
  trap '[[ "$CLEANUP_BUILD" -eq 1 ]] && rm -rf "$BUILD_DIR"' EXIT
fi

echo "=== [1/3] 安裝系統相依套件（libchewing、curl） ==="
sudo pacman -S --needed --noconfirm libchewing curl

mkdir -p "$MODEL_DIR" "$BIN_DIR"

echo "=== [2/3] 安裝或編譯單一執行檔 ${BIN_DIR}/e2c ==="
if [[ -x "$SCRIPT_DIR/bin/e2c" && "${E2C_FORCE_BUILD:-0}" != "1" ]]; then
  cp -f "$SCRIPT_DIR/bin/e2c" "$BIN_DIR/e2c"
  chmod +x "$BIN_DIR/e2c"
  echo "已安裝打包內的單一執行檔：$BIN_DIR/e2c"
else
  sudo pacman -S --needed --noconfirm base-devel cmake ninja git

  # Guard parallel jobs on <= 8GB RAM machines so g++ compiling llama.cpp won't OOM
  if [[ -n "${E2C_BUILD_JOBS:-}" ]]; then
    JOBS="$E2C_BUILD_JOBS"
  else
    CORES="$(nproc)"
    MEM_KB="$(awk '/MemTotal:/ {print $2}' /proc/meminfo 2>/dev/null || echo 0)"
    if [[ "$MEM_KB" -gt 0 && "$MEM_KB" -le 9437184 ]]; then
      JOBS=$(( CORES < 3 ? CORES : 3 ))
    else
      JOBS="$CORES"
    fi
  fi
  echo "使用 ${JOBS} 個平行編譯工作（可用 E2C_BUILD_JOBS 覆寫）..."

  CMAKE_ARGS=(
    -S "$SCRIPT_DIR/cpp"
    -B "$BUILD_DIR"
    -G Ninja
    -DCMAKE_BUILD_TYPE=Release
    -DE2C_NATIVE_CPU=ON
    -DE2C_BUILD_TESTS=OFF
  )
  if [[ -n "${E2C_LLAMA_CPP_DIR:-}" && -f "${E2C_LLAMA_CPP_DIR}/CMakeLists.txt" ]]; then
    CMAKE_ARGS+=("-DE2C_LLAMA_CPP_DIR=${E2C_LLAMA_CPP_DIR}")
  fi

  cmake "${CMAKE_ARGS[@]}"
  cmake --build "$BUILD_DIR" --target e2c -j "$JOBS"
  strip "$BUILD_DIR/e2c" || true
  cp -f "$BUILD_DIR/e2c" "$BIN_DIR/e2c"
  chmod +x "$BIN_DIR/e2c"
fi

echo "=== [3/3] 準備模型（找不到時 e2c 首次執行會自動下載） ==="
if [[ -f "$SCRIPT_DIR/models/$MODEL_NAME" ]]; then
  cp -f "$SCRIPT_DIR/models/$MODEL_NAME" "$MODEL_DIR/$MODEL_NAME"
  echo "已複製打包內的模型：$MODEL_DIR/$MODEL_NAME"
elif [[ -f "$MODEL_DIR/$MODEL_NAME" ]]; then
  echo "模型已存在：$MODEL_DIR/$MODEL_NAME"
else
  echo "首次執行 e2c 時會自動下載 ${MODEL_NAME}（約 378 MB）到 ${MODEL_DIR}/"
fi

echo ""
echo "✅ 安裝完成！單一執行檔位置：${BIN_DIR}/e2c"
ls -lh "$BIN_DIR/e2c"
if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
  echo "提醒：請確認 ~/.local/bin 在 PATH 裡（例如在 ~/.bashrc 或 ~/.zshrc 加上）："
  echo '  export PATH="$HOME/.local/bin:$PATH"'
fi
echo ""
echo "快速使用："
echo "  printf 'u/ jp6gj4y4xj04a83\n' | e2c -c   # 單次轉換 + OSC 52 複製（預設不啟用常駐）"
echo "  e2c -c                                   # 互動式 REPL（常駐於前景、關閉即釋放記憶體）"
echo "  e2c --no-model                           # 零延遲純 libchewing 模式"
echo "  e2c daemon start --idle-timeout 300      # （選用）啟動背景常駐，閒置 5 分鐘自動釋放"
echo "  printf 'u/ jp6\n' | e2c --daemon         # （選用）連線至已啟動的背景常駐"

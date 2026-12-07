#!/usr/bin/env bash
# One-step installer for Omarchy / Arch Linux (tuned for Core i5 11th Gen, 8GB RAM).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
INSTALL_DIR="$HOME/.local/share/e2c"
BIN_DIR="$HOME/.local/bin"
MODEL_NAME="${E2C_MODEL_NAME:-Qwen3-0.6B-Q4_K_M.gguf}"
MODEL_URL="${E2C_MODEL_URL:-https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/main/${MODEL_NAME}}"

echo "=== [1/4] 安裝系統相依套件（libchewing） ==="
sudo pacman -S --needed --noconfirm libchewing

echo "=== [2/4] 複製程式與模型到 ${INSTALL_DIR} ==="
mkdir -p "$INSTALL_DIR/models" "$BIN_DIR"
rm -rf "$INSTALL_DIR/e2c"
cp -r "$SCRIPT_DIR/e2c" "$INSTALL_DIR/"
cp "$SCRIPT_DIR/pyproject.toml" "$INSTALL_DIR/"

if [[ -f "$SCRIPT_DIR/models/$MODEL_NAME" ]]; then
  cp -f "$SCRIPT_DIR/models/$MODEL_NAME" "$INSTALL_DIR/models/$MODEL_NAME"
  echo "已複製打包內的模型：$INSTALL_DIR/models/$MODEL_NAME"
elif [[ ! -f "$INSTALL_DIR/models/$MODEL_NAME" ]]; then
  echo "下載模型 ${MODEL_NAME}（約 400 MB）..."
  curl -L -o "$INSTALL_DIR/models/$MODEL_NAME" "$MODEL_URL"
fi

echo "=== [3/4] 建立 Python 虛擬環境並安裝 llama-cpp-python ==="
cd "$INSTALL_DIR"
rm -rf .venv

if command -v uv >/dev/null 2>&1; then
  # Pin Python 3.12 via uv so prebuilt CPU wheel for llama-cpp-python installs in seconds
  uv venv --python 3.12 .venv
  uv pip install --python .venv/bin/python -e .
  uv pip install --python .venv/bin/python "llama-cpp-python>=0.3.9" \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
else
  python3 -m venv .venv
  .venv/bin/pip install --upgrade pip
  .venv/bin/pip install -e .
  if ! .venv/bin/pip install "llama-cpp-python>=0.3.9" \
    --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu; then
    echo "找不到對應預編譯 wheel，改為本機編譯 llama-cpp-python（需要 cmake / base-devel）..."
    sudo pacman -S --needed --noconfirm base-devel cmake
    .venv/bin/pip install "llama-cpp-python>=0.3.9"
  fi
fi

echo "=== [4/4] 建立啟動指令 ${BIN_DIR}/e2c ==="
cat > "$BIN_DIR/e2c" <<'EOF'
#!/usr/bin/env bash
# Default tuned for 4-core CPU (e.g. Core i5 11th Gen): 4 threads, top-3, OSC 52 copy
exec "$HOME/.local/share/e2c/.venv/bin/python" -m e2c.cli \
  --threads 4 \
  -n 3 \
  -c \
  "$@"
EOF
chmod +x "$BIN_DIR/e2c"

echo ""
echo "✅ 安裝完成！"
if [[ ":$PATH:" != *":$BIN_DIR:"* ]]; then
  echo "提醒：請確認 ~/.local/bin 在 PATH 裡（例如在 ~/.bashrc 或 ~/.zshrc 加上）："
  echo '  export PATH="$HOME/.local/bin:$PATH"'
fi
echo ""
echo "快速測試："
echo "  printf 'u/ jp6gj4y4xj04a83\n' | e2c"
echo "  e2c            # 進入互動輸入模式（自動載入 Qwen3-0.6B + OSC 52 複製）"
echo "  e2c --no-model # 零延遲純 libchewing 模式"

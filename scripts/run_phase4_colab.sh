#!/usr/bin/env bash
set -euo pipefail

# Phase 4 multi-model benchmark runner inside a Google Colab T4 VM.
# 由 run_phase4_colab.ps1 以背景方式啟動，所有輸出寫進 /content/E2C/run.log。
# 可調環境變數：
#   LIMIT=20      只跑前 N 句（煙霧測試用；0 = 全部）
#   RUN_PARTB=0   不另外單獨跑 data/partB/dev.jsonl（它本來就包含在 data/dev.jsonl 裡）

WORKDIR="/content/E2C"
LIMIT="${LIMIT:-0}"
RUN_PARTB="${RUN_PARTB:-1}"
export PYTHONUNBUFFERED=1
mkdir -p "$WORKDIR"
cd "$WORKDIR"

stamp() { echo "[$(date '+%H:%M:%S')] $*"; }

stamp ">>> 檢查 GPU 狀態"
if ! nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader; then
  echo "[錯誤] 這台 Colab 執行階段沒有配到 GPU！請改用不帶 -ReuseSession 執行以開新 T4。" >&2
  exit 1
fi

# 讓 CMake 找得到 nvcc（Colab 的 CUDA toolkit 在 /usr/local/cuda）
export PATH="/usr/local/cuda/bin:$PATH"
export CUDACXX="/usr/local/cuda/bin/nvcc"

stamp ">>> 安裝 libchewing3 與 huggingface_hub"
apt-get -qq update && apt-get -qq install -y libchewing3 libchewing3-data unzip > /dev/null
pip install -q -U huggingface_hub

gpu_ok() {
  python3 -c "import llama_cpp, sys; sys.exit(0 if llama_cpp.llama_supports_gpu_offload() else 1)" 2>/dev/null
}

install_cuda_llama() {
  for cu in cu124 cu123 cu122 cu121; do
    stamp ">>> 嘗試預編譯 CUDA wheel ($cu)..."
    if pip install -q --prefer-binary --only-binary=llama-cpp-python \
         --extra-index-url "https://abetlen.github.io/llama-cpp-python/whl/$cu" \
         llama-cpp-python && gpu_ok; then
      stamp ">>> 已安裝預編譯 CUDA 版 llama-cpp-python ($cu)"
      return 0
    fi
  done

  stamp ">>> 沒有可用的預編譯 CUDA wheel，現場針對 T4 (SM75) 編譯 CUDA 版"
  stamp "    Colab 只有 2 顆 vCPU，編譯很慢；已關閉用不到的 FlashAttention kernel 以縮短時間"
  stamp "    完整編譯紀錄：$WORKDIR/pip_build.log（下面只顯示 [已完成/總數] 進度）"
  set +o pipefail
  CMAKE_ARGS="-DGGML_CUDA=on -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_CUDA_FA=OFF" FORCE_CMAKE=1 \
    pip install -v --no-cache-dir --force-reinstall --no-binary=llama-cpp-python llama-cpp-python 2>&1 \
    | tee "$WORKDIR/pip_build.log" \
    | grep --line-buffered -oE '^ *\[[0-9]+/[0-9]+\]|Successfully installed llama[^ ]*|ERROR:.*|error:.*' || true
  local rc=${PIPESTATUS[0]}
  set -o pipefail
  [ "$rc" -eq 0 ] || { echo "[錯誤] 編譯 llama-cpp-python 失敗，請看 pip_build.log" >&2; return 1; }
}

# 編譯結果快取：本機上傳的 /content/llama_cpp_cuda.tgz（上次編好的成品）
CACHE_IN="/content/llama_cpp_cuda.tgz"
CACHE_OUT="$WORKDIR/llama_cpp_cuda.tgz"
SITE="$(python3 -c 'import site; print(site.getsitepackages()[0])')"
BUILT_NOW=0

if ! gpu_ok && [ -f "$CACHE_IN" ]; then
  stamp ">>> 發現編譯快取 $CACHE_IN，直接解壓使用（免編譯）"
  pip install -q diskcache jinja2 numpy typing-extensions
  tar -xzf "$CACHE_IN" -C "$SITE" || true
  gpu_ok && stamp ">>> 快取可用" || stamp ">>> 快取不相容（Python/CUDA 版本可能變了），改走安裝流程"
fi

if ! gpu_ok; then
  install_cuda_llama
  BUILT_NOW=1
fi

if [ "$BUILT_NOW" = "1" ]; then
  stamp ">>> 打包這次的編譯成品，供下次直接使用：$CACHE_OUT"
  ( cd "$SITE" && tar -czf "$CACHE_OUT" llama_cpp llama_cpp_python-*.dist-info ) \
    && ls -lh "$CACHE_OUT" || stamp "    （打包失敗，不影響本次評比）"
fi

stamp ">>> 驗證 llama-cpp-python 是否支援 GPU offload"
python3 -c "import llama_cpp, sys; ok = llama_cpp.llama_supports_gpu_offload(); print('llama_supports_gpu_offload =', ok, '| version', llama_cpp.__version__); sys.exit(0 if ok else 1)"

stamp ">>> 從 Hugging Face 下載 5 個輕量 Q4_K_M 模型"
python3 - <<'PY'
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

MODEL_REPOS = [
    "Qwen/Qwen2.5-0.5B-Instruct-GGUF",
    "unsloth/Qwen3-0.6B-GGUF",
    "Qwen/Qwen2.5-1.5B-Instruct-GGUF",
    "unsloth/gemma-3-270m-it-GGUF",
    "unsloth/gemma-3-1b-it-GGUF",
]

models_dir = Path("/content/E2C/models")
models_dir.mkdir(parents=True, exist_ok=True)
api = HfApi()
paths = []
for repo in MODEL_REPOS:
    files = api.list_repo_files(repo)
    cands = [f for f in files if f.lower().endswith(".gguf") and "q4_k_m" in f.lower()]
    if not cands:
        cands = [f for f in files if f.lower().endswith(".gguf") and "q4_k" in f.lower()]
    if not cands:
        print(f"[跳過] {repo} 找不到 Q4_K GGUF", flush=True)
        continue
    chosen = sorted(cands, key=len)[0]
    print(f"下載 {repo} -> {chosen}", flush=True)
    paths.append(hf_hub_download(repo_id=repo, filename=chosen, local_dir=str(models_dir)))
Path("/content/E2C/models_list.txt").write_text("\n".join(paths), encoding="utf-8")
PY

mapfile -t MODEL_PATHS < /content/E2C/models_list.txt

stamp ">>> GPU 煙霧測試：載入第一個模型，確認 VRAM 真的有被佔用"
python3 - "${MODEL_PATHS[0]}" <<'PY'
import subprocess, sys
from llama_cpp import Llama

def vram_mb():
    out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return int(out.strip().splitlines()[0])

before = vram_mb()
llm = Llama(model_path=sys.argv[1], n_gpu_layers=-1, n_ctx=256, logits_all=True, verbose=True)
llm.eval(llm.tokenize("台灣繁體中文：今天天氣很好".encode("utf-8")))
after = vram_mb()
delta = after - before
print(f"VRAM 使用量：{before} MB -> {after} MB（增加 {delta} MB）", flush=True)
if delta < 150:
    print("GPU_SMOKE FAIL：模型沒有放上 GPU，停止執行以免白跑 CPU", flush=True)
    sys.exit(1)
print("GPU_SMOKE OK", flush=True)
PY

LIMIT_ARGS=()
if [ "$LIMIT" -gt 0 ]; then
  LIMIT_ARGS=(--limit "$LIMIT")
  stamp ">>> LIMIT=$LIMIT：只跑前 $LIMIT 句（煙霧測試）"
fi

stamp ">>> 跑 data/dev.jsonl 多模型評比"
python3 -u scripts/eval_phase4_models.py \
  -d data/dev.jsonl \
  --strategy 3d \
  --gpu-layers -1 \
  "${LIMIT_ARGS[@]}" \
  --models "${MODEL_PATHS[@]}" \
  --report results/phase4_dev_leaderboard.json

if [ "$RUN_PARTB" = "1" ] && [ -f "data/partB/dev.jsonl" ]; then
  stamp ">>> 單獨跑 data/partB/dev.jsonl（真實對話子集）"
  python3 -u scripts/eval_phase4_models.py \
    -d data/partB/dev.jsonl \
    --strategy 3d \
    --gpu-layers -1 \
    "${LIMIT_ARGS[@]}" \
    --models "${MODEL_PATHS[@]}" \
    --report results/phase4_partb_dev_leaderboard.json
fi

stamp ">>> Phase 4 全部完成！報告位於 /content/E2C/results/"
ls -lh results/phase4_*.json

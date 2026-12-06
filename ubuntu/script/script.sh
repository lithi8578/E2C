cd "/mnt/c/visual studio code storage/Project/E2C"

# 1. 安裝 libchewing3 與 Python 環境
sudo apt update && sudo apt install -y libchewing3 libchewing3-data python3-venv python3-pip
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dataset]"

# 2. Phase 0 驗證：測試 libchewing 候選與 OSC 52 剪貼簿
printf 'u/ jp6gj4y4xj04a83\n' | python3 -m e2c.cli --candidates --copy

# 3. Phase 1（先跑 30 句自訂題庫）
python3 scripts/build_dataset.py --backend pypinyin
python3 scripts/eval_baseline.py --report results/baseline_custom.json

# 4. Phase 1（加上 GitHub SIGHAN 繁中資料集 200 句）
git clone --depth 1 https://github.com/onebula/sighan_raw.git /tmp/sighan_raw
python3 scripts/build_dataset.py \
  --backend pypinyin \
  --sighan-dir /tmp/sighan_raw/pair_data/traditional \
  --sighan-limit 200 \
  -o data/eval_sighan200.jsonl

python3 scripts/eval_baseline.py \
  --dataset data/eval_sighan200.jsonl \
  --report results/baseline_sighan200.json

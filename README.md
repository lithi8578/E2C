# E2C（注音亂碼轉中文）實驗專案

詳見 [分階段實驗計畫.md](./分階段實驗計畫.md) 與 [注音亂碼轉中文 Terminal App：設計討論紀錄.md](./注音亂碼轉中文%20Terminal%20App：設計討論紀錄.md)。

## 快速開始（在 WSL Ubuntu / Kali 內執行）

### 1. 進入專案目錄並安裝系統套件

```bash
cd "/mnt/c/visual studio code storage/Project/E2C"
sudo apt update && sudo apt install -y libchewing3 libchewing3-data python3-venv python3-pip
```

### 2. 建立 Python 虛擬環境並安裝 Phase 1 依賴

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dataset]"
# （選配）若要對多音字更精準的反推注音，可再裝 g2pw：
# pip install g2pw
```

### 3. Phase 0 驗證：測試大千映射、`libchewing` 候選與 OSC 52 複製

```bash
# 單元測試（查表、反引號切段、OSC 52）
python3 -m unittest discover -s tests -v

# 直接透過 stdin 測試預設解碼 + 顯示詞級/字級候選 + OSC 52 複製
printf 'u/ jp6gj4y4xj04a83\n' | python3 -m e2c.cli --candidates --copy

# 啟動互動式 REPL（可用 `...` 包裹標點或英文）
python3 -m e2c.cli --candidates --copy
# 輸入範例：ji3v,3x7u4e7t/6g4`,`u/ jp6`UTF-8`
```

### 4. Phase 1 實驗：建置題庫並跑出 Baseline 分數

```bash
# (A) 先用內建 30 句終端機自訂題庫快速試跑
python3 scripts/build_dataset.py --backend pypinyin
python3 scripts/eval_baseline.py --report results/baseline_custom.json

# (B) 加入 GitHub 現成 SIGHAN 繁中資料集（約 200 句 + 自訂 30 句）
git clone --depth 1 https://github.com/onebula/sighan_raw.git /tmp/sighan_raw
python3 scripts/build_dataset.py \
  --backend pypinyin \
  --sighan-dir /tmp/sighan_raw/pair_data/traditional \
  --sighan-limit 200 \
  -o data/eval_sighan200.jsonl

python3 scripts/eval_baseline.py \
  --dataset data/eval_sighan200.jsonl \
  --report results/baseline_sighan200.json
```

### 5. Phase 2 實驗：用輕量模型（Qwen2.5-0.5B Q4）驗算 Surprisal 與裁判勝率

```bash
# (1) 安裝 llama-cpp-python（優先使用預編譯輪檔；若現場編譯請確認已裝 cmake / build-essential）
pip install llama-cpp-python

# (2) 下載 Qwen2.5-0.5B-Instruct Q4_K_M 模型（約 400 MB）
mkdir -p models
curl -L -o models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf

# (3) 先用台灣讀音修正表重跑一次 30 句乾淨版 Baseline
python3 scripts/build_dataset.py --backend pypinyin
python3 scripts/eval_baseline.py --report results/baseline_custom_tw.json

# (4) 快速測試比較幾句話的分數
python3 scripts/inspect_surprisal.py \
  -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --compare "我寫了一個程式" "我寫了一各城市" "我寫了一個成事"

# (5) 對所有 Baseline 錯句跑逐字 Surprisal 與裁判勝率統計
python3 scripts/inspect_surprisal.py \
  -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  --baseline results/baseline_custom_tw.json \
  -o results/phase2_custom_qwen05b.json
```

### 6. Phase 3 實驗：對照 3A（單字三級）/ 3B（詞級＋鄰近擴散）/ 3C（＋順位權重）

```bash
# (1) 在 30 句自訂題庫上跑三組對照（預設換行前綴）
python3 scripts/eval_phase3.py \
  -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  -d data/eval.jsonl \
  --report results/phase3_custom_qwen05b.json

# (2) 測試加上簡短繁中前綴是否更準、更少誤觸
python3 scripts/eval_phase3.py \
  -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  -d data/eval.jsonl \
  --prefix $'台灣繁體中文：\n' \
  --report results/phase3_custom_qwen05b_twprefix.json

# (3) 拿 SIGHAN 前 50 句跑大樣本驗證
python3 scripts/eval_phase3.py \
  -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf \
  -d data/eval_sighan200.jsonl \
  --limit 50 \
  --experiments 3a 3b 3c \
  --report results/phase3_sighan50_qwen05b.json

# (4) 直接用互動式 REPL 試打看看（輸出前 3 名機率 + OSC 52 複製）
python3 -m e2c.cli -m models/qwen2.5-0.5b-instruct-q4_k_m.gguf -n 3 -c
```

### 7. Phase 5 正式版：C++20 單一執行檔（靜態內嵌 `llama.cpp` + 自動下載模型 + 預設關閉 Daemon）

```bash
# 編譯 C++ 單一執行檔與單元測試（僅需 g++、cmake、ninja、libchewing3、curl）
cmake -S cpp -B cpp/build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
./cpp/build/e2c_tests

# 直接執行（找不到模型時自動從 Hugging Face 下載 Qwen3-0.6B-Q4_K_M.gguf，約 378 MB）
printf 'u/ jp6gj4y4xj04a83\n' | ./cpp/build/e2c -c
./cpp/build/e2c -c

# 選用背景常駐（預設關閉，對 8GB RAM 舊電腦零常駐開銷；閒置 300 秒自動退出釋放記憶體）
./cpp/build/e2c daemon start --idle-timeout 300
printf 'ji3vu,3xk7u ek4t/6g4\n' | ./cpp/build/e2c --daemon
./cpp/build/e2c daemon stop
```

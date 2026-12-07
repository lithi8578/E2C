以下為 **E2C（注音亂碼轉中文 Terminal App）** 到目前為止的完整工作整理：

---

### 1. 已定案的產品規格與原則
- **目標平台**：主流 Linux 圖形化終端機（含 WSL，UTF-8），不處理純 TTY 字型與 Windows 原生 Console。
- **輸入與轉義**：由 App 自己的 REPL 或 `stdin` 讀整行；標點與英文用反引號 `` `...` `` 包裹原樣保留（同時提供語境給語言模型）。
- **剪貼簿**：統一使用 **OSC 52** 終端機跳脫序列（跨 Wayland / X11 / WSL / SSH）。
- **核心原則**：不做互動選字 UI；大千鍵盤→注音用確定性查表，`libchewing` 產生合法候選，**輕量語言模型只算通順度分數（log-likelihood），絕不生成文字**。

---

### 2. 已建立的程式與文件架構

| 類別 | 檔案 | 功能說明 |
| :--- | :--- | :--- |
| **設計與計畫** | [設計討論紀錄.md](file:///C:/visual%20studio%20code%20storage/Project/E2C/注音亂碼轉中文%20Terminal%20App：設計討論紀錄.md)<br>[分階段實驗計畫.md](file:///C:/visual%20studio%20code%20storage/Project/E2C/分階段實驗計畫.md) | 需求取捨、Phase 0～5 實驗規劃與白話術語對照 |
| **核心引擎 (`e2c/`)** | [keymap.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/e2c/keymap.py)、[parser.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/e2c/parser.py)、[clipboard.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/e2c/clipboard.py) | 大千 41 鍵雙向查表、反引號原樣切段、OSC 52 剪貼簿 |
| | [chewing_engine.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/e2c/chewing_engine.py) | `libchewing3` ctypes 封裝（記憶體隔離詞庫、詞級+字級候選、CP950 簡體候選過濾、長度防呆） |
| | [lm_scorer.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/e2c/lm_scorer.py) | `llama-cpp-python` 評分器（UTF-8 位元組對齊、KV-Cache 前綴重用、零成本單次 forward 候選對比、支援 `--gpu-layers`） |
| | [beam_decoder.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/e2c/beam_decoder.py) | 位置對齊的 Lattice Beam Search，內建 `3a` / `3b` / `3c` / `3d` 四種策略與溫度 Softmax |
| | [metrics.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/e2c/metrics.py)、[cli.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/e2c/cli.py) | 嚴格／忽略 `他她、你妳` 雙指標、互動式 REPL（已整合 `3d` 與前 N 名機率輸出） |
| **資料與評測 (`scripts/`)** | [build_dataset.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/scripts/build_dataset.py)、[prepare_partB.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/scripts/prepare_partB.py)、[verify_dataset_chewing.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/scripts/verify_dataset_chewing.py) | Part A/B 清理、品質過濾、台灣讀音轉換與 `libchewing` 讀音自檢 |
| | [eval_baseline.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/scripts/eval_baseline.py)、[inspect_surprisal.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/scripts/inspect_surprisal.py)、[eval_phase3.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/scripts/eval_phase3.py)、[eval_phase4_models.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/scripts/eval_phase4_models.py) | Phase 1～4 各階段量化評測腳本 |
| **Colab 遠端工具** | [run_phase4_colab.ps1](file:///C:/visual%20studio%20code%20storage/Project/E2C/scripts/run_phase4_colab.ps1)、[run_phase4_colab.sh](file:///C:/visual%20studio%20code%20storage/Project/E2C/scripts/run_phase4_colab.sh)、[phase4_colab_t4.ipynb](file:///C:/visual%20studio%20code%20storage/Project/E2C/notebooks/phase4_colab_t4.ipynb) | PowerShell + `google-colab-cli` 一鍵跑 T4 GPU 評比（含網頁版 Notebook 備案） |
| **測試與隱私** | [test_phase0.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/tests/test_phase0.py)、[test_phase2.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/tests/test_phase2.py)、[test_phase3.py](file:///C:/visual%20studio%20code%20storage/Project/E2C/tests/test_phase3.py)、[.gitignore](file:///C:/visual%20studio%20code%20storage/Project/E2C/.gitignore) | 18 項單元測試全數通過；`.gitignore` 已排除私人對話資料與模型權重 |

---

### 3. 測試資料集整理成果（`data/`）
- **Part A（已整理完成）**：[data/partA/dev.jsonl](file:///C:/visual%20studio%20code%20storage/Project/E2C/data/partA/dev.jsonl)（89 句，含自訂終端機句與剔除 `*_error.txt`、修正台灣讀音後的 SIGHAN 句）。
- **Part B（已從私人對話整理完成）**：
  - 原始 336 筆對話 → 移除無關 ID／對話名稱／程式碼／網址／路徑並切句去重 → 514 句候選。
  - 依 [haiku_filter_prompt_partB.md](file:///C:/visual%20studio%20code%20storage/Project/E2C/data/partB/haiku_filter_prompt_partB.md) 逐句審查（零改寫）：**保留 409 句**、移除 105 句（錯字 28、貼上內容 67、殘缺 6、特殊符號 4），完整紀錄在 [filter_decisions.jsonl](file:///C:/visual%20studio%20code%20storage/Project/E2C/data/partB/filter_decisions.jsonl)。
  - 轉換為台灣注音＋大千按鍵（409 句 100% 通過雙向一致檢查），並切分為：
    - [data/dev.jsonl](file:///C:/visual%20studio%20code%20storage/Project/E2C/data/dev.jsonl)：**334 句**（Part A 89 + Part B dev 245，供調參與選模型）
    - [data/test.jsonl](file:///C:/visual%20studio%20code%20storage/Project/E2C/data/test.jsonl)：**164 句**（Part B test，保留到最後定案才跑）

---

### 4. 已完成的實驗與關鍵數據（本機 Ultra 7 258V 純 CPU）

- **Phase 0（管線驗證）**：完成；18/18 單元測試通過。
- **Phase 1（純 `libchewing` Baseline）**：
  - 自訂 30 句（修正台灣讀音後，[baseline_custom_tw.json](file:///C:/visual%20studio%20code%20storage/Project/E2C/results/baseline_custom_tw.json)）：逐字 **92.73%**、整句 **46.67%**；錯字 **79.3% 在前 3 名、100% 在前 20 名**，證實重排上限極高。
  - 舊版 SIGHAN+自訂 230 句（[baseline_sighan200.json](file:///C:/visual%20studio%20code%20storage/Project/E2C/results/baseline_sighan200.json)）：逐字 **91.82%**、整句 **25.65%**，錯字 **81.9% 在前 3 名**；也藉此抓出 SIGHAN `*_error.txt` 與 `pypinyin` 兩岸讀音問題。
- **Phase 2（裁判模型驗證：`Qwen2.5-0.5B-Instruct Q4_K_M`）**：
  - 載入僅 **~185 ms**，單句評分 **~97 ms**（自訂） / **~164 ms**（SIGHAN）。
  - 一對一裁判勝率：自訂錯句 **16/16（100%）**（[phase2_custom_qwen05b.json](file:///C:/visual%20studio%20code%20storage/Project/E2C/results/phase2_custom_qwen05b.json)）、SIGHAN 錯句 **43/50（86%）**（[phase2_sighan50_qwen05b.json](file:///C:/visual%20studio%20code%20storage/Project/E2C/results/phase2_sighan50_qwen05b.json)）。
- **Phase 3（演算法迭代與定型）**：
  - 自訂 30 句（[phase3_custom_qwen05b_twprefix.json](file:///C:/visual%20studio%20code%20storage/Project/E2C/results/phase3_custom_qwen05b_twprefix.json)）：從 Baseline **46.7%** → `3a` 單字 **70.0%** → `3b` 詞級+擴散 **83.3%** → `3c` 加順位權重與 `台灣繁體中文：\n` 前綴 **86.7%**（逐字 **98.86%**），但平均耗時 5.6 秒。
  - 導入 **`exp3d_logit_probe_top3`（零成本候選對比 + Top-3）**，在 **Part B 真實句前 30 句**與 `3c` 正面對決（[phase3_partb30_3d_vs_3c.json](file:///C:/visual%20studio%20code%20storage/Project/E2C/results/phase3_partb30_3d_vs_3c.json)）：
    - Baseline：**60.0%** 句準 / **97.20%** 字準
    - 舊冠軍 `3c`：**76.7%** 句準 / **98.67%** 字準 / +6 救回 -1 改壞 / **7,537 ms**（214.8 次 LM 呼叫）
    - **新極速 `3d`**：**76.7%** 句準（Top-3 **86.7%**）/ **98.53%** 字準 / **+5 救回、0 改壞** / **1,175 ms**（25.5 次 LM 呼叫，**快 6.4 倍**）→ **演算法正式定型**。

---

### 5. 目前停下的位置與後續待辦
- **目前進度**：剛切回 Windows PowerShell + 官方 `google-colab-cli` 工作流準備跑 **Phase 4（Colab T4 五模型橫向 PK）**，已修完腳本的 30 秒逾時問題與 `llama-cpp-python` 強制 CUDA（SM75）驗證，尚未完成正式跑分。
- **之後要繼續時的待辦順序**：
  1. （可選）在 Linux/Colab 跑一次 `verify_dataset_chewing.py` 確認 `data/dev.jsonl` 與 `data/test.jsonl` 沒有漏網的破音字。
  2. 執行 `.\scripts\run_phase4_colab.ps1 -Gpu T4` 取得 5 個輕量模型（Qwen2.5-0.5B / Qwen3-0.6B / Qwen2.5-1.5B / Gemma-3-270M / Gemma-3-1B）在 `dev.jsonl` 上的排行榜，選出冠軍模型。
  3. 用冠軍模型在未動過的 `test.jsonl`（164 句）跑最終驗收，並回本機 Ultra 7 258V CPU 測延遲，拍板最終發行形式（Python 或移植 C++／Rust）。
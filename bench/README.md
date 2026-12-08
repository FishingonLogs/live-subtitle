# Colab 準確度測試

在 Colab 選 GPU 執行階段（T4 或 L4），依序跑下面幾格。

```bash
# 1. 取得專案與套件（Python 3.12）
!git clone https://github.com/FishingonLogs/live-subtitle && cd live-subtitle && git checkout bench/colab-r1
%cd live-subtitle
!pip install -q -e '.[intel]' -r bench/requirements-bench.txt

# 2. 自測（約數分鐘，不跑 LLM 與 COMET）
!python bench/colab_bench.py --smoke --out /content/bench-smoke

# 3. 正式跑（n=250、7 級、5 個 LLM；耗時數小時，建議把 --out 放 Drive 以便斷線後 --resume）
!python bench/colab_bench.py --out /content/drive/MyDrive/bench-r1 --resume
```

- Ollama 由腳本自動安裝（`curl -fsSL https://ollama.com/install.sh | sh`，需 apt 的 zstd）、背景啟動並 `ollama pull`；可重跑。權重 digest 不在 `OLLAMA_WEIGHT_DIGESTS` 內的模型會被跳過並記錄原因。
- 常用參數：`--n 100`、`--stages asr,mt,e2e`、`--tiers cpu-low,nvidia-high`、`--llms gemma3:4b,phi4-mini`（空字串＝不測 LLM）、`--no-comet`、`--cache`（FLEURS 音檔與模型快取，預設 `~/.cache/livesub-bench`）。
- 每完成一個等級／模型就寫一次 `results.json`；斷線後加 `--resume`（`n` 須相同）只補未完成的項目。不加 `--resume` 會覆寫 `--out`。

## 輸出（`--out`）

- `results.json`：環境（GPU、套件版本、commit、n、seed、偏差說明）與 asr / mt / e2e 各系統指標。
- `samples.jsonl`：每句每系統的原文、參考、輸出與句級分數（asr 為 CER/WER，mt/e2e 為 chrF，另有 COMET）。
- `summary.md`：A（辨識）、B（純文字翻譯）、C（端到端）三張表，各附 5 個錯例。結束時也會印在終端機，最後一行 `BENCH_DONE <out>`。

## 方法備註

- 資料：FLEURS test（CC-BY-4.0）`cmn_hans_cn` 與 `en_us`，以句子 id 對齊，固定 seed 抽樣；同 id 多個錄音取第一個。
- 辨識：語言 auto（比照 pipeline final）；zh 句帶 `ZH_PROMPT`、en 句不帶，再經 `textproc.clean`。zh 指標為 CER（OpenCC 統一字形、去標點），en 為 WER（小寫去標點，未做數字正規化）。
- intel-gpu / intel-gpu-lite 在 Colab 沒有 Intel GPU，OpenVINO 改用 CPU；速度僅供參考。
- 翻譯 COMET 使用 `Unbabel/wmt22-comet-da`；翻譯只用 quickmt 與 Ollama 允許清單內的模型。

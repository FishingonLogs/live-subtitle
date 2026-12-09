# Colab 準確度測試

在 Colab 選 GPU 執行階段（第一輪 T4 或 L4；第二輪的 voxtral 需要 16 GB 以上 GPU，請用 L4），依序跑下面幾格。

```bash
# 1. 取得專案與套件（Python 3.12）
!git clone https://github.com/FishingonLogs/live-subtitle && cd live-subtitle && git checkout <分支>
%cd live-subtitle
!pip install -q -e '.[intel]' -r bench/requirements-bench.txt

# 2. 第二輪要用的 token（cohere-transcribe 是 gated，需先在 HF 網頁同意條款）
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")

# 3. 自測（約數分鐘，不跑 LLM／COMET／asr2／madlad／punct-xlmr）
!python bench/colab_bench.py --smoke --out /content/bench-smoke

# 4. 正式跑（n=250；耗時數小時，--out 放 Drive 以便斷線後 --resume；--log 會一併打包）
!python bench/colab_bench.py --out /content/bench-r2 --resume --log /content/bench-r2.log 2>&1 | tee /content/bench-r2.log
```

## 第二輪的 stage 與參數

預設 `--stages asr,asr2,punct,mt,e2e,longseg`。

- `asr`：原有 7 級辨識（`--tiers`，預設全部）。
- `asr2`：`--asr2 cohere-transcribe,voxtral-realtime,nemotron-asr-stream`（預設全部，空字串＝不測；不受 `--tiers` 影響）。只下載 `BENCH_CANDIDATES` 釘選的 revision，用 transformers 原生類別推論，不開 `trust_remote_code`。結果與 `asr` 同表（system＝模型 key），模型自帶標點保留。條件不足時記 `status: skipped` 與原因：沒有 CUDA、沒有 `HF_TOKEN` 或未同意 gated 條款（cohere）、GPU 記憶體小於 15.5 GiB（voxtral，T4 會略過）、依賴沒裝或版本過舊。
- `punct`：取 `--punct-tier`（預設 `nvidia-high`，沒有辨識輸出會先跑）的 zh 辨識結果，用兩種方式補標點：`punct-xlmr`（ONNX，onnxruntime＋sentencepiece 自行推論，只載入釘選 revision 的 `config.yaml`／`model.onnx`／`sp.model`）與 Ollama `gemma3:1b`（prompt 只准加標點；輸出若改了非標點字元就退回原文並計數）。中文標點一律轉全形。記錄每句加標點耗時，結果在 summary 的 P 節；各自接 quickmt 的端到端在 C 節（`nvidia-high+punct-xlmr+quickmt`，與 `nvidia-high+quickmt` 並列）。
- `mt`：quickmt、`--mt-extra madlad400-3b-mt`（預設；空字串＝不測）、`--llms`。madlad 下載釘選 revision 後用 `ct2-transformers-converter` 轉 CT2（cuda 用 float16、cpu 用 int8，結果快取在 `--cache/ct2/`），以 `<2en>`／`<2zh>` 前綴翻譯，en→zh 轉台灣正體。
- `--llms` 預設 `gemma3:4b,gemma3:12b,translategemma:4b,gemma4:e2b,gemma4:e4b,llama3.1:8b`。translategemma 使用模型卡規定的單一 user 訊息 prompt（zh 目標語言標為 `Chinese (zh-TW)`）；其餘沿用原 prompt。Ollama 一律驗證權重 digest。
- `e2e`：各等級、各 asr2 系統、各標點還原版本都接 quickmt。
- `longseg`：FLEURS 句子接成約 60 秒串流（`--longseg-streams` 每語言串數，預設 4），經 SileroVAD＋Segmenter 依該等級段長上限切段，逐段辨識＋quickmt；算整串 CER/WER、對齊後 chrF／COMET 與每段延遲（Colab 速度僅供參考）。`--punct-tier` 另跑「punct-xlmr 補標點後再翻譯」一組。COMET 在所有系統跑完、引擎釋放後才載入。

其他參數：`--n 100`、`--no-comet`、`--cpu-only`、`--cache`、`--log <檔>`（結束時與 `--out` 一起打包）。每完成一項就寫一次 `results.json`；斷線後加 `--resume`（`n` 須相同）只補未完成的項目。不加 `--resume` 會覆寫 `--out`。

## 結束打包

run 結束會把 `--out` 資料夾（與 `--log` 檔，若有）打成 `<out>.tar.gz`，並印出路徑與 sha256。看到 `已打包` 後下載該檔，確認 sha256 再關執行階段。

## 輸出（`--out`）

- `results.json`：環境與 asr / punct / mt / e2e 各系統指標。
- `samples.jsonl`：每句每系統的原文、參考、輸出與句級分數（asr 為 CER/WER，mt/e2e 為 chrF，另有 COMET；asr 另有 `score_numnorm`）。stage 為 `asr`／`punct`／`mt`／`e2e`／`longseg`（每串整段辨識與譯文）／`longseg_pair`（對齊後句對，供 resume 補 COMET）。
- `summary.md`：A（辨識，含 asr2）、P（標點還原）、B（純文字翻譯）、C（端到端），各附 5 個錯例。結束時也會印在終端機，最後一行 `BENCH_DONE <out>`。

## 方法備註

- 資料：FLEURS test（CC-BY-4.0）`cmn_hans_cn` 與 `en_us`，以句子 id 對齊，固定 seed 抽樣；同 id 多個錄音取第一個。
- 辨識：Whisper 系列語言 auto（比照 pipeline final），zh 句帶 `ZH_PROMPT`、en 句不帶，再經 `textproc.clean`。zh 指標為 CER（OpenCC 統一字形、去標點），en 為 WER（小寫去標點）。
- 數字正規化：另外多算一份 `*_numnorm`（zh CER、en WER、MT 的 chrF）。中文把數字寫法（二十三、一百零五、三點五、百分之十、三萬五千…）轉阿拉伯數字，英文把數字詞（twenty three、one hundred and five、three point five、50 percent…）轉數字，皆為自行實作、不引入額外套件。原始分數保留，summary 兩者並列。
- 速度門檻：結果含 `p90_sec`；summary 以 Colab 的 p90 對照門檻（辨識每段 ≤1.2 s、翻譯每句 ≤0.5 s）標示「符合／超過」。Colab 硬體與實際使用者機器不同，速度僅供參考。
- intel-gpu / intel-gpu-lite 在 Colab 沒有 Intel GPU，OpenVINO 改用 CPU；速度僅供參考。
- 記憶體：Colab 約 12 GB，LLM 與 COMET 不同時載入（LLM 翻完先卸載再評分）；madlad 與 asr2 模型同樣在評分或下一個模型前釋放。
- 翻譯 COMET 使用 `Unbabel/wmt22-comet-da`；模型只用 `livesub.models` 的 REGISTRY／BENCH_CANDIDATES 與 Ollama 允許清單。

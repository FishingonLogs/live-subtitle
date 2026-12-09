# Colab 準確度測試

在 Colab 選 GPU 執行階段（第一輪 T4 或 L4；第二輪的 voxtral 需要 16 GB 以上 GPU，請用 L4），依序跑下面幾格。

相依衝突：`unbabel-comet` 2.2.x 要求 `transformers<5`、`huggingface-hub<1`、`numpy<2`，asr2（Nemotron 需 `transformers>=5.13`）與它衝突，所以**分兩個環境**：

| 環境 | 安裝 | 負責的 stage |
|---|---|---|
| asr2 venv | `requirements-bench.txt` ＋ `requirements-asr2.txt` | `asr2`、`madlad-convert`（可加 `longseg` 跑 asr2 系統，`--no-comet`） |
| 主環境 | `requirements-bench.txt` ＋ `requirements-comet.txt` | 其餘全部（`asr`、`punct`、`mt`、`e2e`、`longseg`），`--resume` 讀回 asr2 結果並補 longseg 的 COMET |

```bash
# 1. 取得專案（Python 3.12）
!git clone https://github.com/FishingonLogs/live-subtitle && cd live-subtitle && git checkout <分支>
%cd live-subtitle

# 2. 第二輪要用的 token（cohere-transcribe 是 gated，需先在 HF 網頁同意條款）
import os
from google.colab import userdata
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")

# 3. asr2 venv：只跑 asr2 與 madlad 轉檔（轉檔需「高 RAM 執行階段」，可用 RAM >= 14 GB）
!python -m venv /content/venv-asr2 && /content/venv-asr2/bin/pip install -q -e '.[intel]' -r bench/requirements-bench.txt -r bench/requirements-asr2.txt
!/content/venv-asr2/bin/python bench/colab_bench.py --stages asr2,madlad-convert --out /content/bench-r2 --log /content/bench-r2.log
# 可選：asr2 系統的 longseg 也在這個 venv 跑（不計 COMET，`--tiers ""` 表示不跑各等級）
!/content/venv-asr2/bin/python bench/colab_bench.py --stages longseg --tiers "" --no-comet --out /content/bench-r2 --resume

# 4. 主環境：其餘 stage；--resume 讀回 asr2／轉檔結果，longseg 的 COMET 在這裡補
!pip install -q -e '.[intel]' -r bench/requirements-bench.txt -r bench/requirements-comet.txt
!python bench/colab_bench.py --out /content/bench-r2 --resume --log /content/bench-r2.log 2>&1 | tee -a /content/bench-r2.log

# 自測（約數分鐘，不跑 LLM／COMET／asr2／madlad／punct-xlmr；單一環境即可）
!python bench/colab_bench.py --smoke --out /content/bench-smoke
```

`--out` 放 Drive 以便斷線後 `--resume`；步驟 3 與 4 必須用同一個 `--out` 與 `--n`。主環境若沒裝 COMET（或加了 `--no-comet`），需要 COMET 的段落不會消失：summary 開頭註明未計算與原因，best_combo 在 C 節以一列 `best-combo`（skipped＋原因）呈現。

## 第二輪的 stage 與參數

預設 `--stages asr,asr2,madlad-convert,punct,mt,e2e,longseg`。

- `asr`：原有 7 級辨識（`--tiers`，預設全部）。
- `asr2`：`--asr2 cohere-transcribe,voxtral-realtime,nemotron-asr-stream`（預設全部，空字串＝不測；不受 `--tiers` 影響）。只下載 `BENCH_CANDIDATES` 釘選的 revision，用 transformers 原生類別推論，不開 `trust_remote_code`。結果與 `asr` 同表（system＝模型 key），模型自帶標點保留。下載時排除 `*.nemo`、`*.py`、`*.png` 等不需要的檔案。dtype 依 `torch.cuda.get_device_capability()`：compute capability >= 8（L4、A100）用 bf16，T4 等用 float16，實際 dtype 寫進結果的 `compute_type`。每個模型正式計時前中英各暖機一次（並確認輸出是 `str`）。條件不足時記 `status: skipped` 與原因：沒有 CUDA、沒有 `HF_TOKEN` 或未同意 gated 條款（cohere；以例外型別／HTTP 401、403 判斷）、GPU 記憶體小於 15.5 GiB（voxtral，T4 會略過）、依賴沒裝或版本過舊。
- `punct`：取 `--punct-tier`（預設 `nvidia-high`，沒有辨識輸出會先跑）的 zh 辨識結果，**先去掉既有標點**再用兩種方式補標點：`punct-xlmr`（ONNX，onnxruntime＋sentencepiece 自行推論，只載入釘選 revision 的 `config.yaml`／`model.onnx`／`sp.model`）與 Ollama `gemma3:1b`（prompt 只准加標點；比對用 casefold，輸出保留原大小寫；若改了非標點字元就退回原文並另計「退回」次數與比例，退回句不計入「補標點後有標點比例」）。中文標點一律轉全形。逐句 try/except，失敗句退回原 hyp 並計入錯誤。CER 與 asr 表同分母（全部中文參考，含空輸出）。記錄每句加標點耗時，結果在 summary 的 P 節；各自接 quickmt 的端到端在 C 節（`nvidia-high+punct-xlmr+quickmt`，與 `nvidia-high+quickmt` 並列）。
- `madlad-convert`（在 asr2 venv 跑）：下載釘選 revision 後用 `ct2-transformers-converter --quantization int8_float16`（沒有 CUDA 時 `int8`）轉 CT2，結果放 `--cache/ct2/`。前置檢查：`ctranslate2 >= 4.9.1`（舊版轉出的權重輸出錯誤，見 OpenNMT/CTranslate2 PR #2161，否則記 `error` 並說明）、可用 RAM >= 14 GB（不足記 `skipped`：需高 RAM 執行階段）。轉完用 3 句 en→zh、3 句 zh→en 做 sanity（輸出非空、含目標語言字元、與輸入不同），不通過記 `error` 並把該目錄改名為 `.failed`。結果在 `results.json` 的 `convert` 與 summary 的 M 節。
- `mt`：quickmt、`--mt-extra madlad400-3b-mt`（預設；空字串＝不測）、`--llms`。madlad 在主環境**只載入已轉好的 CT2 目錄**（不下載、不轉檔；沒有成功的轉檔就 `skipped` 並指向 `madlad-convert`），進入 madlad 前先 `release_comet()`，以 `<2en>`／`<2zh>` 前綴翻譯，en→zh 轉台灣正體。quickmt、madlad 每個方向先做一次不計時的翻譯再收樣本。
- `--llms` 預設 `gemma3:4b,gemma3:12b,translategemma:4b,gemma4:e2b,gemma4:e4b,llama3.1:8b`。translategemma 使用模型卡規定的單一 user 訊息 prompt（zh 目標語言標為 `Chinese (zh-TW)`）；其餘沿用原 prompt。Ollama 一律驗證權重 digest；請求帶頂層 `think: false`（避免 gemma4 把 token 花在 thinking 而回傳空字串），回傳空字串視為錯誤。暖機失敗也會卸載模型；載入 COMET 前用 `ollama ps` 確認沒有常駐模型，仍有就再 `stop` 並等待，最終仍有則延後評分（譯文已存、summary 備註原因）。
- `e2e`：各等級、各 asr2 系統、各標點還原版本都接 quickmt。
- `longseg`：FLEURS 句子接成約 60 秒串流（`--longseg-streams` 每語言串數，預設 4），經 SileroVAD＋Segmenter 依該等級段長上限切段，逐段辨識＋quickmt；算整串 CER/WER、對齊後 chrF／COMET 與每段延遲（Colab 速度僅供參考）。`--punct-tier` 另跑「punct-xlmr 補標點後再翻譯」一組。COMET 在所有系統跑完、引擎釋放後才載入。

其他參數：`--n 100`、`--no-comet`、`--cpu-only`、`--cache`、`--log <檔>`（結束時與 `--out` 一起打包）。每完成一項就寫一次 `results.json`；斷線後加 `--resume`（`n` 須相同）只補未完成的項目。不加 `--resume` 會覆寫 `--out`。

## 結束打包

run 結束會把 `--out` 資料夾（與 `--log` 檔，若有）打成 `<out>.tar.gz`，並印出路徑與 sha256。看到 `已打包` 後下載該檔，確認 sha256 再關執行階段。

## 輸出（`--out`）

- `results.json`：環境與 asr / punct / mt / e2e 各系統指標。
- `samples.jsonl`：每句每系統的原文、參考、輸出與句級分數（asr 為 CER/WER，mt/e2e 為 chrF，另有 COMET；asr 另有 `score_numnorm`）。stage 為 `asr`／`punct`／`mt`／`e2e`／`longseg`（每串整段辨識與譯文）／`longseg_pair`（對齊後句對，供 resume 補 COMET）。
- `summary.md`：A（辨識，含 asr2）、P（標點還原）、B（純文字翻譯）、C（端到端），各附 5 個錯例；M（madlad 轉檔）、L（長音訊切段）。結束時也會印在終端機，最後一行 `BENCH_DONE <out>`。

## 方法備註

- 資料：FLEURS test（CC-BY-4.0）`cmn_hans_cn` 與 `en_us`，以句子 id 對齊，固定 seed 抽樣；同 id 多個錄音取第一個。
- 辨識：Whisper 系列語言 auto（比照 pipeline final），zh 句帶 `ZH_PROMPT`、en 句不帶，再經 `textproc.clean`。zh 指標為 CER（OpenCC 統一字形、去標點），en 為 WER（小寫去標點）。
- 數字正規化：另外多算一份 `*_numnorm`（zh CER、en WER、MT 的 chrF）。中文把數字寫法（二十三、一百零五、三點五、百分之十、三萬五千、3萬5千、2.5億、100萬、百分之50…）轉阿拉伯數字，英文把數字詞（twenty three、a hundred and twenty、5 million、1.5 billion、three point five、50 percent…）轉數字，無法解析就保留原文，皆為自行實作、不引入額外套件。numnorm 計分保留小數點與百分號（三點五≠三十五、fifty percent≠50）。原始分數保留，summary 兩者並列。
- 錯誤處理：asr／asr2／mt／e2e／punct 每個系統逐方向記錄 attempts、ok、empty、errors、timeouts（`health`）；任一方向成功率 < 80% 就 `status: error`（`--resume` 會重跑，並移除舊樣本）。失敗或逾時的句子以實際耗時（逾時以逾時秒數）計入 p50/p90。summary 各表有「錯誤／空輸出」欄。
- 百分位：全檔統一 nearest-rank（`colab_bench.pctl`）；longseg 回傳的 `np.percentile` 值在讀取後用原始延遲重算。
- resume：`samples.jsonl` 壞掉的行（寫到一半被中斷）略過並警告、並重寫檔案；`ensure_asr` 核對系統的 (語言, ID) 集合完整，不完整就重跑。
- 速度門檻：結果含 `p90_sec`；summary 以 Colab 的 p90 對照門檻（辨識每段 ≤1.2 s、翻譯每句 ≤0.5 s）標示「符合／超過」。Colab 硬體與實際使用者機器不同，速度僅供參考。
- intel-gpu / intel-gpu-lite 在 Colab 沒有 Intel GPU，OpenVINO 改用 CPU；速度僅供參考。
- 記憶體：Colab 約 12 GB，LLM 與 COMET 不同時載入（LLM 翻完先卸載再評分，並以 `ollama ps` 確認）；madlad 與 asr2 模型同樣在評分或下一個模型前釋放；madlad 轉檔需高 RAM 執行階段（可用 >= 14 GB）。
- 翻譯 COMET 使用 `Unbabel/wmt22-comet-da`；模型只用 `livesub.models` 的 REGISTRY／BENCH_CANDIDATES 與 Ollama 允許清單。

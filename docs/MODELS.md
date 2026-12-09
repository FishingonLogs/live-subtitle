# 模型來源審查紀錄

**規則**：不使用中國政府或中國資本來源的模型。

**判準**：以下任一方的公司或組織若是中國政府機構、國有企業，或中國資本控股的企業，該模型一律不採用：

- 原始權重的開發者
- 基底模型的開發者
- 轉檔或上傳者

證據不完整的模型也不採用。

`src/livesub/models.py` 的 `REGISTRY` 是唯一的允許清單（allowlist）。每個模型都固定在 40 碼的 commit hash，並列出必要檔案；下載後會逐一驗證。`FORBIDDEN_SOURCES` 名單只是第二道防線，由測試 `tests/test_models_policy.py` 強制檢查。

最後審查日期：2026-12-09。

## 允許清單

| key | Hugging Face repo（revision） | 原始開發者 | 基底模型 | 轉檔／上傳者 | 授權 |
|---|---|---|---|---|---|
| whisper-tiny / base / small | `Systran/faster-whisper-*` | OpenAI（美國） | openai/whisper-* | SYSTRAN（法國） | MIT |
| whisper-large-v3-turbo | `dropbox-dash/faster-whisper-large-v3-turbo`（原 `mobiuslabsgmbh/…`，`0a363e9`） | OpenAI | openai/whisper-large-v3-turbo | Mobius Labs（德國，現屬 Dropbox） | MIT |
| breeze-asr-25 | `phate334/Breeze-ASR-25-ct2`（`ac4ec98`） | MediaTek Research（台灣） | openai/whisper-large-v2 | phate334（GitHub 標示台灣） | Apache-2.0 |
| ov-whisper-base | `OpenVINO/whisper-base-int8-ov`（`0606293`） | OpenAI | openai/whisper-base | Intel OpenVINO（美國） | Apache-2.0 |
| ov-whisper-small | `OpenVINO/whisper-small-int8-ov`（`5b83171`） | OpenAI | openai/whisper-small | Intel OpenVINO（美國） | Apache-2.0 |
| ov-whisper-large-v3-turbo | `OpenVINO/whisper-large-v3-turbo-int8-ov`（`b568445`） | OpenAI | openai/whisper-large-v3-turbo | Intel OpenVINO（美國） | Apache-2.0 |
| mt-zh-en / mt-en-zh | `quickmt/quickmt-zh-en`（`c27cc80`）、`quickmt/quickmt-en-zh`（`f48b69e`） | quickmt（Mark Franey，加拿大） | 自行訓練 | quickmt | CC-BY-4.0 |
| VAD | faster-whisper 套件內附 `silero_vad_v6.onnx` | Silero | — | — | MIT |

### 備註

- **Breeze-ASR-25 的 CT2 轉檔**：上傳者是個人帳號。若要完全不依賴第三方轉檔，可以從 MediaTek 官方 repo 自行轉換：
  ```
  ct2-transformers-converter --model MediaTek-Research/Breeze-ASR-25 --output_dir breeze25-ct2 \
      --copy_files tokenizer.json preprocessor_config.json --quantization float16
  ```
  轉換需要 torch 與 transformers。
- **quickmt 的 CC-BY-4.0** 要求標示出處，已列在 [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)。

## 選用：Ollama LLM 翻譯

Ollama 的模型名稱可以在本機被 `ollama cp` 任意改掉，所以程式不信任名稱，而是驗證**權重本身**。允許的模型都釘選了權重層（GGUF）的 sha256，見 `models.OLLAMA_WEIGHT_DIGESTS`，數值取自 registry.ollama.ai manifest 中的 `application/vnd.ollama.image.model` 層，2026-10-30 抓取。

啟動時，程式讀取 `/api/show` 回傳的 modelfile（`FROM …/blobs/sha256-<digest>`），digest 不在清單內就拒用，改回 quickmt。另外，Ollama 只允許連到本機（localhost、127.0.0.1、::1），不經系統代理，也不跟隨轉址。

| 允許的模型 | 開發者 |
|---|---|
| gemma3:1b / 4b / 12b、gemma3n:e2b / e4b | Google |
| phi4-mini | Microsoft |
| llama3.2:3b、llama3.1:8b | Meta |
| ycchen/breeze-7b-instruct-v1_0 | MediaTek Breeze-7B，基於 Mistral-7B |

## 第二輪測試候選（2026-12-09 使用者核准）

列在 `models.BENCH_CANDIDATES`，同樣固定 revision、由 `check_policy()` 檢查；只給 `bench/` 用，App 不載入。測試合格後才另行決定是否進 `REGISTRY`。來源調查見 bench 分支的 `bench-out-r2/models-survey.md`。

| key | Hugging Face repo（revision） | 原始開發者 | 基底模型 | 授權 | 備註 |
|---|---|---|---|---|---|
| cohere-transcribe | `CohereLabs/cohere-transcribe-03-2026`（`938b61f`） | Cohere（加拿大；投資人 Nvidia、Oracle、Salesforce、Cisco、AMD 等，未見中國資本） | 自行訓練 | Apache-2.0 | HF 需登入同意條款；自帶標點 |
| voxtral-realtime | `mistralai/Voxtral-Mini-4B-Realtime-2602`（`2769294`） | Mistral AI（法國） | 自行訓練 | Apache-2.0 | 原生串流；需 16 GB 以上 GPU |
| nemotron-asr-stream | `nvidia/nemotron-3.5-asr-streaming-0.6b`（`ea30d66`） | NVIDIA（美國） | 自行訓練 | OpenMDW-1.1 | 可商用、無使用領域限制；散布時附授權全文與版權聲明；對使用者提起專利／著作權訴訟者授權終止 |
| punct-xlmr | `1-800-BAD-CODE/xlm-roberta_punctuation_fullstop_truecase`（`d1769a5`） | 1-800-BAD-CODE（個人） | xlm-roberta（Meta） | Apache-2.0 | 標點還原，ONNX |
| madlad400-3b-mt | `google/madlad400-3b-mt`（`fa184c6`） | Google（美國） | T5 | Apache-2.0 | 自行以 ct2-transformers-converter 轉 int8，不用第三方轉檔 |

Ollama 新增（權重層 sha256 已加入 `OLLAMA_WEIGHT_DIGESTS`，2026-12-09 抓取）：`translategemma:4b`（Google，Gemma 授權，與 gemma3 相同）、`gemma4:e2b`、`gemma4:e4b`（Google，Apache-2.0）。

**本輪調查後排除**：k2-fsa／sherpa-onnx／icefall 預訓練模型（主要開發者任職小米、部分貢獻者由小米資助，且內建 Paraformer、SenseVoice 等）；LFM（Liquid AI，營收門檻終止商用權）；Moonshine 非英文舊版（非商用授權）；Vosk（開發者與中文模型來源未查到）。

## 已評估並排除

| 模型 | 排除原因 |
|---|---|
| Qwen 系列、Qwen3-ASR、TEA-ASR（Qwen 衍生） | Alibaba |
| FunASR、SenseVoice、Paraformer | Alibaba DAMO / FunAudioLLM |
| DeepSeek、GLM / ChatGLM、Yi、InternLM / InternVL、Baichuan、MiniCPM | 中國資本或中國政府相關機構 |
| Llama-Breeze2 | 使用 InternVL 架構與模板（上海人工智慧實驗室），有疑慮所以不採用 |
| Moonshine 中文串流模型 | 不是來源問題（Moonshine AI，美國，MIT）：實測在一般筆電 CPU 上跟不上即時，同音錯字多 |
| Voxtral Realtime 4B | 不是來源問題（Mistral，法國，Apache-2.0）：需要 16 GB 以上的 NVIDIA 顯示卡，留待日後評估 |
| Confucius4-R2T2 | 網易有道（中國） |
| NLLB-200 | 不是來源問題：授權為 CC-BY-NC（非商用），所以不採用 |
| OPUS-MT zh↔en | 不是來源問題：實測品質與速度都不如 quickmt，所以不採用 |

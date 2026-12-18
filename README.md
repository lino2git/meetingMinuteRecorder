# 會議小幫手 meeting.py

實體會議用的錄音 → 逐字稿 → AI 摘要 → 會議記錄工具。語音辨識用本機的 faster-whisper（免費、不上傳），摘要可選本機 Ollama、Claude 或 GPT。

> 錄音前請先取得與會者同意。使用 Claude / GPT 時，逐字稿會送到雲端；機密會議請用 Ollama 或 `--backend none`。

---

## 1. 安裝（Windows）

```powershell
# 1) 建立並啟用虛擬環境（建議）
python -m venv .venv
.venv\Scripts\activate

# 2) 安裝套件
pip install -r requirements.txt

# 3) 確認 GPU 可用（印出 1 以上代表 OK）
python -c "import ctranslate2; print(ctranslate2.get_cuda_device_count())"
```

**如果用本機分析（免費）**：到 https://ollama.com 安裝 Ollama，然後：

```powershell
ollama pull qwen2.5:3b
```

**如果用 Claude 或 GPT 分析**：設定 API key（擇一）

```powershell
# 只在目前視窗有效
$env:ANTHROPIC_API_KEY = "你的key"
$env:OPENAI_API_KEY    = "你的key"

# 永久設定（設定後要重開終端機）
setx ANTHROPIC_API_KEY "你的key"
setx OPENAI_API_KEY "你的key"
```

---

## 2. 快速開始

.venv\Scripts\python.exe meeting.py batch --mic 1 --llm-model qwen2.5:7b
.venv\Scripts\python.exe meeting.py live --asr-model phate334/Breeze-ASR-26-int8-CT2 --no-repeat-ngram-size 8

```powershell
python meeting.py devices                 # 先找出麥克風編號
python meeting.py record --mic 1          # 只錄音
python meeting.py batch --mic 1           # 錄完後一次轉文字+會議記錄（建議先試這個）
python meeting.py live --mic 1            # 邊錄邊轉文字+分析
python meeting.py process --audio 會議.m4a   # 處理現成錄音檔
```

錄音中按 **Ctrl+C** 結束。第一次執行會自動下載 Whisper 模型（large-v3 約 3GB），需要一點時間。

只想先測試轉文字品質，不做 AI 分析：

```powershell
python meeting.py process --audio 短錄音.m4a --backend none
```

---

## 3. 模式（第一個參數）

| 模式 | 作用 | 適合 |
|---|---|---|
| `devices` | 列出所有音訊裝置與編號 | 找外接麥克風 |
| `record` | 只錄音，存成 `audio.wav`，不轉文字也不分析 | 先錄，之後再處理 |
| `batch` | 錄音期間不處理；Ctrl+C 後一次轉文字、階段摘要、產生會議記錄 | 追求品質、避免風扇聲被收音 |
| `live` | 每 `--chunk-min` 分鐘轉一次文字，可即時分析；結束後產生會議記錄 | 想邊開會邊看結果 |
| `process` | 對 `--audio` 指定的現成錄音檔做轉文字、摘要、會議記錄 | 事後處理、重跑 |

---

## 4. 參數說明

### 通用

| 參數 | 預設 | 作用 |
|---|---|---|
| `--config 檔案` | 無 | 讀取 JSON 設定檔，命令列參數優先於設定檔 |
| `--audio 檔案` | 無 | `process` 模式必填：要處理的錄音檔（wav/mp3/m4a 等） |
| `--title 文字` | `會議` | PDF 的標題 |
| `--outdir 資料夾` | `meetings` | 輸出位置，每次執行會建立 `日期_時間` 子資料夾 |
| `--mic 編號或名稱` | 系統預設麥克風 | 指定麥克風，編號見 `devices` |

### 語音辨識（Whisper）

| 參數 | 預設 | 作用 |
|---|---|---|
| `--language` | `zh` | `zh`：中文／台語／英文夾雜；`en`：純英文；`ja` 等其他語言代碼；`auto`：自動偵測（只會判定成單一語言，夾雜會議不建議） |
| `--whisper-model` | GPU：`large-v3`；CPU：`small` | 模型大小：`tiny` / `base` / `small` / `medium` / `large-v3`。越大越準、越慢、越吃記憶體 |
| `--device` | `auto` | `auto` 自動偵測；`cuda` 強制用 NVIDIA 顯卡；`cpu` 強制用 CPU |
| `--compute-type` | GPU：`float16`；CPU：`int8` | 運算精度。顯示卡記憶體不足可改 `int8_float16` |
| `--beam-size` | `5` | 搜尋寬度，越大越準但越慢，一般不用改 |
| `--no-repeat-ngram-size` | `0`（關閉） | 防止同一句話重複出現；台語模型建議設 `8` |
| `--repetition-penalty` | `1.0`（關閉） | 重複懲罰，仍有重複句時可試 `1.1` |
| `--condition-on-previous-text` / `--no-condition-on-previous-text` | 開啟 | 是否參考前文；重複句嚴重時可關閉 |
| `--multilingual` | 關閉 | 實驗性：每個片段各自偵測語言，會忽略 `--language`。適合整段英文、整段中文交替的會議；不適合同一句夾雜多種語言或台語 |
| `--vocab "詞1, 詞2"` | 空 | 專有名詞／人名／產品名提示，能減少誤辨 |
| `--whisper-prompt 文字` | 依語言內建 | 自訂 Whisper 提示詞，會取代內建提示 |

### 處理節奏

| 參數 | 預設 | 作用 |
|---|---|---|
| `--chunk-min 分鐘` | `1` | 僅 `live` 有效：每幾分鐘轉一次文字（可用 1、5、10 或 0.5）。越長越準，但結果越晚出現 |
| `--stage-minutes 分鐘` | `10` | 每幾分鐘做一次階段性總結（`live`、`batch`、`process` 都有效） |
| `--chunk-notes` / `--no-chunk-notes` | 開啟 | 僅 `live` 有效：每段轉完是否立刻產生 2～3 行重點。關閉可省 LLM 用量，只保留階段總結 |

### 分析（LLM）

| 參數 | 預設 | 作用 |
|---|---|---|
| `--backend` | `ollama` | `ollama`：本機免費；`claude`：Claude API；`openai`：GPT API 或 OpenAI 相容服務；`none`：不分析，只產生逐字稿 |
| `--llm-model` | ollama：`qwen2.5:3b`；claude：`claude-sonnet-5-5`；openai：`gpt-4o-mini` | 模型名稱。openai 預設值請改成你帳號可用的模型 |
| `--base-url 網址` | ollama：`http://localhost:11434` | ollama 位址，或 openai 相容服務（LM Studio、vLLM 等）的位址 |
| `--api-key-env 變數名` | 各家官方變數名 | 指定存放 API key 的環境變數 |
| `--num-ctx 數字` | `8192` | 僅 ollama：上下文長度。調大可處理更長逐字稿，但更吃顯示卡記憶體 |
| `--minutes-backend` | 同 `--backend` | 最終會議記錄改用另一個 backend（`ollama` / `claude` / `openai`），例如平常用本機免費模型，最後一次用 Claude |
| `--minutes-model 名稱` | 該 backend 的預設模型 | 搭配 `--minutes-backend` 指定最終會議記錄用的模型 |
| `--output-lang` | `auto` | 摘要與會議記錄語言：`zh` 繁體中文、`en` 英文；`auto` 時 `--language en` 用英文，其餘用繁體中文 |

---

## 5. 常用組合

```powershell
# 中英台夾雜會議，錄完再處理，用 Claude 做會議記錄
python meeting.py batch --language zh --backend claude

# 純英文會議，每 5 分鐘轉一次，本機 7B 模型
python meeting.py live --language en --chunk-min 5 --backend ollama --llm-model qwen2.5:7b

# 每 10 分鐘轉一次，不做每段重點，只在階段結束時總結
python meeting.py live --chunk-min 10 --no-chunk-notes

# 提供專有名詞，提高辨識率
python meeting.py batch --vocab "Kubernetes, 台積電, OKR"

# 沒有 NVIDIA 顯卡，用 CPU
python meeting.py batch --device cpu --whisper-model small

# 用 LM Studio 的本機服務（OpenAI 相容）
python meeting.py process --audio 會議.m4a --backend openai --base-url http://localhost:1234/v1 --llm-model 模型名稱 --api-key-env LMSTUDIO_KEY
```

### 設定檔

把常用設定存成 JSON（可參考 `meeting_config.example.json`），欄位名稱就是參數名稱，連字號改底線：

```json
{
  "language": "zh",
  "chunk_min": 5,
  "stage_minutes": 10,
  "backend": "ollama",
  "llm_model": "qwen2.5:3b"
}
```

```powershell
python meeting.py live --config meeting_config.json
python meeting.py live --config meeting_config.json --chunk-min 1   # 命令列優先
```

---

## 6. 輸出檔案

每次執行會產生 `meetings/日期_時間/`：

| 檔案 | 說明 | 產生條件 |
|---|---|---|
| `audio.wav`（或原副檔名） | 完整錄音 | 所有模式 |
| `transcript.txt` / `transcript.pdf` | 逐字稿（含時間戳記） | `batch`、`live`、`process` |
| `live_notes.md` | 每段重點與階段性總結，邊跑邊寫入，中途當機也保留 | 有啟用分析時 |
| `minutes.md` / `minutes.pdf` | 階段性摘要 + 正式會議記錄 | 有啟用分析時 |

---

## 7. 常見問題

**找不到 `cublas64_12.dll` / `cudnn` 相關錯誤**
確認已安裝 `nvidia-cublas-cu12`、`nvidia-cudnn-cu12`（`pip install -r requirements.txt` 會裝）。程式會自動載入這些 DLL；若仍失敗，可先用 `--device cpu` 確認其他部分正常。

**RTX 50 系列（如 5060）執行 GPU 出錯**
較新的顯卡可能需要較新版本的套件，先試 `pip install -U faster-whisper ctranslate2`；仍有問題就改用 RTX 40 系列的筆電，或暫時用 `--device cpu`。

**顯示卡記憶體不足（CUDA out of memory）**
改用 `--compute-type int8_float16`、`--whisper-model medium`，或把 Ollama 換成較小的模型（如 `qwen2.5:3b`），或改用 `--backend claude`。

**逐字稿一堆錯字、台語段落不通順**
Whisper 對台語支援很弱，這是模型限制。可以：用外接會議麥克風改善收音、加上 `--vocab`、重要會議保留錄音檔人工校對。

**分析顯示「分析失敗」**
Ollama 需先啟動並已 `ollama pull` 該模型；Claude/GPT 請確認 API key 環境變數已設定（設定後要重開終端機）。分析失敗不會中斷錄音與逐字稿。

**錄不到聲音或選錯麥克風**
先執行 `python meeting.py devices`，找出輸入裝置的編號，再用 `--mic 編號`。Windows 的「隱私權設定 → 麥克風」也要允許桌面應用程式存取。

**PDF 中文顯示異常**
PDF 使用 reportlab 內建的繁體中文字型，大多數閱讀器可正常顯示；若有問題，可改看 `.txt` / `.md` 檔，或回報讓程式改成嵌入字型檔。

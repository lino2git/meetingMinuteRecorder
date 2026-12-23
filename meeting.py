#!/usr/bin/env python3
"""
可設定的會議小幫手（主程式）。需與同一資料夾的這些檔案放在一起：
    asr.py       語音辨識引擎（Whisper 或其他模型，可抽換）
    audio_recording.py 麥克風選擇、錄音與音檔檢查
    ui.py       主控台輸出、狀態列與視窗標題
    thread_utils.py Windows 工作執行緒優先權
    json_proc.py JSONC 設定檔讀取
    live_pipeline.py live 模式背景區段處理
    analysis.py 區段重點與階段摘要
    transcription.py 整場錄音轉錄流程
    pdf_output.py PDF 排版輸出
    prompts.py   所有給 AI 的提示詞（可抽換、可用 JSON 覆蓋）
    llm.py       LLM 呼叫（ollama / claude / openai）
    chunks.py    錄音區段的狀態紀錄（chunks.json）與重疊去重
    minutes.py   會議記錄產生（逐字稿版 + 議題回查版）
    common.py    共用小工具

live 模式的流程：
    1 選擇麥克風
    2 開始錄音（畫面底部持續顯示錄音時間與處理進度）
    3 每 N 分鐘切一段（前後各保留 --overlap-sec 秒重疊）→ 轉文字 → AI 重點摘要
      （都在背景執行緒，錄音不會中斷；每段的狀態寫在 chunks.json）
    4 停止錄音（Ctrl+C）
    5 儲存原始音檔（audio.wav，錄音時就持續寫入）
    6 把整場錄音重新轉成文字稿
    7 產生兩份會議記錄：逐字稿版、議題回查版

模式（第一個參數）：
    devices   列出麥克風
    record    只錄音（不轉文字、不分析）
    live      上面 1~7 步完整流程
    batch     錄音中完全不處理，停止後才做 6、7（電腦比較弱時用）
    process   對現成錄音檔（--audio）做 6、7
    retry     補跑失敗的步驟（--session 指定某場會議的資料夾）：
              只重跑失敗的 AI 摘要；從沒成功轉出文字的區段才會重跑 Whisper；
              加 --retry-minutes 可只重新產生會議記錄（不重跑 Whisper）

範例：
    python meeting.py devices
    python meeting.py live --config meeting_config.jsonc
    python meeting.py live --chunk-min 5 --overlap-sec 2 --backend ollama --llm-model qwen2.5:7b
    python meeting.py live --asr-model small --final-asr-model large-v3
    python meeting.py live --no-final-pass          # 不重轉整場，直接用錄音中轉出的文字
    python meeting.py live --minutes-versions topics
    python meeting.py process --audio 會議.m4a --backend claude
    python meeting.py retry --session meetings/20261218_1530
    python meeting.py retry --session meetings/20261218_1530 --retry-minutes
    # 命令列參數會覆蓋設定檔

輸出（每場會議一個資料夾）：
    最外層  audio.wav  transcript.pdf  minutes_transcript.pdf  minutes_topics.pdf
    detail/ 其他中間檔（逐字稿 txt/json、會議記錄 md、階段摘要、topics.md、chunks 等）

安裝：
    pip install faster-whisper sounddevice soundfile reportlab requests numpy
    pip install anthropic     # 若用 --backend claude
    pip install openai        # 若用 --backend openai（也可連 LM Studio 等相容服務）
    # Windows GPU 若找不到 cublas/cudnn：pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
需要 Python 3.9+。

主要功能與概念：
  - 本檔只負責解析參數、載入外掛、建立輸出資料夾並分派模式
  - 實際流程在 workflows.py，各功能分在獨立模組，方便維護與替換
  - 參數集中在 build_parser()，設定檔欄位與命令列參數同名
"""
import argparse
import datetime
from pathlib import Path

import asr  # 語音辨識（import 時會處理 Windows 的 CUDA DLL 路徑）
import llm

from ui import print
from thread_utils import configure_thread_priorities
from config import apply_config_defaults
from json_proc import json_object
from workflows import mode_record, mode_session, mode_process, mode_retry

llm.log = print  # LLM progress messages share the UI's status-line-safe output.


# 沒給 --config 時自動讀取的設定檔（和 meeting.py 同資料夾）
DEFAULT_CONFIG = Path(__file__).resolve().with_name("meeting_config.jsonc")


# Priority values are configured once here and applied inside each worker thread.
THREAD_PRIORITIES = {"recording": 1, "background": -1}


# 套用錄音與背景執行緒的優先權
def apply_thread_priorities(args) -> None:
    """Set the centralized priority policy for recording and background workers."""
    THREAD_PRIORITIES["recording"] = args.recording_thread_priority
    THREAD_PRIORITIES["background"] = args.background_thread_priority
    configure_thread_priorities(**THREAD_PRIORITIES)




# ======================= 參數 =======================
# 定義所有執行模式、參數與預設值
def build_parser():
    """Define the CLI modes, options, and defaults used by the meeting workflow."""
    p = argparse.ArgumentParser(description="可設定的會議錄音/轉文字/摘要工具",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("mode", choices=["devices", "record", "live", "batch", "process", "retry"])
    p.add_argument("--config", help="JSON 設定檔（可含註解；命令列參數優先）。不指定時讀取同資料夾的 meeting_config.jsonc")
    p.add_argument("--audio", help="process 模式使用的錄音檔")
    p.add_argument("--session", help="retry 模式：某場會議的輸出資料夾")
    p.add_argument("--retry-minutes", action="store_true", help="retry 模式：也重新產生會議記錄（不重跑 Whisper）")
    p.add_argument("--title", default="會議", help="PDF 標題")
    p.add_argument("--outdir", default="meetings")
    p.add_argument("--mic", default=None, help="麥克風編號或名稱（見 devices）；不指定會在開始前讓你選")
    p.add_argument("--non-interactive", action="store_true", help="不詢問麥克風、不等 Enter（用系統預設麥克風，立刻開始）")
    p.add_argument("--recording-thread-priority", type=int, default=1, help="Windows 錄音執行緒優先權（預設高於一般）")
    p.add_argument("--background-thread-priority", type=int, default=-1, help="Windows ASR/LLM 背景執行緒優先權（預設低於一般）")
    p.add_argument("--prompts", default="default", help="提示詞組名稱，或 JSON 檔路徑（見 prompts.py）")

    g = p.add_argument_group("語音辨識（見 asr.py）")
    g.add_argument("--asr", default="faster-whisper", help="辨識引擎：faster-whisper / hf-whisper / 外掛註冊的名稱")
    g.add_argument("--asr-options", type=json_object, default=None, help="傳給辨識引擎的額外參數（JSON 物件）")
    g.add_argument("--final-asr-options", type=json_object, default=None,
                   help="整場轉文字引擎的額外參數；不指定時，同引擎沿用 --asr-options")
    g.add_argument("--asr-plugin", default=None, help="自己寫的引擎 .py 檔（裡面用 @register_asr 註冊）")
    g.add_argument("--asr-model", "--whisper-model", dest="asr_model", default=None,
                   help="模型名稱或路徑。faster-whisper 預設：GPU large-v3、CPU small")
    g.add_argument("--final-asr", default=None, help="整場轉文字改用另一個引擎（預設同錄音中）")
    g.add_argument("--final-asr-model", default=None, help="整場轉文字改用另一個模型（預設同錄音中）")
    g.add_argument("--final-pass", action=argparse.BooleanOptionalAction, default=True,
                   help="停止錄音後是否把整場錄音重新轉一次文字（--no-final-pass：直接用錄音中轉的）")
    g.add_argument("--batch-size", type=int, default=8,
                   help="整場轉文字的批次大小（faster-whisper 批次推論，比較快；0=關閉；顯示卡記憶體不足請調小）")
    g.add_argument("--language", default="zh",
                   help="zh=中英台夾雜 / en=純英文 / ja ... / auto=自動偵測（只偵測單一語言，不適合夾雜）")
    g.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    g.add_argument("--compute-type", default=None, help="預設：GPU float16、CPU int8；VRAM 吃緊可用 int8_float16")
    g.add_argument("--beam-size", type=int, default=5)
    g.add_argument("--no-repeat-ngram-size", type=int, default=0,
                   help="防止重複句，例如 8；0=關閉。台語模型建議設 8")
    g.add_argument("--repetition-penalty", type=float, default=1.0,
                   help="重複懲罰，1.0=關閉；出現重複句可試 1.1")
    g.add_argument("--condition-on-previous-text", action=argparse.BooleanOptionalAction, default=True,
                   help="是否參考前文；重複句嚴重時可用 --no-condition-on-previous-text")
    g.add_argument("--multilingual", action="store_true",
                   help="實驗性：每個片段各自偵測語言（會忽略 --language），適合整段英文和整段中文交替的會議")
    g.add_argument("--vocab", default="", help="專有名詞提示，如 \"Kubernetes, 台積電, OKR\"，可提升辨識")
    g.add_argument("--asr-prompt", "--whisper-prompt", dest="asr_prompt", default=None,
                   help="自訂辨識引導文字（覆蓋提示詞檔裡的 asr_hint）")

    g = p.add_argument_group("處理節奏")
    g.add_argument("--chunk-min", type=float, default=5.0, help="live 模式：錄音中每幾分鐘切一段、轉一次文字（1/5/10...）")
    g.add_argument("--overlap-sec", type=float, default=2.0,
                   help="相鄰區段重疊的秒數（避免剛好在切點說話被截斷；整合時會去重）；0=不重疊")
    g.add_argument("--save-chunk-audio", action=argparse.BooleanOptionalAction, default=True,
                   help="是否另外存每段的音檔（chunks/ 資料夾，方便只補跑某一段）")
    g.add_argument("--stage-minutes", type=int, default=10, help="整場轉完後，每幾分鐘做一次階段性總結")
    g.add_argument("--chunk-notes", action=argparse.BooleanOptionalAction, default=True,
                   help="live 模式：錄音中每段轉完是否立刻做重點摘要（--no-chunk-notes 可關閉）")

    g = p.add_argument_group("分析（LLM）")
    g.add_argument("--backend", default="ollama",
                   help="ollama / claude / openai / 外掛註冊的名稱；none=只轉文字不分析")
    g.add_argument("--llm-options", type=json_object, default=None, help="傳給 LLM 後端的額外參數（JSON 物件）")
    g.add_argument("--minutes-llm-options", type=json_object, default=None,
                   help="最終會議記錄的 LLM 額外參數；不指定時，同後端沿用 --llm-options")
    g.add_argument("--llm-plugin", default=None, help="自己寫的 LLM 後端 .py 檔（裡面用 @register_llm 註冊）")
    g.add_argument("--llm-model", default=None, help="模型名稱，例如 qwen2.5:7b / claude-sonnet-5-5 / gpt-4o-mini")
    g.add_argument("--base-url", default=None,
                   help="ollama 位址，或 openai 相容服務位址（LM Studio、vLLM 等）")
    g.add_argument("--api-key-env", default=None, help="存放 API key 的環境變數名稱（預設用各家官方名稱）")
    g.add_argument("--num-ctx", type=int, default=8192, help="ollama 上下文長度")
    g.add_argument("--llm-timeout", type=float, default=180,
                   help="AI 連續幾秒完全沒有回應就放棄這次請求（預設 180）。只要 AI 還在持續輸出就不會逾時；錄音不受影響")
    g.add_argument("--llm-progress-sec", type=float, default=10,
                   help="Ollama 處理中每幾秒顯示一次進度（預設 10；0=不顯示）")
    g.add_argument("--llm-context", type=int, default=None,
                   help="告訴程式模型的上下文長度（token），用來決定逐字稿能不能一次放入；預設：ollama 取 num-ctx，雲端 100000")
    g.add_argument("--minutes-backend", default=None,
                   help="最終會議記錄改用另一個 backend（例如平常用本機，最後一次用 claude）")
    g.add_argument("--minutes-model", default=None, help="最終會議記錄使用的模型（搭配 --minutes-backend）")
    g.add_argument("--minutes-base-url", default=None, help="最終會議記錄使用的服務位址")
    g.add_argument("--minutes-api-key-env", default=None, help="最終會議記錄使用的 API key 環境變數名稱")
    g.add_argument("--minutes-versions", default="both", choices=["both", "full", "topics"],
                   help="會議記錄版本：full=逐字稿版、topics=議題回查版、both=兩份都產生")
    g.add_argument("--max-topics", type=int, default=8, help="議題回查版最多整理幾個議題")
    g.add_argument("--output-lang", default="auto", choices=["auto", "zh", "en"],
                   help="摘要與會議記錄的語言；auto：--language en 用英文，其餘用繁中")
    return p


# 先套用設定檔，再解析命令列參數
def parse():
    """Load JSONC settings, merge optional ASR/LLM files, then parse CLI overrides."""
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args()
    p = build_parser()
    config = known.config or (DEFAULT_CONFIG if DEFAULT_CONFIG.is_file() else None)
    if config:
        print(f"⚙️ 使用設定檔：{config}")
        apply_config_defaults(p, config, log=print)
    return p.parse_args()


# 程式進入點：依模式呼叫對應流程
def main():
    """Dispatch the selected command and coordinate its high-level workflow."""
    args = parse()
    apply_thread_priorities(args)

    if args.mode == "devices":
        import sounddevice as sd
        print(sd.query_devices())
        return

    if args.asr_plugin:
        asr.load_plugin(args.asr_plugin)
    if args.llm_plugin:
        llm.load_plugin(args.llm_plugin)
    llm.validate_backends(args)

    if args.mode == "retry":
        mode_retry(args)
        return

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)
    print(f"📁 輸出資料夾：{out.resolve()}")

    if args.mode == "record":
        mode_record(args, out)
    elif args.mode in ("live", "batch"):
        mode_session(args, out, live=args.mode == "live")
    elif args.mode == "process":
        if not args.audio:
            raise SystemExit("process 模式需要 --audio 錄音檔")
        mode_process(args, out, Path(args.audio))


if __name__ == "__main__":
    main()

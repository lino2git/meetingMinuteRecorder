#!/usr/bin/env python3
"""
可設定的會議小幫手（單一檔案，不需要其他 .py）

模式（第一個參數）：
    devices   列出麥克風
    record    只錄音（不轉文字、不分析）
    batch     錄音 -> 結束後一次轉文字 + 階段摘要 + 會議記錄（錄音中不處理）
    live      邊錄邊處理：每 --chunk-min 分鐘轉文字（可順便分析），結束後產生會議記錄
    process   對現成錄音檔（--audio）做轉文字 + 摘要 + 會議記錄

範例：
    python meeting.py devices
    python meeting.py record
    python meeting.py batch --language zh --backend claude
    python meeting.py live --language en --chunk-min 5 --backend ollama --llm-model qwen2.5:7b
    python meeting.py live --chunk-min 10 --no-chunk-notes     # 每 10 分鐘轉一次，只在階段結束時摘要
    python meeting.py process --audio 會議.m4a --backend openai --llm-model gpt-4o-mini
    python meeting.py live --config meeting_config.json --chunk-min 1   # 命令列參數會覆蓋設定檔

安裝：
    pip install faster-whisper sounddevice soundfile reportlab requests numpy
    pip install anthropic     # 若用 --backend claude
    pip install openai        # 若用 --backend openai（也可連 LM Studio 等相容服務）
    # Windows GPU 若找不到 cublas/cudnn：pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
需要 Python 3.9+。
"""
import argparse
import datetime
import json
import os
import queue
import shutil
import threading
import time
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

SR = 16000


def _add_nvidia_dll_dirs():
    """Windows：讓 pip 安裝的 nvidia-cublas-cu12 / nvidia-cudnn-cu12 的 DLL 能被找到。"""
    if os.name != "nt":
        return
    import site
    bases = list(site.getsitepackages()) + [site.getusersitepackages()]
    for base in bases:
        for pkg in ("cublas", "cudnn"):
            d = Path(base) / "nvidia" / pkg / "bin"
            if d.is_dir():
                try:
                    os.add_dll_directory(str(d))
                except (OSError, AttributeError):
                    pass
                os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


_add_nvidia_dll_dirs()

DEFAULT_MODELS = {
    "ollama": "qwen2.5:3b",
    "claude": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",  # 請改成你帳號可用的模型
}

# ======================= 提示詞（依輸出語言） =======================
PROMPTS = {
    "zh": {
        "whisper": "以下是繁體中文的會議記錄，內容夾雜台語與 English 專有名詞。",
        "note": """你是會議記錄員。以下是會議剛結束的一段逐字稿（語音辨識產生，可能有錯字，
台語部分常誤轉，不確定處標註「(待確認)」）。請用繁體中文（不得使用簡體字），不超過 3 行：
- 這段在討論什麼
- 決議、待辦或問題：逐字稿沒有明確提到的，一律寫「無」，不要推測或編造

前一段的重點（供接續上下文）：{prev}

本段逐字稿：
{text}
""",
        "stage": """你是專業的會議記錄員。以下是會議其中一個時段的逐字稿
（語音辨識產生，可能有錯字，台語部分常被誤轉，請依上下文合理推測，不確定處標註「(待確認)」）。
請用繁體中文整理：
1. 本時段討論的主題
2. 重點內容（條列）
3. 已達成的共識或決議
4. 尚未解決的問題

規則：
- 必須使用繁體中文，不得使用簡體字。
- 逐字稿沒有明確提到的決議與待辦，一律寫「無」，不要推測或編造。

逐字稿：
{text}
""",
        "minutes": """你是專業的會議記錄員。以下是一場會議各階段的摘要，請整合成正式會議記錄（繁體中文），格式：
# 會議記錄
## 會議概述
## 討論事項（依主題整理）
## 決議事項
## 待辦事項（負責人 / 期限；逐字稿未提及則寫「未指定」）
## 待釐清事項

規則：
- 必須使用繁體中文，不得使用簡體字。
- 不要編造逐字稿沒有的內容；「決議事項」與「待辦事項」只寫摘要中明確提到的，沒有就寫「無」。

各階段摘要：
{text}
""",
    },
    "en": {
        "whisper": "The following is a transcript of a business meeting in English.",
        "note": """You are a meeting note-taker. Below is the latest transcript segment (from speech
recognition; it may contain errors, so mark uncertain parts with "(unverified)").
In English, at most 3 lines:
- What this segment discussed
- Any decisions, action items or open questions (omit if none)

Notes on the previous segment (for context): {prev}

Transcript:
{text}
""",
        "stage": """You are a professional meeting note-taker. Below is the transcript of one part of a meeting
(from speech recognition; it may contain errors, so infer from context and mark uncertain parts "(unverified)").
Write in English:
1. Topics discussed in this part
2. Key points (bullets)
3. Agreements or decisions reached
4. Unresolved questions

Transcript:
{text}
""",
        "minutes": """You are a professional meeting note-taker. Below are summaries of each stage of a meeting.
Combine them into formal meeting minutes in English, using this format:
# Meeting Minutes
## Overview
## Discussion (organized by topic)
## Decisions
## Action Items (owner / due date; write "unassigned" if not mentioned)
## Open Questions

Do not invent anything that is not in the material.

Stage summaries:
{text}
""",
    },
}


def output_lang(args) -> str:
    if args.output_lang != "auto":
        return args.output_lang
    return "en" if args.language == "en" else "zh"


def whisper_prompt(args, tail: str = "") -> str:
    base = args.whisper_prompt if args.whisper_prompt is not None \
        else PROMPTS.get(args.language, {}).get("whisper", "")
    if args.vocab:
        base = f"{base} 關鍵字/Terms: {args.vocab}。"
    return (base + " " + tail).strip()


# ======================= 小工具 =======================
def fmt_time(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def segments_to_text(segments) -> str:
    return "\n".join(f"[{fmt_time(s['start'])}] {s['text']}" for s in segments)


def chunk_by_time(segments, seconds: float):
    chunks, current = [], []
    start = segments[0]["start"] if segments else 0
    for s in segments:
        if s["start"] - start >= seconds and current:
            chunks.append(current)
            current, start = [], s["start"]
        current.append(s)
    if current:
        chunks.append(current)
    return chunks


# ======================= 錄音 =======================
def set_title(text: str) -> None:
    """Windows：把已錄音時間顯示在視窗標題列（不會干擾輸出的文字）。"""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW(text)
        except Exception:
            pass


def show_status(elapsed: int, live: bool) -> None:
    label = fmt_time(elapsed)
    set_title(f"錄音中 {label}")
    if not live:  # record / batch：同一行即時更新
        print(f"\r● 錄音中 {label}  (Ctrl+C 結束)", end="", flush=True)
    elif elapsed and elapsed % 60 == 0:  # live：輸出較多，每分鐘印一行就好
        print(f"● 已錄音 {label}")


def recorder(out_wav, chunk_q, stop, chunk_sec, mic):
    """持續錄音寫入完整 wav；若 chunk_q 不是 None，每 chunk_sec 秒送一段給轉錄執行緒。"""
    import sounddevice as sd
    import soundfile as sf

    audio_q: "queue.Queue" = queue.Queue()

    def cb(indata, frames, time_info, status):
        audio_q.put(indata.copy())

    buf, n, idx, target = [], 0, 0, SR * chunk_sec
    try:
        with sf.SoundFile(out_wav, "w", samplerate=SR, channels=1, subtype="PCM_16") as f, \
                sd.InputStream(samplerate=SR, channels=1, dtype="int16", device=mic, callback=cb):
            print("🎙️  錄音中... 按 Ctrl+C 結束")
            t0, last_tick = time.time(), -1
            while not stop.is_set() or not audio_q.empty():
                elapsed = int(time.time() - t0)
                if elapsed != last_tick and not stop.is_set():
                    last_tick = elapsed
                    show_status(elapsed, live=chunk_q is not None)
                try:
                    data = audio_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                f.write(data)
                if chunk_q is None:
                    continue
                buf.append(data)
                n += len(data)
                if n >= target:
                    chunk_q.put((idx, np.concatenate(buf)[:, 0]))
                    buf, n, idx = [], 0, idx + 1
            if chunk_q is not None and n > SR * 3:  # 尾段超過 3 秒才處理
                chunk_q.put((idx, np.concatenate(buf)[:, 0]))
    finally:
        if chunk_q is not None:
            chunk_q.put(None)  # 通知轉錄執行緒結束（即使錄音失敗也一樣）


def run_recorder(out_wav, args, chunk_q=None):
    mic = int(args.mic) if args.mic is not None and str(args.mic).isdigit() else args.mic
    chunk_sec = max(10, int(args.chunk_min * 60))
    stop = threading.Event()
    t = threading.Thread(target=recorder, args=(out_wav, chunk_q, stop, chunk_sec, mic))
    t.start()
    try:
        while t.is_alive():
            t.join(timeout=0.5)
    except KeyboardInterrupt:
        print("\n⏹️  結束錄音，處理剩餘資料...")
        stop.set()
    t.join()


# ======================= Whisper =======================
def load_whisper(args):
    from faster_whisper import WhisperModel

    device = args.device
    if device == "auto":
        try:
            import ctranslate2
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
    size = args.whisper_model or ("large-v3" if device == "cuda" else "small")
    ctype = args.compute_type or ("float16" if device == "cuda" else "int8")
    print(f"🧠 載入 Whisper：{size}（{device}, {ctype}），第一次會自動下載模型...")
    return WhisperModel(size, device=device, compute_type=ctype)


def transcribe(model, audio, args, offset: float = 0.0, tail: str = ""):
    lang = None if (args.language == "auto" or args.multilingual) else args.language
    extra = {"multilingual": True} if args.multilingual else {}  # 每個片段各自偵測語言
    segs, _ = model.transcribe(
        audio,
        language=lang,
        initial_prompt=whisper_prompt(args, tail) or None,
        vad_filter=True,
        beam_size=args.beam_size,
        no_repeat_ngram_size=args.no_repeat_ngram_size,
        repetition_penalty=args.repetition_penalty,
        condition_on_previous_text=args.condition_on_previous_text,
        **extra,
    )
    result = []
    for s in segs:
        text = s.text.strip()
        if text:
            item = {"start": offset + s.start, "end": offset + s.end, "text": text}
            print(f"[{fmt_time(item['start'])}] {text}")
            result.append(item)
    return result


# ======================= LLM =======================
def ask_llm(prompt: str, args) -> str:
    b = args.backend
    model = args.llm_model or DEFAULT_MODELS[b]
    key = os.environ.get(args.api_key_env) if args.api_key_env else None

    if b == "ollama":
        import requests
        base = (args.base_url or "http://localhost:11434").rstrip("/")
        r = requests.post(
            f"{base}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False,
                  "options": {"num_ctx": args.num_ctx}},
            timeout=1800,
        )
        if r.status_code != 200:
            raise RuntimeError(f"Ollama 回應 {r.status_code}：{r.text[:500]}")
        return r.json()["response"].strip()
    if b == "claude":
        import anthropic
        client = anthropic.Anthropic(api_key=key)  # key 為 None 時讀取 ANTHROPIC_API_KEY
        msg = client.messages.create(model=model, max_tokens=3000,
                                     messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text.strip()
    if b == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=key, base_url=args.base_url)  # None 時讀取 OPENAI_API_KEY
        r = client.chat.completions.create(model=model,
                                           messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content.strip()
    raise ValueError(f"未知的 backend：{b}")


class Analyzer:
    """負責每段重點、階段性總結、最終會議記錄。backend=none 時全部略過。"""

    def __init__(self, args, out: Path):
        self.args, self.out = args, out
        self.on = args.backend != "none"
        self.P = PROMPTS[output_lang(args)]
        self.stage_buf, self.stages, self.prev_note = [], [], "-"
        self.notes_path = out / "live_notes.md"

    def _append(self, text: str):
        with self.notes_path.open("a", encoding="utf-8") as f:
            f.write(text)

    def chunk_note(self, label: str, text: str):
        if not (self.on and self.args.chunk_notes):
            return
        try:
            note = ask_llm(self.P["note"].format(prev=self.prev_note, text=text), self.args)
        except Exception as e:  # 分析失敗不要中斷錄音
            note = f"(分析失敗：{e})"
        self.prev_note = note
        print(f"💡 {label} 重點：\n{note}\n")
        self._append(f"### {label}\n{note}\n\n")

    def flush_stage(self):
        buf, self.stage_buf = self.stage_buf, []
        if not buf or not self.on:
            return
        label = f"{fmt_time(buf[0]['start'])} - {fmt_time(buf[-1]['end'])}"
        try:
            body = ask_llm(self.P["stage"].format(text=segments_to_text(buf)), self.args)
        except Exception as e:
            body = f"(階段摘要失敗：{e})"
        self.stages.append((label, body))
        print(f"\n📌 階段性總結 {label}\n{body}\n")
        self._append(f"## 階段性總結 {label}\n{body}\n\n")

    def final_minutes(self):
        self.flush_stage()
        if not self.on or not self.stages:
            return None
        print("📋 產生最終會議記錄...")
        combined = "\n\n".join(f"### {l}\n{b}" for l, b in self.stages)
        margs = self.args
        if self.args.minutes_backend:  # 最終會議記錄改用另一個 backend / 模型
            margs = argparse.Namespace(**vars(self.args))
            margs.backend = self.args.minutes_backend
            margs.llm_model = self.args.minutes_model
            margs.base_url = None
        try:
            return ask_llm(self.P["minutes"].format(text=combined), margs)
        except Exception as e:
            print(f"⚠️ 會議記錄產生失敗：{e}")
            return None


# ======================= PDF =======================
def make_pdf(path: Path, title: str, sections) -> None:
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.styles import ParagraphStyle
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.cidfonts import UnicodeCIDFont
    from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer

    pdfmetrics.registerFont(UnicodeCIDFont("MSung-Light"))  # 內建繁中字型
    h1 = ParagraphStyle("h1", fontName="MSung-Light", fontSize=18, leading=26, spaceAfter=10)
    h2 = ParagraphStyle("h2", fontName="MSung-Light", fontSize=13, leading=20, spaceBefore=10, spaceAfter=4)
    body = ParagraphStyle("body", fontName="MSung-Light", fontSize=10.5, leading=17)

    story = [Paragraph(escape(title), h1)]
    for heading, text in sections:
        if heading:
            story.append(Paragraph(escape(heading), h2))
        for line in text.split("\n"):
            if line.lstrip().startswith("#"):
                story.append(Paragraph(escape(line.lstrip("# ").strip()) or "&nbsp;", h2))
            else:
                story.append(Paragraph(escape(line) or "&nbsp;", body))
        story.append(Spacer(1, 6))
    SimpleDocTemplate(str(path), pagesize=A4, title=title).build(story)
    print(f"📄 PDF：{path}")


# ======================= 各模式 =======================
def finish(args, out: Path, segments, an: Analyzer):
    """寫出逐字稿、PDF、會議記錄。"""
    transcript = segments_to_text(segments)
    (out / "transcript.txt").write_text(transcript, encoding="utf-8")
    make_pdf(out / "transcript.pdf", f"{args.title} - 逐字稿", [("", transcript)])
    minutes = an.final_minutes()
    if minutes:
        (out / "minutes.md").write_text(minutes, encoding="utf-8")
        sections = [("階段性摘要", "")] + an.stages + [("會議記錄", minutes)]
        make_pdf(out / "minutes.pdf", f"{args.title} - 會議記錄", sections)
    print(f"\n🎉 完成：{out.resolve()}")


def load_audio_input(audio: Path):
    """16kHz 單聲道 wav（本程式錄的檔）直接用 soundfile 讀，不經過 av；其他格式交給 faster-whisper。"""
    if audio.suffix.lower() == ".wav":
        try:
            import soundfile as sf
            data, sr = sf.read(str(audio), dtype="float32", always_2d=True)
            if sr == SR and data.shape[1] == 1:
                return data[:, 0]
        except Exception:
            pass
    return str(audio)


def mode_process(args, audio: Path, out: Path):
    """整個錄音檔一次轉文字，再分段摘要（batch / process 共用）。"""
    model = load_whisper(args)
    segments = transcribe(model, load_audio_input(audio), args)
    del model  # 轉完就釋放顯示卡記憶體，讓 Ollama 有空間載入模型
    import gc
    gc.collect()
    if not segments:
        print("⚠️ 沒有辨識到任何內容。")
        return
    an = Analyzer(args, out)
    for chunk in chunk_by_time(segments, args.stage_minutes * 60):
        an.stage_buf = chunk
        an.flush_stage()
    finish(args, out, segments, an)


def live_worker(chunk_q, model, args, out: Path, an: Analyzer, result: dict):
    sec = max(10, int(args.chunk_min * 60))
    all_segments, tail, stage_start = [], "", None
    while True:
        item = chunk_q.get()
        if item is None:
            break
        idx, pcm = item
        offset, length = idx * sec, len(pcm) / SR
        audio = pcm.astype(np.float32) / 32768.0
        new = transcribe(model, audio, args, offset, tail)  # tail：前一段結尾，當作上下文提示
        if not new:
            continue
        all_segments += new
        an.stage_buf += new
        tail = "".join(s["text"] for s in new)[-100:]
        with (out / "transcript.txt").open("a", encoding="utf-8") as f:
            f.write(segments_to_text(new) + "\n")
        if stage_start is None:
            stage_start = offset
        an.chunk_note(f"{fmt_time(offset)}–{fmt_time(offset + length)}", segments_to_text(new))
        if offset + length - stage_start >= args.stage_minutes * 60 - 1:
            an.flush_stage()
            stage_start = None
    result["segments"] = all_segments


def mode_live(args, out: Path):
    model = load_whisper(args)  # 先載入模型，錄音開始後才不會延遲
    an = Analyzer(args, out)
    chunk_q: "queue.Queue" = queue.Queue()
    result: dict = {}
    t_work = threading.Thread(target=live_worker, args=(chunk_q, model, args, out, an, result))
    t_work.start()
    run_recorder(out / "audio.wav", args, chunk_q)
    t_work.join()
    segments = result.get("segments", [])
    if not segments:
        print("⚠️ 沒有辨識到任何內容。")
        return
    finish(args, out, segments, an)


# ======================= 參數 =======================
def build_parser():
    p = argparse.ArgumentParser(description="可設定的會議錄音/轉文字/摘要工具",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("mode", choices=["devices", "record", "batch", "live", "process"])
    p.add_argument("--config", help="JSON 設定檔（命令列參數優先）")
    p.add_argument("--audio", help="process 模式使用的錄音檔")
    p.add_argument("--title", default="會議", help="PDF 標題")
    p.add_argument("--outdir", default="meetings")
    p.add_argument("--mic", default=None, help="麥克風編號或名稱（見 devices）")

    g = p.add_argument_group("語音辨識（Whisper）")
    g.add_argument("--language", default="zh",
                   help="zh=中英台夾雜 / en=純英文 / ja ... / auto=自動偵測（只偵測單一語言，不適合夾雜）")
    g.add_argument("--whisper-model", default=None, help="預設：GPU large-v3、CPU small")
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
    g.add_argument("--whisper-prompt", default=None, help="自訂 Whisper 提示詞（覆蓋預設）")

    g = p.add_argument_group("處理節奏")
    g.add_argument("--chunk-min", type=float, default=1.0, help="live 模式：每幾分鐘轉一次文字（1/5/10...）")
    g.add_argument("--stage-minutes", type=int, default=10, help="每幾分鐘做一次階段性總結")
    g.add_argument("--chunk-notes", action=argparse.BooleanOptionalAction, default=True,
                   help="live 模式：每段轉完是否立刻做重點分析（--no-chunk-notes 可關閉）")

    g = p.add_argument_group("分析（LLM）")
    g.add_argument("--backend", default="ollama", choices=["none", "ollama", "claude", "openai"],
                   help="none=只轉文字不分析")
    g.add_argument("--llm-model", default=None, help="模型名稱，例如 qwen2.5:7b / claude-sonnet-5-5 / gpt-4o-mini")
    g.add_argument("--base-url", default=None,
                   help="ollama 位址，或 openai 相容服務位址（LM Studio、vLLM 等）")
    g.add_argument("--api-key-env", default=None, help="存放 API key 的環境變數名稱（預設用各家官方名稱）")
    g.add_argument("--num-ctx", type=int, default=8192, help="ollama 上下文長度")
    g.add_argument("--minutes-backend", default=None, choices=["ollama", "claude", "openai"],
                   help="最終會議記錄改用另一個 backend（例如平常用本機，最後一次用 claude）")
    g.add_argument("--minutes-model", default=None, help="最終會議記錄使用的模型（搭配 --minutes-backend）")
    g.add_argument("--output-lang", default="auto", choices=["auto", "zh", "en"],
                   help="摘要與會議記錄的語言；auto：--language en 用英文，其餘用繁中")
    return p


def parse():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args()
    p = build_parser()
    if known.config:
        cfg = json.loads(Path(known.config).read_text(encoding="utf-8"))
        valid = {a.dest for a in p._actions} - {"mode", "help"}
        for k in cfg:
            if k not in valid:
                print(f"⚠️ 設定檔中未知的欄位已忽略：{k}")
        p.set_defaults(**{k: v for k, v in cfg.items() if k in valid})
    return p.parse_args()


def main():
    args = parse()

    if args.mode == "devices":
        import sounddevice as sd
        print(sd.query_devices())
        return

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)
    print(f"📁 輸出資料夾：{out.resolve()}")

    if args.mode == "record":
        run_recorder(out / "audio.wav", args)
        print(f"✅ 錄音已存檔：{out / 'audio.wav'}")
    elif args.mode == "batch":
        audio = out / "audio.wav"
        run_recorder(audio, args)
        mode_process(args, audio, out)
    elif args.mode == "live":
        mode_live(args, out)
    elif args.mode == "process":
        if not args.audio:
            raise SystemExit("process 模式需要 --audio 錄音檔")
        src = Path(args.audio)
        audio = out / f"audio{src.suffix}"
        shutil.copy(src, audio)
        mode_process(args, audio, out)


if __name__ == "__main__":
    main()

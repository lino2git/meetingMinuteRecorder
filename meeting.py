#!/usr/bin/env python3
"""
可設定的會議小幫手（主程式）。需與同一資料夾的兩個檔案放在一起：
    asr.py       語音辨識引擎（Whisper 或其他模型，可抽換）
    prompts.py   所有給 AI 的提示詞（可抽換、可用 JSON 覆蓋）

live 模式的流程：
    1 選擇麥克風
    2 開始錄音
    3 每 N 分鐘轉文字，交給 AI 產生「目前重點摘要」（轉文字與 AI 都在背景執行緒，錄音不會中斷）
    4 停止錄音（Ctrl+C）
    5 儲存原始音檔（audio.wav，錄音時就持續寫入，當機也不會全部遺失）
    6 把整場錄音重新轉成文字稿
    7 文字稿 -> 階段性總結 -> 會議記錄（md + PDF）

模式（第一個參數）：
    devices   列出麥克風
    record    只錄音（不轉文字、不分析）
    live      上面 1~7 步完整流程
    batch     錄音中完全不處理，停止後才做 6、7（電腦比較弱時用）
    process   對現成錄音檔（--audio）做 6、7

範例：
    python meeting.py devices
    python meeting.py live --config meeting_config.json
    python meeting.py live --chunk-min 5 --backend ollama --llm-model qwen2.5:7b
    python meeting.py live --asr-model small --final-asr-model large-v3   # 錄音中用快的模型，最後用準的
    python meeting.py live --asr hf-whisper --asr-model 某個/台語微調模型
    python meeting.py live --no-final-pass          # 不重轉整場，直接用錄音中轉出的文字
    python meeting.py live --prompts my_prompts.json
    python meeting.py process --audio 會議.m4a --backend claude
    # 命令列參數會覆蓋設定檔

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
import sys
import threading
import time
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

import asr  # 語音辨識（import 時會處理 Windows 的 CUDA DLL 路徑）
from prompts import load_prompts, render

SR = asr.SR

DEFAULT_MODELS = {
    "ollama": "qwen2.5:3b",
    "claude": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",  # 請改成你帳號可用的模型
}

# 舊版設定檔的欄位名稱 -> 新名稱
LEGACY_KEYS = {"whisper_model": "asr_model", "whisper_prompt": "asr_prompt"}


class Cancelled(Exception):
    """用來中止背景轉文字。"""


def output_lang(args) -> str:
    if args.output_lang != "auto":
        return args.output_lang
    return "en" if args.language == "en" else "zh"


# ======================= 小工具 =======================
def fmt_time(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def segments_to_text(segments) -> str:
    return "\n".join(f"[{fmt_time(s['start'])}] {s['text']}" for s in segments)


def print_seg(item) -> None:
    print(f"[{fmt_time(item['start'])}] {item['text']}")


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


# ======================= ASR 設定 =======================
def asr_options(args, final: bool = False) -> asr.ASROptions:
    """final=True：整場轉文字用的設定（可另外指定引擎/模型，沒指定就沿用錄音中的）。"""
    engine, model = args.asr, args.asr_model
    if final and (args.final_asr or args.final_asr_model):
        engine = args.final_asr or args.asr
        model = args.final_asr_model
    return asr.ASROptions(
        engine=engine, model=model, device=args.device, compute_type=args.compute_type,
        language=args.language, multilingual=args.multilingual, beam_size=args.beam_size,
        no_repeat_ngram_size=args.no_repeat_ngram_size, repetition_penalty=args.repetition_penalty,
        condition_on_previous_text=args.condition_on_previous_text,
    )


def asr_prompt(args, prompts, tail: str = "") -> str:
    """辨識引導文字 = 提示詞檔的 asr_hint（或 --asr-prompt）+ 關鍵字 + 前一段結尾。"""
    base = args.asr_prompt if args.asr_prompt is not None else prompts.get("asr_hint", "")
    if args.vocab:
        base = f"{base} 關鍵字/Terms: {args.vocab}。"
    return (base + " " + tail).strip()


# ======================= 1. 選擇麥克風 =======================
def choose_mic(args):
    """回傳 sounddevice 的 device（編號/名稱），None 代表系統預設。"""
    if args.mic is not None:
        return int(args.mic) if str(args.mic).isdigit() else args.mic
    if args.non_interactive or not sys.stdin.isatty():
        return None

    import sounddevice as sd
    devices, hostapis = sd.query_devices(), sd.query_hostapis()
    try:
        default_in = sd.default.device[0]
    except Exception:
        default_in = -1
    inputs = [(i, d) for i, d in enumerate(devices) if d["max_input_channels"] > 0]
    if not inputs:
        raise SystemExit("❌ 找不到任何錄音裝置。")
    try:
        default_host = sd.default.hostapi
    except Exception:
        default_host = None

    show_all = False
    while True:
        rows = [(i, d) for i, d in inputs if show_all or d["hostapi"] == default_host or default_host is None]
        print("\n🎤 請選擇麥克風來源（* = 系統預設）：")
        for i, d in rows:
            mark = "*" if i == default_in else " "
            print(f"  {mark} [{i}] {d['name']}  ({hostapis[d['hostapi']]['name']}, {d['max_input_channels']}ch)")
        hint = "" if show_all else "，a=顯示全部裝置"
        ans = input(f"輸入編號（Enter=預設{hint}）：").strip().lower()
        if ans == "":
            return None
        if ans == "a":
            show_all = True
            continue
        if ans.isdigit() and int(ans) in {i for i, _ in inputs}:
            return int(ans)
        print("⚠️ 無效的選擇，請重新輸入。")


def check_mic(mic, seconds: float = 1.5) -> None:
    """錄一小段確認麥克風有收到聲音；整場會議錄成靜音就糟了。"""
    import sounddevice as sd
    try:
        rec = sd.rec(int(seconds * SR), samplerate=SR, channels=1, dtype="int16", device=mic)
        sd.wait()
    except Exception as e:
        raise SystemExit(f"❌ 無法開啟麥克風：{e}\n   可用 `python meeting.py devices` 查看裝置，並用 --mic 指定。")
    peak = int(np.abs(rec).max())
    db = 20 * np.log10(max(peak, 1) / 32768)
    print(f"🔈 麥克風測試：音量峰值 {db:.0f} dBFS", end="")
    if peak < 100:
        print("  ⚠️ 幾乎沒有聲音，請確認是否選對裝置、有沒有靜音。")
    else:
        print("  ✅")


# ======================= 2/4. 錄音 =======================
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


def recorder(out_wav, on_chunk, stop, chunk_sec, mic, errors):
    """持續錄音寫入完整 wav；若 on_chunk 不是 None，每 chunk_sec 秒把一段音訊交給它（只是放進佇列，不會卡住錄音）。"""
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
            t0, last_tick, last_flush = time.time(), -1, time.time()
            while not stop.is_set() or not audio_q.empty():
                elapsed = int(time.time() - t0)
                if elapsed != last_tick and not stop.is_set():
                    last_tick = elapsed
                    show_status(elapsed, live=on_chunk is not None)
                try:
                    data = audio_q.get(timeout=0.5)
                except queue.Empty:
                    continue
                f.write(data)
                if time.time() - last_flush > 30:  # 定期寫入硬碟，程式異常結束時也留得住大部分錄音
                    try:
                        f.flush()
                    except Exception:
                        pass
                    last_flush = time.time()
                if on_chunk is None:
                    continue
                buf.append(data)
                n += len(data)
                if n >= target:
                    on_chunk(idx, np.concatenate(buf)[:, 0])
                    buf, n, idx = [], 0, idx + 1
            if on_chunk is not None and n > SR * 3:  # 尾段超過 3 秒才處理
                on_chunk(idx, np.concatenate(buf)[:, 0])
    except Exception as e:
        errors.append(e)


def run_recorder(out_wav, args, mic, on_chunk=None):
    chunk_sec = max(10, int(args.chunk_min * 60))
    stop = threading.Event()
    errors: list = []
    t = threading.Thread(target=recorder, args=(out_wav, on_chunk, stop, chunk_sec, mic, errors))
    t.start()
    try:
        while t.is_alive():
            t.join(timeout=0.5)
    except KeyboardInterrupt:
        print("\n⏹️  停止錄音...")
        stop.set()
    t.join()
    if errors:
        raise SystemExit(f"\n❌ 錄音失敗：{errors[0]}")


def report_saved_audio(path: Path) -> bool:
    """5. 確認原始音檔已存檔。"""
    try:
        import soundfile as sf
        info = sf.info(str(path))
        print(f"\n💾 原始音檔已儲存：{path.resolve()}（{fmt_time(info.duration)}，{path.stat().st_size / 1e6:.1f} MB）")
        return info.frames > 0
    except Exception:
        return path.exists() and path.stat().st_size > 0


# ======================= 3. 錄音中的背景處理 =======================
class LivePipeline:
    """錄音執行緒只把音訊放進佇列；轉文字、AI 摘要各在自己的執行緒，彼此不會互相等待，更不會卡住錄音。
    任何一段處理失敗都只會印出警告，錄音照常進行。"""

    def __init__(self, args, engine, prompts, an: "Analyzer", out: Path):
        self.args, self.engine, self.prompts, self.an, self.out = args, engine, prompts, an, out
        self.sec = max(10, int(args.chunk_min * 60))
        self.asr_q: "queue.Queue" = queue.Queue()
        self.llm_q: "queue.Queue" = queue.Queue()
        self.cancel = threading.Event()
        self.segments: list = []
        self.t_asr = threading.Thread(target=self._asr_loop, name="asr")
        self.t_llm = threading.Thread(target=self._llm_loop, name="llm")

    def start(self):
        self.t_asr.start()
        self.t_llm.start()

    def feed(self, idx: int, pcm) -> None:
        self.asr_q.put((idx, pcm))

    def close(self, cancel: bool = False) -> None:
        """錄音結束後呼叫。cancel=True：放棄還沒處理的段落（因為接著要重轉整場）。"""
        if cancel:
            self.cancel.set()
        self.asr_q.put(None)
        self.t_asr.join()
        self.t_llm.join()

    def _on_seg(self, item):
        if self.cancel.is_set():
            raise Cancelled()
        print_seg(item)

    def _asr_loop(self):
        tail = ""
        live_txt = self.out / "live_transcript.txt"
        try:
            while True:
                item = self.asr_q.get()
                if item is None:
                    break
                if self.cancel.is_set():
                    continue
                idx, pcm = item
                offset, length = idx * self.sec, len(pcm) / SR
                try:
                    audio = pcm.astype(np.float32) / 32768.0
                    new = self.engine.transcribe(audio, offset, asr_prompt(self.args, self.prompts, tail),
                                                 on_segment=self._on_seg)
                except Cancelled:
                    continue
                except Exception as e:
                    print(f"⚠️ 第 {idx + 1} 段轉文字失敗（錄音不受影響）：{e}")
                    continue
                if not new:
                    continue
                self.segments += new
                tail = "".join(s["text"] for s in new)[-100:]  # 前一段結尾，當作下一段的上下文提示
                with live_txt.open("a", encoding="utf-8") as f:
                    f.write(segments_to_text(new) + "\n")
                self.llm_q.put((f"{fmt_time(offset)}–{fmt_time(offset + length)}", segments_to_text(new)))
        finally:
            self.llm_q.put(None)

    def _llm_loop(self):
        while True:
            item = self.llm_q.get()
            if item is None:
                break
            if self.cancel.is_set():
                continue
            label, text = item
            try:
                self.an.chunk_note(label, text)
            except Exception as e:
                print(f"⚠️ AI 重點摘要失敗（錄音不受影響）：{e}")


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
    """負責錄音中的重點摘要、整場的階段性總結、最終會議記錄。backend=none 時全部略過。"""

    def __init__(self, args, out: Path, prompts: dict):
        self.args, self.out, self.P = args, out, prompts
        self.on = args.backend != "none"
        self.prev_note = "-"
        self.stages: list = []      # [(時段標籤, 內容)]
        self._stage_ok: list = []   # 與 stages 對應；失敗的時段不放進最終會議記錄
        self.notes_path = out / "live_notes.md"

    def _append(self, path: Path, text: str):
        with path.open("a", encoding="utf-8") as f:
            f.write(text)

    def chunk_note(self, label: str, text: str):
        """錄音中：這一段的重點摘要。"""
        if not (self.on and self.args.chunk_notes):
            return
        try:
            note = ask_llm(render(self.P["note"], prev=self.prev_note, text=text), self.args)
        except Exception as e:  # 分析失敗不要影響其他流程
            note = f"(分析失敗：{e})"
        else:
            self.prev_note = note
        print(f"💡 {label} 重點：\n{note}\n")
        self._append(self.notes_path, f"### {label}\n{note}\n\n")

    def summarize_stages(self, segments):
        """整場文字稿 -> 每 stage_minutes 分鐘一個階段性總結。"""
        if not self.on:
            return
        for chunk in chunk_by_time(segments, self.args.stage_minutes * 60):
            label = f"{fmt_time(chunk[0]['start'])} - {fmt_time(chunk[-1]['end'])}"
            ok = True
            try:
                body = ask_llm(render(self.P["stage"], text=segments_to_text(chunk)), self.args)
            except Exception as e:
                body, ok = f"(階段摘要失敗：{e})", False
            self.stages.append((label, body))
            self._stage_ok.append(ok)
            print(f"\n📌 階段性總結 {label}\n{body}\n")
            self._append(self.out / "stages.md", f"## 階段性總結 {label}\n{body}\n\n")

    def final_minutes(self):
        good = [s for s, ok in zip(self.stages, self._stage_ok) if ok]
        if not self.on or not good:
            return None
        print("📋 產生最終會議記錄...")
        combined = "\n\n".join(f"### {l}\n{b}" for l, b in good)
        margs = self.args
        if self.args.minutes_backend:  # 最終會議記錄改用另一個 backend / 模型
            margs = argparse.Namespace(**vars(self.args))
            margs.backend = self.args.minutes_backend
            margs.llm_model = self.args.minutes_model
            margs.base_url = None
        try:
            return ask_llm(render(self.P["minutes"], text=combined), margs)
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


# ======================= 6. 整場轉文字 / 7. 會議記錄 =======================
def transcribe_final(args, prompts, audio_path: Path, live_engine, live_segments):
    """6. 把整場音檔轉成文字稿。若沒有要重轉（--no-final-pass），直接使用錄音中轉出的文字。"""
    if not args.final_pass and live_segments:
        if live_engine:
            live_engine.close()
        print("ℹ️ 使用錄音中轉出的文字稿（--no-final-pass）")
        return live_segments

    opts = asr_options(args, final=True)
    if live_engine and live_engine.opts.key() == opts.key():
        engine = live_engine  # 同一個模型，直接沿用，不必重新載入
    else:
        if live_engine:
            live_engine.close()  # 先釋放顯示卡記憶體，再載入整場用的模型
        engine = asr.load_engine(opts)

    print("📝 整場錄音轉文字中（長錄音需要幾分鐘）...")
    t0, segs = time.time(), []
    try:
        audio = asr.load_audio(audio_path)
        duration = len(audio) / SR
        segs = engine.transcribe(audio, 0.0, asr_prompt(args, prompts),
                                 on_segment=print_seg, batch_size=args.batch_size)
    finally:
        engine.close()  # 轉完就釋放顯示卡記憶體，讓 Ollama 有空間載入模型
    cost = time.time() - t0
    print(f"✅ 轉文字完成：錄音 {fmt_time(duration)}，耗時 {fmt_time(cost)}（約 {duration / max(cost, 1):.1f} 倍速）")
    if not segs and live_segments:
        print("⚠️ 整場轉文字沒有內容，改用錄音中轉出的文字稿。")
        return live_segments
    return segs


def finish(args, out: Path, segments, an: Analyzer):
    """7. 文字稿 -> 階段性總結 -> 會議記錄，並寫出所有檔案。"""
    transcript = segments_to_text(segments)
    (out / "transcript.txt").write_text(transcript, encoding="utf-8")
    make_pdf(out / "transcript.pdf", f"{args.title} - 逐字稿", [("", transcript)])
    an.summarize_stages(segments)
    minutes = an.final_minutes()
    if minutes:
        (out / "minutes.md").write_text(minutes, encoding="utf-8")
        sections = [("階段性摘要", "")] + an.stages + [("會議記錄", minutes)]
        make_pdf(out / "minutes.pdf", f"{args.title} - 會議記錄", sections)
    print(f"\n🎉 完成：{out.resolve()}")


# ======================= 各模式 =======================
def mode_session(args, out: Path, live: bool):
    """live=True：1~7 全流程；live=False（batch）：錄音中不處理。"""
    prompts = load_prompts(output_lang(args), args.prompts)
    an = Analyzer(args, out, prompts)
    audio_path = out / "audio.wav"

    mic = choose_mic(args)                                   # 1. 選擇麥克風
    check_mic(mic)

    engine, pipe = None, None
    if live:
        engine = asr.load_engine(asr_options(args))          # 先載入模型，錄音開始後才不會延遲
        pipe = LivePipeline(args, engine, prompts, an, out)
        pipe.start()

    if not args.non_interactive and sys.stdin.isatty():
        try:
            input("\n✅ 準備完成，按 Enter 開始錄音 ...")
        except (KeyboardInterrupt, EOFError):
            if pipe:
                pipe.close(cancel=True)
            return
    try:
        run_recorder(audio_path, args, mic, pipe.feed if pipe else None)   # 2~4. 錄音 / 背景處理 / 停止
    except SystemExit:
        if pipe:
            pipe.close(cancel=True)
        raise

    if not report_saved_audio(audio_path):                   # 5. 原始音檔
        if pipe:
            pipe.close(cancel=True)
        print("⚠️ 沒有錄到任何聲音。")
        return

    live_segments = []
    if pipe:
        print("⏳ 等待錄音中的背景處理收尾...")
        pipe.close(cancel=args.final_pass)  # 之後要重轉整場，就不必等還沒處理完的段落
        live_segments = pipe.segments

    try:
        segments = transcribe_final(args, prompts, audio_path, engine, live_segments)   # 6
        if not segments:
            print("⚠️ 沒有辨識到任何內容。")
            return
        finish(args, out, segments, an)                                                  # 7
    except KeyboardInterrupt:
        print(f"\n⏹️ 已中斷。原始音檔已保留：{audio_path}\n"
              f"   之後可重跑：python meeting.py process --audio \"{audio_path}\"")


def mode_process(args, out: Path, src: Path):
    """對現成錄音檔做 6、7。"""
    prompts = load_prompts(output_lang(args), args.prompts)
    audio_path = out / f"audio{src.suffix}"
    shutil.copy(src, audio_path)
    an = Analyzer(args, out, prompts)
    segments = transcribe_final(args, prompts, audio_path, None, [])
    if not segments:
        print("⚠️ 沒有辨識到任何內容。")
        return
    finish(args, out, segments, an)


# ======================= 參數 =======================
def build_parser():
    p = argparse.ArgumentParser(description="可設定的會議錄音/轉文字/摘要工具",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("mode", choices=["devices", "record", "live", "batch", "process"])
    p.add_argument("--config", help="JSON 設定檔（命令列參數優先）")
    p.add_argument("--audio", help="process 模式使用的錄音檔")
    p.add_argument("--title", default="會議", help="PDF 標題")
    p.add_argument("--outdir", default="meetings")
    p.add_argument("--mic", default=None, help="麥克風編號或名稱（見 devices）；不指定會在開始前讓你選")
    p.add_argument("--non-interactive", action="store_true", help="不詢問麥克風、不等 Enter（用系統預設麥克風，立刻開始）")
    p.add_argument("--prompts", default="default", help="提示詞組名稱，或 JSON 檔路徑（見 prompts.py）")

    g = p.add_argument_group("語音辨識（見 asr.py）")
    g.add_argument("--asr", default="faster-whisper", help="辨識引擎：faster-whisper / hf-whisper / 外掛註冊的名稱")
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
    g.add_argument("--chunk-min", type=float, default=5.0, help="live 模式：錄音中每幾分鐘轉一次文字（1/5/10...）")
    g.add_argument("--stage-minutes", type=int, default=10, help="整場轉完後，每幾分鐘做一次階段性總結")
    g.add_argument("--chunk-notes", action=argparse.BooleanOptionalAction, default=True,
                   help="live 模式：錄音中每段轉完是否立刻做重點摘要（--no-chunk-notes 可關閉）")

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


def load_jsonc(path) -> dict:
    """讀 JSON 設定檔，允許 // 單行註解與 /* */ 區塊註解（字串裡的 // 不受影響；不支援結尾多餘逗號）。"""
    text = Path(path).read_text(encoding="utf-8-sig")
    out, i, n, in_str, esc = [], 0, len(text), False, False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif c == "/" and text[i + 1:i + 2] == "/":
            while i < n and text[i] != "\n":
                i += 1
            continue
        elif c == "/" and text[i + 1:i + 2] == "*":
            end = text.find("*/", i + 2)
            i = n if end == -1 else end + 2
            continue
        else:
            out.append(c)
        i += 1
    return json.loads("".join(out))


def parse():
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args()
    p = build_parser()
    if known.config:
        cfg = load_jsonc(known.config)
        cfg = {LEGACY_KEYS.get(k, k): v for k, v in cfg.items()}  # 相容舊設定檔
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

    if args.asr_plugin:
        asr.load_plugin(args.asr_plugin)

    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")
    out = Path(args.outdir) / stamp
    out.mkdir(parents=True, exist_ok=True)
    print(f"📁 輸出資料夾：{out.resolve()}")

    if args.mode == "record":
        mic = choose_mic(args)
        check_mic(mic)
        run_recorder(out / "audio.wav", args, mic)
        report_saved_audio(out / "audio.wav")
    elif args.mode in ("live", "batch"):
        mode_session(args, out, live=args.mode == "live")
    elif args.mode == "process":
        if not args.audio:
            raise SystemExit("process 模式需要 --audio 錄音檔")
        mode_process(args, out, Path(args.audio))


if __name__ == "__main__":
    main()

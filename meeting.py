#!/usr/bin/env python3
"""
可設定的會議小幫手（主程式）。需與同一資料夾的這些檔案放在一起：
    asr.py       語音辨識引擎（Whisper 或其他模型，可抽換）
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
    audio.wav  chunks.json  chunks/  live_transcript.txt  live_notes.md
    transcript.txt/.json/.pdf  stages.md/.json
    minutes_transcript.md/.pdf  minutes_topics.md/.pdf  topics.md

安裝：
    pip install faster-whisper sounddevice soundfile reportlab requests numpy
    pip install anthropic     # 若用 --backend claude
    pip install openai        # 若用 --backend openai（也可連 LM Studio 等相容服務）
    # Windows GPU 若找不到 cublas/cudnn：pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
需要 Python 3.9+。
"""
import argparse
import builtins
import datetime
import json
import os
import queue
import shutil
import sys
import threading
import time
import unicodedata
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

import asr  # 語音辨識（import 時會處理 Windows 的 CUDA DLL 路徑）
import llm
import minutes
from chunks import ChunkStore, merge_overlap, rebuild_merged
from common import SR, chunk_by_time, fmt_time, segments_to_text
from prompts import load_prompts, render

# 舊版設定檔的欄位名稱 -> 新名稱
LEGACY_KEYS = {"whisper_model": "asr_model", "whisper_prompt": "asr_prompt"}


class Cancelled(Exception):
    """用來中止背景轉文字。"""


# ======================= 主控台輸出（底部常駐狀態列） =======================
_print_lock = threading.RLock()
_status_len = 0  # 目前狀態列佔用的顯示寬度；0 表示沒有狀態列


def _width(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def print(*args, **kwargs):  # noqa: A001  取代內建 print：先擦掉狀態列，輸出訊息後，下一秒狀態列會自動重畫
    global _status_len
    with _print_lock:
        if _status_len:
            sys.stdout.write("\r" + " " * _status_len + "\r")
            _status_len = 0
        builtins.print(*args, **kwargs)


def show_status(elapsed: int, extra: str = "") -> None:
    """每秒更新一次：畫面底部顯示錄音時間（Windows 標題列同步顯示）。"""
    global _status_len
    label = fmt_time(elapsed)
    set_title(f"錄音中 {label}")
    line = f"● 錄音中 {label}{extra}  (Ctrl+C 結束)"
    w = _width(line)
    with _print_lock:
        builtins.print("\r" + line + " " * max(0, _status_len - w), end="", flush=True)
        _status_len = w


def clear_status() -> None:
    global _status_len
    with _print_lock:
        if _status_len:
            sys.stdout.write("\r" + " " * _status_len + "\r")
            sys.stdout.flush()
            _status_len = 0


def set_title(text: str) -> None:
    """Windows：把已錄音時間顯示在視窗標題列。"""
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW(text)
        except Exception:
            pass


llm.log = print  # 讓 llm.py 的等待訊息也會避開錄音狀態列


def set_thread_priority(level: int) -> None:
    """Windows：調整「目前這條執行緒」的優先權（1=高於一般，-1=低於一般）。其他系統不處理。"""
    if os.name != "nt":
        return
    try:
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentThread.restype = ctypes.c_void_p
        k.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        k.SetThreadPriority(k.GetCurrentThread(), level)
    except Exception:
        pass


def disable_quickedit():
    """Windows：關閉主控台「快速編輯模式」。否則在視窗裡不小心點一下滑鼠，程式輸出就會被暫停，
    任何要印字的執行緒都會卡住。回傳原本的設定，錄音結束後還原。"""
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        k = ctypes.windll.kernel32
        k.GetStdHandle.restype = wintypes.HANDLE
        h = k.GetStdHandle(-10)  # STDIN
        mode = wintypes.DWORD()
        if not k.GetConsoleMode(h, ctypes.byref(mode)):
            return None
        old = mode.value
        k.SetConsoleMode(h, (old & ~0x0040) | 0x0080)  # 關閉 QUICK_EDIT，開啟 EXTENDED_FLAGS
        return (h, old)
    except Exception:
        return None


def restore_console(saved) -> None:
    if not saved or os.name != "nt":
        return
    try:
        import ctypes
        ctypes.windll.kernel32.SetConsoleMode(saved[0], saved[1])
    except Exception:
        pass


def output_lang(args) -> str:
    if args.output_lang != "auto":
        return args.output_lang
    return "en" if args.language == "en" else "zh"


def print_seg(item) -> None:
    print(f"[{fmt_time(item['start'])}] {item['text']}")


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
    line = f"🔈 麥克風測試：音量峰值 {db:.0f} dBFS" + ("  ⚠️ 幾乎沒有聲音，請確認是否選對裝置、有沒有靜音。" if peak < 100 else "  ✅")
    print(line)


# ======================= 2/4. 錄音 =======================
def effective_overlap(args) -> float:
    """重疊秒數；不超過區段長度的 1/3。"""
    chunk_sec = max(10, int(args.chunk_min * 60))
    return max(0.0, min(float(args.overlap_sec), chunk_sec / 3))


def recorder(out_wav, on_chunk, stop, chunk_sec, overlap_sec, mic, errors, clock, stats):
    """錄音執行緒。只做三件事：收音訊、寫入 wav、切段交給 on_chunk。
    刻意「不碰」任何可能被外部卡住的東西（不呼叫 AI、不印狀態列），而且 on_chunk 出任何錯都會被吞掉，
    所以不管 Whisper / Ollama / 螢幕輸出發生什麼事，錄音都不會停。"""
    import sounddevice as sd
    import soundfile as sf

    set_thread_priority(1)  # 錄音執行緒優先權高於一般（Windows）
    audio_q: "queue.Queue" = queue.Queue()  # 不設上限：處理再慢，音訊只會暫存在記憶體，不會掉

    def cb(indata, frames, time_info, status):
        if status:  # 例如 input overflow：系統來不及取走音訊
            stats["overflow"] += 1
        audio_q.put(indata.copy())

    ov = int(overlap_sec * SR)
    buf, n, idx, target = [], 0, 0, SR * chunk_sec
    prev_tail = np.zeros(0, dtype=np.int16)
    pos = 0  # 目前這段「新音訊」之前已經錄了幾個樣本

    def emit():
        nonlocal buf, n, idx, prev_tail, pos
        new = np.concatenate(buf)[:, 0]
        pcm = np.concatenate([prev_tail, new]) if len(prev_tail) else new
        try:
            on_chunk(idx, pcm, (pos - len(prev_tail)) / SR)
        except Exception as e:  # 切段後的處理出任何問題，都不能讓錄音停下來
            stats["chunk_errors"] += 1
            stats["last_error"] = str(e)
        prev_tail = new[-ov:] if ov else new[:0]
        pos += len(new)
        buf, n, idx = [], 0, idx + 1

    try:
        with sf.SoundFile(out_wav, "w", samplerate=SR, channels=1, subtype="PCM_16") as f, \
                sd.InputStream(samplerate=SR, channels=1, dtype="int16", device=mic, callback=cb,
                               latency="high"):  # high：緩衝大一點，系統忙的時候比較不會漏音
            clock["t0"] = time.time()
            last_flush = time.time()
            while not stop.is_set() or not audio_q.empty():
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
                    emit()
            if on_chunk is not None and n > SR * 3:  # 尾段超過 3 秒才處理
                emit()
    except Exception as e:
        errors.append(e)


def run_recorder(out_wav, args, mic, on_chunk=None, status_extra=None):
    """主執行緒負責顯示狀態列；錄音在另一條執行緒。就算螢幕輸出卡住，也只有主執行緒受影響，錄音照常。"""
    chunk_sec = max(10, int(args.chunk_min * 60))
    stop = threading.Event()
    errors: list = []
    clock: dict = {}
    stats = {"overflow": 0, "chunk_errors": 0, "last_error": ""}
    saved_console = disable_quickedit()
    t = threading.Thread(target=recorder, name="recorder",
                         args=(out_wav, on_chunk, stop, chunk_sec, effective_overlap(args), mic, errors, clock, stats))
    t.start()
    announced, last_tick, seen_over, seen_err = False, -1, 0, 0
    try:
        while t.is_alive():
            t.join(timeout=0.25)
            if "t0" not in clock:
                continue
            if not announced:
                print("🎙️  錄音中... 按 Ctrl+C 結束")
                announced = True
            if stats["overflow"] > seen_over:
                seen_over = stats["overflow"]
                print(f"⚠️ 音訊緩衝溢位（累計 {seen_over} 次）：電腦太忙，可能漏掉極短的聲音")
            if stats["chunk_errors"] > seen_err:
                seen_err = stats["chunk_errors"]
                print(f"⚠️ 區段處理出錯（錄音不受影響）：{stats['last_error']}")
            elapsed = int(time.time() - clock["t0"])
            if elapsed != last_tick:
                last_tick = elapsed
                try:
                    extra = status_extra() if status_extra else ""
                except Exception:
                    extra = ""
                show_status(elapsed, extra)
    except KeyboardInterrupt:
        print("\n⏹️  停止錄音...")
        stop.set()
    t.join()
    clear_status()
    restore_console(saved_console)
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
    任何一段處理失敗，都只會把該段標成 failed 並印出警告，錄音照常進行；之後可用 retry 補跑。"""

    def __init__(self, args, engine, prompts, an: "Analyzer", out: Path, store: ChunkStore):
        self.args, self.engine, self.prompts, self.an, self.out, self.store = args, engine, prompts, an, out, store
        self.asr_q: "queue.Queue" = queue.Queue()
        self.llm_q: "queue.Queue" = queue.Queue()
        self.cancel = an.cancel  # 與 Analyzer 共用：一旦取消，進行中的 AI 請求也會立刻放棄
        self.segments: list = []  # 已去除重疊重複的整合逐字稿
        self.t_asr = threading.Thread(target=self._asr_loop, name="asr")
        self.t_llm = threading.Thread(target=self._llm_loop, name="llm")

    def start(self):
        self.t_asr.start()
        self.t_llm.start()

    def feed(self, idx: int, pcm, start_sec: float) -> None:
        self.store.register(idx, start_sec, pcm)  # 先登記（含區段音檔），之後才進佇列
        self.asr_q.put((idx + 1, pcm, start_sec))

    def status(self) -> str:
        total, asr_done, sum_done = self.store.counts()
        if not total:
            return ""
        return f"  (段落 {total} · 轉文字 {asr_done} · 摘要 {sum_done})"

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
        set_thread_priority(-1)  # 背景處理優先權低於一般，讓位給錄音（Windows）
        tail = ""
        live_txt = self.out / "live_transcript.txt"
        st = self.store
        try:
            while True:
                item = self.asr_q.get()
                if item is None:
                    break
                cid, pcm, start = item
                if self.cancel.is_set():
                    st.update(cid, transcription_status="cancelled", summary_status="cancelled")
                    continue
                st.update(cid, transcription_status="running")
                try:
                    audio = pcm.astype(np.float32) / 32768.0
                    new = self.engine.transcribe(audio, start, asr_prompt(self.args, self.prompts, tail),
                                                 on_segment=self._on_seg)
                except Cancelled:
                    st.update(cid, transcription_status="cancelled", summary_status="cancelled")
                    continue
                except Exception as e:
                    print(f"⚠️ 第 {cid} 段轉文字失敗（錄音不受影響，之後可用 retry 補跑）：{e}")
                    st.update(cid, transcription_status="failed", transcription_error=str(e))
                    continue
                tail = "".join(s["text"] for s in new)[-100:]  # 前一段結尾，當作下一段的上下文提示
                ov_start, ov_end = chunk_overlap(st, cid)
                kept, self.segments = merge_overlap(self.segments, new, ov_start, ov_end)
                st.save_segments(cid, new, kept)
                st.update(cid, transcription_status="completed", transcription_error=None)
                if kept:
                    with live_txt.open("a", encoding="utf-8") as f:
                        f.write(segments_to_text(kept) + "\n")
                    self.llm_q.put(cid)
                else:
                    st.update(cid, summary_status="skipped")
        finally:
            self.llm_q.put(None)

    def _llm_loop(self):
        set_thread_priority(-1)
        while True:
            cid = self.llm_q.get()
            if cid is None:
                break
            if self.cancel.is_set():
                self.store.update(cid, summary_status="cancelled")
                continue
            try:
                self.an.chunk_note(cid)
            except Exception as e:
                print(f"⚠️ 第 {cid} 段 AI 重點摘要失敗（錄音不受影響）：{e}")
                self.store.update(cid, summary_status="failed", summary_error=str(e))


def chunk_overlap(store: ChunkStore, cid: int):
    from chunks import chunk_overlap_zone
    return chunk_overlap_zone(store, cid)


# ======================= 分析（錄音中摘要 / 階段性總結） =======================
class Analyzer:
    """負責錄音中每段的重點摘要、整場的階段性總結。backend=none 時全部略過。"""

    def __init__(self, args, out: Path, prompts: dict, store: ChunkStore = None):
        self.args, self.out, self.P, self.store = args, out, prompts, store
        self.on = args.backend != "none"
        self.stages: list = []  # [(時段標籤, 內容, 是否成功)]
        self.notes_path = out / "live_notes.md"
        self.cancel = threading.Event()  # 被 set 時，進行中的 AI 請求會立刻放棄
        self._timeouts = 0               # 連續逾時次數
        self.breaker_open = False        # 連續逾時 2 次後暫停錄音中的摘要，避免後面每一段都白等

    # ----- 錄音中：每段重點 -----
    def chunk_note(self, cid: int):
        st = self.store
        if not (self.on and self.args.chunk_notes):
            st.update(cid, summary_status="skipped")
            return
        _, kept = st.load_segments(cid)
        if not kept:
            st.update(cid, summary_status="skipped")
            return
        if self.breaker_open:
            st.update(cid, summary_status="failed", summary_error="AI 連續逾時，已暫停錄音中的摘要")
            return
        it = st.get(cid)
        label = f"{it['start_time']}–{it['end_time']}"
        st.update(cid, summary_status="running")
        try:
            note = llm.ask_llm(render(self.P["note"], prev=st.latest_summary_before(cid),
                                      text=segments_to_text(kept)), self.args,
                               cancel=self.cancel, label=f"第 {cid} 段重點摘要 {label}")
        except llm.LLMCancelled:
            st.update(cid, summary_status="cancelled")
            return
        except Exception as e:  # 摘要失敗：標記 failed，之後 retry 只需重跑這一步；錄音完全不受影響
            print(f"⚠️ 第 {cid} 段 AI 重點摘要失敗（錄音不受影響，可用 retry 補跑）：{e}")
            st.update(cid, summary_status="failed", summary_error=str(e))
            if isinstance(e, llm.LLMTimeout):
                self._timeouts += 1
                if self._timeouts >= 2 and not self.breaker_open:
                    self.breaker_open = True
                    print("⚠️ AI 連續 2 次逾時：錄音中的摘要先暫停（錄音與轉文字照常）。"
                          "錄完後可用 retry 補跑。")
            return
        self._timeouts = 0
        st.save_summary(cid, note)
        st.update(cid, summary_status="completed", summary_error=None)
        print(f"💡 {label} 重點：\n{note}\n")
        with self.notes_path.open("a", encoding="utf-8") as f:
            f.write(f"### {label}\n{note}\n\n")

    def write_notes_file(self):
        """依序重寫 live_notes.md（失敗的段落會註記）。"""
        if not self.store or not self.store.items:
            return
        parts = []
        for cid in self.store.ids():
            it = self.store.get(cid)
            s = self.store.load_summary(cid)
            label = f"{it['start_time']}–{it['end_time']}"
            if s:
                parts.append(f"### {label}\n{s}\n")
            elif it["summary_status"] in ("failed", "pending", "running"):
                parts.append(f"### {label}\n（摘要尚未完成：{it['summary_status']}，可用 retry 補跑）\n")
        self.notes_path.write_text("\n".join(parts), encoding="utf-8")

    # ----- 整場轉完後：階段性總結 -----
    def summarize_stages(self, segments, cached=None):
        """每 stage_minutes 分鐘一個階段性總結。cached：之前的結果，成功的時段不重跑（retry 用）。"""
        self.stages = []
        if not self.on:
            return
        cache = {l: b for l, b, ok in (cached or []) if ok}
        for chunk in chunk_by_time(segments, self.args.stage_minutes * 60):
            label = f"{fmt_time(chunk[0]['start'])} - {fmt_time(chunk[-1]['end'])}"
            if label in cache:
                body, ok = cache[label], True
                print(f"📌 階段性總結 {label}：沿用先前結果")
            else:
                try:
                    body, ok = llm.ask_llm(render(self.P["stage"], text=segments_to_text(chunk)), self.args,
                                           label=f"階段總結 {label}"), True
                except Exception as e:
                    body, ok = f"(階段摘要失敗：{e})", False
                print(f"\n📌 階段性總結 {label}\n{body}\n")
            self.stages.append((label, body, ok))
        self.save_stages()

    def stage_pairs(self):
        return [(l, b) for l, b, ok in self.stages if ok]

    def save_stages(self):
        (self.out / "stages.json").write_text(
            json.dumps([{"label": l, "body": b, "ok": ok} for l, b, ok in self.stages], ensure_ascii=False, indent=1),
            encoding="utf-8")
        (self.out / "stages.md").write_text(
            "".join(f"## 階段性總結 {l}\n{b}\n\n" for l, b, _ in self.stages), encoding="utf-8")

    def load_stages(self):
        p = self.out / "stages.json"
        if not p.is_file():
            return []
        return [(d["label"], d["body"], d["ok"]) for d in json.loads(p.read_text(encoding="utf-8"))]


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
    t0, segs, duration = time.time(), [], 0.0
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


def make_all_minutes(args, out: Path, segments, an: Analyzer, store, cached_stages=None):
    """階段性總結 → 兩份會議記錄（逐字稿版、議題回查版）。"""
    an.summarize_stages(segments, cached=cached_stages)
    notes = store.notes() if store else []
    results = minutes.generate(args, an.P, segments, an.stage_pairs(), notes, log=print)
    if not results:
        print("⚠️ 沒有產生任何會議記錄。若是 AI 出錯，可用 retry --retry-minutes 重試（不會重跑 Whisper）。")
    for r in results:
        (out / f"{r['stem']}.md").write_text(f"> {r['note']}\n\n{r['text']}\n", encoding="utf-8")
        sections = [("產生方式", r["note"]), ("", r["text"])] + r["extra"]
        make_pdf(out / f"{r['stem']}.pdf", f"{args.title} - {r['label']}", sections)
        for name, content in r["files"].items():
            (out / name).write_text(content, encoding="utf-8")
    return results


def finish(args, out: Path, segments, an: Analyzer, store=None):
    """7. 寫出逐字稿，並產生會議記錄。"""
    transcript = segments_to_text(segments)
    (out / "transcript.txt").write_text(transcript, encoding="utf-8")
    (out / "transcript.json").write_text(json.dumps(segments, ensure_ascii=False), encoding="utf-8")
    make_pdf(out / "transcript.pdf", f"{args.title} - 逐字稿", [("", transcript)])
    results = make_all_minutes(args, out, segments, an, store)
    if results or args.backend == "none":
        print(f"\n🎉 完成：{out.resolve()}")
    else:
        print(f"\n✅ 音檔與逐字稿已完成：{out.resolve()}")
        print("⚠️ 但 AI 會議記錄沒有產生。處理好 AI 服務（例如啟動 Ollama）後，執行下面指令補產生"
              "（不用重錄、不重跑 Whisper；命令列參數請與原本相同，例如 --config）：\n"
              f"   python meeting.py retry --session \"{out}\" --retry-minutes")


def preflight_llm(args) -> bool:
    """開始前檢查 AI 服務。有問題時說明原因；互動模式下讓你選擇繼續（AI 步驟之後可用 retry 補跑）或結束。
    回傳 False 代表使用者選擇結束。"""
    problems = llm.check_backend(args)
    if not problems:
        return True
    print("\n⚠️ AI 分析服務目前不能用：")
    for msg in problems:
        print(f"   - {msg}")
    print("   錄音與轉文字不受影響；AI 摘要與會議記錄會失敗，之後可用 retry 補跑（不用重錄、不重跑 Whisper）。")
    if args.non_interactive or not sys.stdin.isatty():
        return True
    try:
        ans = input("   Enter=先繼續錄音，q=結束（先去處理再回來）：").strip().lower()
    except (KeyboardInterrupt, EOFError):
        return False
    return ans != "q"


# ======================= 各模式 =======================
def mode_session(args, out: Path, live: bool):
    """live=True：1~7 全流程；live=False（batch）：錄音中不處理。"""
    if not preflight_llm(args):
        return
    prompts = load_prompts(output_lang(args), args.prompts)
    store = ChunkStore(out, effective_overlap(args), args.save_chunk_audio) if live else None
    an = Analyzer(args, out, prompts, store)
    audio_path = out / "audio.wav"

    mic = choose_mic(args)                                   # 1. 選擇麥克風
    check_mic(mic)

    engine, pipe = None, None
    if live:
        engine = asr.load_engine(asr_options(args))          # 先載入模型，錄音開始後才不會延遲
        pipe = LivePipeline(args, engine, prompts, an, out, store)
        pipe.start()

    if not args.non_interactive and sys.stdin.isatty():
        try:
            input("\n✅ 準備完成，按 Enter 開始錄音 ...")
        except (KeyboardInterrupt, EOFError):
            if pipe:
                pipe.close(cancel=True)
            return
    try:
        run_recorder(audio_path, args, mic, pipe.feed if pipe else None,
                     pipe.status if pipe else None)          # 2~4. 錄音 / 背景處理 / 停止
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
        an.write_notes_file()
        report_chunk_status(store, out)

    try:
        segments = transcribe_final(args, prompts, audio_path, engine, live_segments)   # 6
        if not segments:
            print("⚠️ 沒有辨識到任何內容。")
            return
        finish(args, out, segments, an, store)                                           # 7
    except KeyboardInterrupt:
        print(f"\n⏹️ 已中斷。原始音檔已保留：{audio_path}\n"
              f"   之後可重跑：python meeting.py process --audio \"{audio_path}\"")


def report_chunk_status(store: ChunkStore, out: Path):
    total, asr_done, sum_done = store.counts()
    if not total:
        return
    skipped = sum(1 for i in store.items.values() if i["transcription_status"] == "cancelled")
    note = f"，{skipped} 段因為停止後會重轉整場而略過" if skipped else ""
    print(f"📊 錄音中處理狀態：共 {total} 段，轉文字完成 {asr_done}，摘要完成 {sum_done}{note}")
    asr_bad, sum_bad = store.needs_retry()
    if asr_bad or sum_bad:
        print(store.table())
        print(f"   有段落沒處理完。補跑指令（不用重錄、不會重跑已成功的步驟）：\n"
              f"   python meeting.py retry --session \"{out}\"")


def mode_process(args, out: Path, src: Path):
    """對現成錄音檔做 6、7。"""
    if not preflight_llm(args):
        return
    prompts = load_prompts(output_lang(args), args.prompts)
    audio_path = out / f"audio{src.suffix}"
    shutil.copy(src, audio_path)
    an = Analyzer(args, out, prompts)
    segments = transcribe_final(args, prompts, audio_path, None, [])
    if not segments:
        print("⚠️ 沒有辨識到任何內容。")
        return
    finish(args, out, segments, an)


def load_chunk_audio(session: Path, it: dict):
    """讀某段的音訊：優先用區段音檔；沒有就從 audio.wav 依時間切出來。"""
    import soundfile as sf
    if it.get("audio_file") and (session / it["audio_file"]).is_file():
        data, _ = sf.read(str(session / it["audio_file"]), dtype="float32", always_2d=True)
        return data.mean(axis=1)
    full = session / "audio.wav"
    if not full.is_file():
        raise FileNotFoundError("找不到區段音檔，也找不到 audio.wav")
    data, _ = sf.read(str(full), start=int(it["start_sec"] * SR), stop=int(it["end_sec"] * SR),
                      dtype="float32", always_2d=True)
    return data.mean(axis=1)


def mode_retry(args):
    """補跑失敗的步驟。不重錄；已成功的轉文字與摘要不會重跑。"""
    if not args.session:
        raise SystemExit("retry 模式需要 --session 某場會議的資料夾（例如 meetings/20261218_1530）")
    session = Path(args.session)
    try:
        store = ChunkStore.load(session)
    except FileNotFoundError as e:
        if not args.retry_minutes:
            raise SystemExit(f"❌ {e}")
        store = None
    if not preflight_llm(args):
        return
    prompts = load_prompts(output_lang(args), args.prompts)
    an = Analyzer(args, session, prompts, store)

    if store:
        print("📋 目前狀態：\n" + store.table())
        asr_todo, _ = store.needs_retry()
        if asr_todo:
            print(f"\n🔁 重新轉文字（Whisper）：段落 {asr_todo}")
            engine = asr.load_engine(asr_options(args))
            try:
                for cid in asr_todo:
                    it = store.get(cid)
                    store.update(cid, transcription_status="running")
                    try:
                        new = engine.transcribe(load_chunk_audio(session, it), it["start_sec"],
                                                asr_prompt(args, prompts), on_segment=print_seg)
                    except Exception as e:
                        print(f"⚠️ 第 {cid} 段仍然失敗：{e}")
                        store.update(cid, transcription_status="failed", transcription_error=str(e))
                        continue
                    store.save_segments(cid, new, new)
                    store.update(cid, transcription_status="completed", transcription_error=None)
            finally:
                engine.close()
            rebuild_merged(store)  # 重新做重疊去重

        _, sum_todo = store.needs_retry()
        if sum_todo:
            print(f"\n🔁 重新產生 AI 重點摘要（只跑摘要）：段落 {sum_todo}")
            for cid in sum_todo:
                an.chunk_note(cid)
        an.write_notes_file()
        print("\n📋 補跑後狀態：\n" + store.table())
        if not (asr_todo or sum_todo):
            print("✅ 所有段落都已完成，沒有需要補跑的。")

    if args.retry_minutes:
        tj = session / "transcript.json"
        if not tj.is_file():
            raise SystemExit("❌ 找不到 transcript.json（整場文字稿還沒產生過）。請改用：python meeting.py process --audio ...")
        segments = json.loads(tj.read_text(encoding="utf-8"))
        print("\n🔁 重新產生會議記錄（不重跑 Whisper；成功的階段性總結會沿用）...")
        make_all_minutes(args, session, segments, an, store, cached_stages=an.load_stages())
        print(f"\n🎉 完成：{session.resolve()}")


# ======================= 參數 =======================
def build_parser():
    p = argparse.ArgumentParser(description="可設定的會議錄音/轉文字/摘要工具",
                                formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog=__doc__)
    p.add_argument("mode", choices=["devices", "record", "live", "batch", "process", "retry"])
    p.add_argument("--config", help="JSON 設定檔（可含註解；命令列參數優先）")
    p.add_argument("--audio", help="process 模式使用的錄音檔")
    p.add_argument("--session", help="retry 模式：某場會議的輸出資料夾")
    p.add_argument("--retry-minutes", action="store_true", help="retry 模式：也重新產生會議記錄（不重跑 Whisper）")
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
    g.add_argument("--chunk-min", type=float, default=5.0, help="live 模式：錄音中每幾分鐘切一段、轉一次文字（1/5/10...）")
    g.add_argument("--overlap-sec", type=float, default=2.0,
                   help="相鄰區段重疊的秒數（避免剛好在切點說話被截斷；整合時會去重）；0=不重疊")
    g.add_argument("--save-chunk-audio", action=argparse.BooleanOptionalAction, default=True,
                   help="是否另外存每段的音檔（chunks/ 資料夾，方便只補跑某一段）")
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
    g.add_argument("--llm-timeout", type=float, default=180,
                   help="AI 連續幾秒完全沒有回應就放棄這次請求（預設 180）。只要 AI 還在持續輸出就不會逾時；錄音不受影響")
    g.add_argument("--llm-context", type=int, default=None,
                   help="告訴程式模型的上下文長度（token），用來決定逐字稿能不能一次放入；預設：ollama 取 num-ctx，雲端 100000")
    g.add_argument("--minutes-backend", default=None, choices=["ollama", "claude", "openai"],
                   help="最終會議記錄改用另一個 backend（例如平常用本機，最後一次用 claude）")
    g.add_argument("--minutes-model", default=None, help="最終會議記錄使用的模型（搭配 --minutes-backend）")
    g.add_argument("--minutes-versions", default="both", choices=["both", "full", "topics"],
                   help="會議記錄版本：full=逐字稿版、topics=議題回查版、both=兩份都產生")
    g.add_argument("--max-topics", type=int, default=8, help="議題回查版最多整理幾個議題")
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

    if args.mode == "retry":
        mode_retry(args)
        return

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

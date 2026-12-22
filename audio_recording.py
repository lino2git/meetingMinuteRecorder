"""
錄音模組：選擇與測試麥克風、錄製整場音訊，並切出固定長度的區段。

主要功能：
  - 列出麥克風供選擇，開始前先做音量測試
  - 錄音同時寫入 audio.wav，live 模式每段交給後續處理

概念：
  - 錄音最優先：收音在獨立執行緒，只做「收音、寫檔、切段」，不呼叫 AI
  - 切段處理出錯只記錄下來，不會讓錄音停止
  - 相鄰區段保留幾秒重疊，避免切點的話被截斷
"""
import queue
import sys
import threading
import time
from pathlib import Path

import numpy as np

from common import SR, fmt_time
from thread_utils import set_current_thread_priority
from ui import clear_status, disable_quickedit, print, restore_console, show_status

# 決定要使用的麥克風（指定值、互動選擇或系統預設）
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


# 錄一小段確認麥克風有收到聲音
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


# 計算實際重疊秒數（不超過區段長度的三分之一）
def effective_overlap(args) -> float:
    """重疊秒數；不超過區段長度的 1/3。"""
    chunk_sec = max(10, int(args.chunk_min * 60))
    return max(0.0, min(float(args.overlap_sec), chunk_sec / 3))


# 錄音執行緒：收音、寫入 wav、切段
def recorder(out_wav, on_chunk, stop, chunk_sec, overlap_sec, mic, errors, clock, stats):
    """錄音執行緒。只做三件事：收音訊、寫入 wav、切段交給 on_chunk。
    刻意「不碰」任何可能被外部卡住的東西（不呼叫 AI、不印狀態列），而且 on_chunk 出任何錯都會被吞掉，
    所以不管 Whisper / Ollama / 螢幕輸出發生什麼事，錄音都不會停。"""
    import sounddevice as sd
    import soundfile as sf

    set_current_thread_priority("recording")  # 錄音執行緒優先權高於一般（Windows）
    audio_q: "queue.Queue" = queue.Queue()  # 不設上限：處理再慢，音訊只會暫存在記憶體，不會掉

    # 音訊裝置回呼：把收到的資料放進佇列
    def cb(indata, frames, time_info, status):
        if status:  # 例如 input overflow：系統來不及取走音訊
            stats["overflow"] += 1
        audio_q.put(indata.copy())

    ov = int(overlap_sec * SR)
    buf, n, idx, target = [], 0, 0, SR * chunk_sec
    prev_tail = np.zeros(0, dtype=np.int16)
    pos = 0  # 目前這段「新音訊」之前已經錄了幾個樣本

    # 把目前緩衝組成一個區段交出去，並保留重疊尾段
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


# 啟動錄音執行緒，主執行緒顯示狀態並等待 Ctrl+C
def run_recorder(out_wav, args, mic, on_chunk=None, status_extra=None):
    """主執行緒負責顯示狀態列；錄音在另一條執行緒。就算螢幕輸出卡住，也只有主執行緒受影響，錄音照常。"""
    chunk_sec = max(10, int(args.chunk_min * 60))
    stop = threading.Event()
    errors: list = []
    clock: dict = {}
    stats = {"overflow": 0, "chunk_errors": 0, "last_error": ""}
    done = threading.Event()  # 錄音執行緒真正收尾完成才會 set
    saved_console = disable_quickedit()
    rec_args = (out_wav, on_chunk, stop, chunk_sec, effective_overlap(args), mic, errors, clock, stats)

    # 執行錄音，結束時（含出錯）一定發出完成訊號
    def record_then_signal():
        try:
            recorder(*rec_args)
        finally:
            done.set()

    t = threading.Thread(target=record_then_signal, name="recorder")
    t.start()
    announced, last_tick, seen_over, seen_err = False, -1, 0, 0
    try:
        while not done.wait(0.25):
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
    # 不能只靠 t.join()：Ctrl+C 打斷 join 後，Python 3.12 以前可能誤判執行緒已結束
    while True:
        try:
            if done.wait(0.25):
                break
        except KeyboardInterrupt:
            print("⏳ 正在儲存最後一段錄音，請稍候...")
    clear_status()
    restore_console(saved_console)
    if errors:
        raise SystemExit(f"\n❌ 錄音失敗：{errors[0]}")


# 確認錄音檔已存好且有內容
def report_saved_audio(path: Path) -> bool:
    """5. 確認原始音檔已存檔。"""
    try:
        import soundfile as sf
        info = sf.info(str(path))
        print(f"\n💾 原始音檔已儲存：{path.resolve()}（{fmt_time(info.duration)}，{path.stat().st_size / 1e6:.1f} MB）")
        return info.frames > 0
    except Exception:
        return path.exists() and path.stat().st_size > 0

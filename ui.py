"""
主控台介面模組：訊息輸出、錄音狀態列與視窗標題。

概念：
  - 所有訊息都用本模組的 print，輸出前會先清掉狀態列，避免文字混在一起
  - 用鎖保護，多個執行緒可同時輸出
"""
import builtins
import os
import sys
import threading
import unicodedata

from common import fmt_time

_print_lock = threading.RLock()
_status_len = 0


# 計算文字在主控台的顯示寬度（中文算 2 格）
def display_width(value: str) -> int:
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in value)


# 不會干擾狀態列的 print
def print(*args, **kwargs):  # noqa: A001
    global _status_len
    with _print_lock:
        if _status_len:
            sys.stdout.write("\r" + " " * _status_len + "\r")
            _status_len = 0
        builtins.print(*args, **kwargs)


# 顯示一句帶時間的逐字稿
def print_segment(item) -> None:
    """Print one timestamped ASR segment through the status-safe console."""
    print(f"[{fmt_time(item['start'])}] {item['text']}")


# 設定 Windows 視窗標題
def set_title(text: str) -> None:
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleTitleW(text)
        except Exception:
            pass


# 更新錄音中狀態列
def show_status(elapsed: int, extra: str = "") -> None:
    global _status_len
    label = fmt_time(elapsed)
    set_title(f"錄音中 {label}")
    line = f"● 錄音中 {label}{extra}  (Ctrl+C 結束)"
    width = display_width(line)
    with _print_lock:
        builtins.print("\r" + line + " " * max(0, _status_len - width), end="", flush=True)
        _status_len = width


# 清除狀態列
def clear_status() -> None:
    global _status_len
    with _print_lock:
        if _status_len:
            sys.stdout.write("\r" + " " * _status_len + "\r")
            sys.stdout.flush()
            _status_len = 0


# 關閉 Windows 快速編輯模式，避免點一下視窗就暫停
def disable_quickedit():
    if os.name != "nt":
        return None
    try:
        import ctypes
        from ctypes import wintypes
        kernel = ctypes.windll.kernel32
        kernel.GetStdHandle.restype = wintypes.HANDLE
        handle = kernel.GetStdHandle(-10)
        mode = wintypes.DWORD()
        if not kernel.GetConsoleMode(handle, ctypes.byref(mode)):
            return None
        old = mode.value
        kernel.SetConsoleMode(handle, (old & ~0x0040) | 0x0080)
        return handle, old
    except Exception:
        return None


# 還原主控台原本設定
def restore_console(saved) -> None:
    if saved and os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleMode(saved[0], saved[1])
        except Exception:
            pass

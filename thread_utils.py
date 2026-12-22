"""
執行緒優先權模組（只在 Windows 生效）。

概念：
  - 錄音執行緒優先權較高，ASR / LLM 背景執行緒較低，忙碌時先保住收音
  - 設定失敗時忽略，不影響主流程
"""
import os

# Windows SetThreadPriority deltas: recording above normal, compute workers below normal.
THREAD_PRIORITIES = {"recording": 1, "background": -1}


# 設定錄音與背景工作的優先權數值
def configure_thread_priorities(*, recording=None, background=None) -> None:
    if recording is not None:
        THREAD_PRIORITIES["recording"] = int(recording)
    if background is not None:
        THREAD_PRIORITIES["background"] = int(background)


# 把目前執行緒套用指定角色的優先權
def set_current_thread_priority(role: str) -> None:
    if os.name != "nt":
        return
    try:
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.GetCurrentThread.restype = ctypes.c_void_p
        kernel.SetThreadPriority.argtypes = [ctypes.c_void_p, ctypes.c_int]
        kernel.SetThreadPriority(kernel.GetCurrentThread(), THREAD_PRIORITIES[role])
    except Exception:
        pass

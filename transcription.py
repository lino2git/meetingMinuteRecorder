"""
整場轉錄模組：錄音結束後（或處理現成音檔時）辨識完整音檔。

概念：
  - 整場重轉的上下文較完整，可用比錄音中更大的模型
  - 同一模型可直接沿用，不同模型則先釋放再載入
  - 關閉 final_pass 或重轉沒有結果時，改用錄音中的逐字稿
"""
import time
from pathlib import Path
import asr
from common import SR, fmt_time
from ui import print, print_segment

# 取得整場會議的最終逐字稿
def transcribe_final(args, prompts, audio_path: Path, live_engine, live_segments):
    """6. 把整場音檔轉成文字稿。若沒有要重轉（--no-final-pass），直接使用錄音中轉出的文字。"""
    if not args.final_pass and live_segments:
        if live_engine:
            live_engine.close()
        print("ℹ️ 使用錄音中轉出的文字稿（--no-final-pass）")
        return live_segments

    opts = asr.build_options(args, final=True)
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
        segs = engine.transcribe(audio, 0.0, asr.build_prompt(args, prompts),
                                 on_segment=print_segment, batch_size=args.batch_size)
    finally:
        engine.close()  # 轉完就釋放顯示卡記憶體，讓 Ollama 有空間載入模型
    cost = time.time() - t0
    print(f"✅ 轉文字完成：錄音 {fmt_time(duration)}，耗時 {fmt_time(cost)}（約 {duration / max(cost, 1):.1f} 倍速）")
    if not segs and live_segments:
        print("⚠️ 整場轉文字沒有內容，改用錄音中轉出的文字稿。")
        return live_segments
    return segs


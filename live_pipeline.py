"""
即時處理模組：錄音進行中，在背景轉文字並產生重點。

主要功能：
  - 接收錄音執行緒切出的區段
  - 依序轉文字、去除重疊、寫入即時逐字稿
  - 轉完的區段交給 AI 摘要

概念：
  - 生產者 / 消費者：錄音只把資料放進佇列，ASR 與 LLM 各用一條執行緒
  - 彼此不互相等待，任何一段失敗只標記該段
  - 停止錄音後若要整場重轉，可取消尚未處理的工作
"""
import queue
import threading
from pathlib import Path

import numpy as np
from chunks import ChunkStore, chunk_overlap_zone, merge_overlap
from common import detail_dir, segments_to_text
from asr import build_prompt
from thread_utils import set_current_thread_priority
from ui import print, print_segment

# 表示即時轉錄已被取消的例外
class Cancelled(Exception):
    """Signal that live transcription was cancelled by the meeting workflow."""

# 串接「切段 → 轉文字 → 摘要」的背景流水線
class LivePipeline:
    """錄音執行緒只把音訊放進佇列；轉文字、AI 摘要各在自己的執行緒，彼此不會互相等待，更不會卡住錄音。
    任何一段處理失敗，都只會把該段標成 failed 並印出警告，錄音照常進行；之後可用 retry 補跑。"""

    # 建立佇列與背景執行緒
    def __init__(self, args, engine, prompts, an: "Analyzer", out: Path, store: ChunkStore):
        self.args, self.engine, self.prompts, self.an, self.out, self.store = args, engine, prompts, an, out, store
        self.asr_q: "queue.Queue" = queue.Queue()
        self.llm_q: "queue.Queue" = queue.Queue()
        self.cancel = an.cancel  # 與 Analyzer 共用：一旦取消，進行中的 AI 請求也會立刻放棄
        self.segments: list = []  # 已去除重疊重複的整合逐字稿
        self.t_asr = threading.Thread(target=self._asr_loop, name="asr")
        self.t_llm = threading.Thread(target=self._llm_loop, name="llm")

    # 啟動 ASR 與 LLM 執行緒
    def start(self):
        self.t_asr.start()
        self.t_llm.start()

    # 接收錄音切出的區段並排入佇列
    def feed(self, idx: int, pcm, start_sec: float) -> None:
        self.store.register(idx, start_sec, pcm)  # 先登記（含區段音檔），之後才進佇列
        self.asr_q.put((idx + 1, pcm, start_sec))

    # 產生狀態列上的處理進度文字
    def status(self) -> str:
        total, asr_done, sum_done = self.store.counts()
        if not total:
            return ""
        return f"  (段落 {total} · 轉文字 {asr_done} · 摘要 {sum_done})"

    # 收尾或取消背景工作並等待結束
    def close(self, cancel: bool = False) -> None:
        """錄音結束後呼叫。cancel=True：放棄還沒處理的段落（因為接著要重轉整場）。"""
        if cancel:
            self.cancel.set()
        self.asr_q.put(None)
        self.t_asr.join()
        self.t_llm.join()

    # 每辨識出一句時顯示，並檢查是否取消
    def _on_seg(self, item):
        if self.cancel.is_set():
            raise Cancelled()
        print_segment(item)

    # ASR 執行緒：逐段轉文字並合併
    def _asr_loop(self):
        set_current_thread_priority("background")  # 背景處理優先權低於一般，讓位給錄音（Windows）
        tail = ""
        live_txt = detail_dir(self.out) / "live_transcript.txt"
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
                    new = self.engine.transcribe(audio, start, build_prompt(self.args, self.prompts, tail),
                                                 on_segment=self._on_seg)
                except Cancelled:
                    st.update(cid, transcription_status="cancelled", summary_status="cancelled")
                    continue
                except Exception as e:
                    print(f"⚠️ 第 {cid} 段轉文字失敗（錄音不受影響，之後可用 retry 補跑）：{e}")
                    st.update(cid, transcription_status="failed", transcription_error=str(e))
                    continue
                tail = "".join(s["text"] for s in new)[-100:]  # 前一段結尾，當作下一段的上下文提示
                ov_start, ov_end = chunk_overlap_zone(st, cid)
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

    # LLM 執行緒：逐段產生重點摘要
    def _llm_loop(self):
        set_current_thread_priority("background")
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


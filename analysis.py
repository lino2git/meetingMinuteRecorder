"""
會議分析模組：把逐字稿交給 LLM，產生「錄音中的區段重點」與「整場的階段摘要」。

主要功能：
  - live 模式每切出一段，就產生幾行重點，寫入 live_notes.md
  - 整場逐字稿完成後，每 stage_minutes 分鐘做一次階段摘要，存成 stages.json / stages.md

概念：
  - AI 失敗只標記該段為 failed，不影響錄音與轉文字，之後可用 retry 補跑
  - 連續 2 次逾時會啟動「斷路器」，暫停錄音中的摘要，避免每段都白等
  - 成功的階段摘要可沿用，retry 時不重跑
"""
import json
import threading
from pathlib import Path

from chunks import ChunkStore
import llm
from common import chunk_by_time, detail_dir, fmt_time, segments_to_text
from prompts import render
from ui import print

# 管理區段重點與階段摘要的分析器
class Analyzer:
    """負責錄音中每段的重點摘要、整場的階段性總結。backend=none 時全部略過。"""

    # 保存參數、提示詞與區段儲存物件，並初始化逾時與取消狀態
    def __init__(self, args, out: Path, prompts: dict, store: ChunkStore = None):
        self.args, self.out, self.P, self.store = args, detail_dir(out), prompts, store
        self.on = args.backend != "none"
        self.stages: list = []  # [(時段標籤, 內容, 是否成功)]
        self.notes_path = self.out / "live_notes.md"
        self.cancel = threading.Event()  # 被 set 時，進行中的 AI 請求會立刻放棄
        self._timeouts = 0               # 連續逾時次數
        self.breaker_open = False        # 連續逾時 2 次後暫停錄音中的摘要，避免後面每一段都白等

    # ----- 錄音中：每段重點 -----
    # 替指定區段產生重點摘要，並記錄成功、失敗或略過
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

    # 依區段順序重寫 live_notes.md，未完成的段落會註記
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
    # 依時間切分逐字稿，逐段產生階段摘要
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

    # 取出成功的階段摘要（時段標籤, 內容）供會議記錄使用
    def stage_pairs(self):
        return [(l, b) for l, b, ok in self.stages if ok]

    # 將階段摘要存成 JSON（程式用）與 Markdown（人看）
    def save_stages(self):
        (self.out / "stages.json").write_text(
            json.dumps([{"label": l, "body": b, "ok": ok} for l, b, ok in self.stages], ensure_ascii=False, indent=1),
            encoding="utf-8")
        (self.out / "stages.md").write_text(
            "".join(f"## 階段性總結 {l}\n{b}\n\n" for l, b, _ in self.stages), encoding="utf-8")

    # 讀回先前的階段摘要，供 retry 沿用
    def load_stages(self):
        p = self.out / "stages.json"
        if not p.is_file():
            return []
        return [(d["label"], d["body"], d["ok"]) for d in json.loads(p.read_text(encoding="utf-8"))]


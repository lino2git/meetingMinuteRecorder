#!/usr/bin/env python3
"""
錄音區段（chunk）的狀態管理與重疊去重。

每個區段在 chunks.json 裡有一筆紀錄，例如：
    {
      "chunk_id": 2, "start_time": "00:04:58", "end_time": "00:10:00",
      "audio_saved": true, "transcription_status": "completed", "summary_status": "failed", ...
    }
狀態值：pending / running / completed / failed / cancelled / skipped

每段的逐字稿、摘要各自存檔（chunks/chunk_002.segments.json、chunk_002.summary.md），
所以 AI 摘要失敗時，只要重跑摘要（python meeting.py retry --session 資料夾），
不用重新錄音，也不用重跑 Whisper。
"""
import json
import os
import threading
from difflib import SequenceMatcher
from pathlib import Path

from common import SR, fmt_time


class ChunkStore:
    def __init__(self, out, overlap_sec: float = 0.0, save_audio: bool = True):
        self.out = Path(out)
        self.dir = self.out / "chunks"
        self.path = self.out / "chunks.json"
        self.overlap_sec = overlap_sec
        self.save_audio = save_audio
        self.items: dict = {}
        self._lock = threading.RLock()

    # ---------- 讀寫 ----------
    @classmethod
    def load(cls, out):
        path = Path(out) / "chunks.json"
        if not path.is_file():
            raise FileNotFoundError(f"找不到 {path}（這個資料夾不是 live 模式錄的，或還沒切出任何區段）")
        data = json.loads(path.read_text(encoding="utf-8"))
        store = cls(out, data.get("overlap_sec", 0.0), data.get("save_audio", True))
        for it in data.get("chunks", []):
            store.items[it["chunk_id"]] = it
        return store

    def _save(self):
        data = {"version": 1, "overlap_sec": self.overlap_sec, "save_audio": self.save_audio,
                "chunks": [self.items[k] for k in sorted(self.items)]}
        text = json.dumps(data, ensure_ascii=False, indent=2)
        tmp = self.path.with_suffix(".json.tmp")
        try:
            tmp.write_text(text, encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:  # 例如 Windows 上檔案正被別的程式開著
            try:
                self.path.write_text(text, encoding="utf-8")
            except OSError:
                pass

    def ids(self):
        return sorted(self.items)

    def get(self, cid: int) -> dict:
        return self.items[cid]

    def update(self, cid: int, **fields):
        with self._lock:
            self.items[cid].update(fields)
            self._save()

    # ---------- 登記新區段 ----------
    def register(self, idx: int, start_sec: float, pcm) -> dict:
        """pcm：int16 一維陣列（含前一段的重疊部分）。回傳這段的紀錄。"""
        cid = idx + 1
        end_sec = start_sec + len(pcm) / SR
        it = {
            "chunk_id": cid,
            "start_time": fmt_time(start_sec), "end_time": fmt_time(end_sec),
            "start_sec": round(start_sec, 2), "end_sec": round(end_sec, 2),
            "audio_file": None, "audio_saved": False,
            "transcription_status": "pending", "summary_status": "pending",
            "segments_file": None, "summary_file": None,
            "transcription_error": None, "summary_error": None,
        }
        if self.save_audio:
            try:
                import soundfile as sf
                self.dir.mkdir(parents=True, exist_ok=True)
                name = f"chunks/chunk_{cid:03d}.wav"
                sf.write(str(self.out / name), pcm, SR, subtype="PCM_16")
                it["audio_file"], it["audio_saved"] = name, True
            except Exception as e:  # 存區段音檔失敗不影響錄音（完整錄音 audio.wav 仍在寫入）
                print(f"⚠️ 區段 {cid} 音檔存檔失敗：{e}")
        with self._lock:
            self.items[cid] = it
            self._save()
        return it

    # ---------- 逐字稿 / 摘要 ----------
    def save_segments(self, cid: int, raw: list, kept: list):
        """raw：Whisper 原始輸出；kept：扣掉與前一段重疊部分之後保留的句子。"""
        self.dir.mkdir(parents=True, exist_ok=True)
        name = f"chunks/chunk_{cid:03d}.segments.json"
        (self.out / name).write_text(json.dumps({"raw": raw, "kept": kept}, ensure_ascii=False), encoding="utf-8")
        self.update(cid, segments_file=name)

    def load_segments(self, cid: int):
        name = self.items.get(cid, {}).get("segments_file")
        if not name or not (self.out / name).is_file():
            return [], []
        data = json.loads((self.out / name).read_text(encoding="utf-8"))
        return data.get("raw", []), data.get("kept", [])

    def save_summary(self, cid: int, text: str):
        self.dir.mkdir(parents=True, exist_ok=True)
        name = f"chunks/chunk_{cid:03d}.summary.md"
        (self.out / name).write_text(text, encoding="utf-8")
        self.update(cid, summary_file=name)

    def load_summary(self, cid: int):
        name = self.items.get(cid, {}).get("summary_file")
        if name and (self.out / name).is_file():
            return (self.out / name).read_text(encoding="utf-8")
        return None

    def latest_summary_before(self, cid: int) -> str:
        for k in range(cid - 1, 0, -1):
            s = self.load_summary(k)
            if s:
                return s
        return "-"

    def notes(self):
        """[(時間標籤, 摘要)]：所有已完成的每段重點摘要。"""
        out = []
        for cid in self.ids():
            s = self.load_summary(cid)
            if s:
                it = self.items[cid]
                out.append((f"{it['start_time']}–{it['end_time']}", s))
        return out

    # ---------- 狀態 ----------
    def counts(self):
        total = len(self.items)
        asr_done = sum(1 for i in self.items.values() if i["transcription_status"] == "completed")
        sum_done = sum(1 for i in self.items.values() if i["summary_status"] == "completed")
        return total, asr_done, sum_done

    def table(self) -> str:
        lines = ["  段落  時間                  音檔  轉文字      摘要"]
        for cid in self.ids():
            i = self.items[cid]
            lines.append(f"  {cid:>3}   {i['start_time']}-{i['end_time']}  "
                         f"{'✓' if i['audio_saved'] else '-':<4}  {i['transcription_status']:<10}  {i['summary_status']}")
        return "\n".join(lines)

    def needs_retry(self):
        bad = ("failed", "pending", "running")
        asr = [c for c in self.ids() if self.items[c]["transcription_status"] in bad]
        summ = [c for c in self.ids() if self.items[c]["transcription_status"] == "completed"
                and self.items[c]["summary_status"] in bad]
        return asr, summ


# ======================= 重疊去重 =======================
def contained(text: str, ref: str, thresh: float = 0.6) -> bool:
    """text 的大部分內容是否已經出現在 ref 裡。"""
    if not text.strip():
        return True
    if not ref:
        return False
    m = SequenceMatcher(None, text, ref, autojunk=False).find_longest_match(0, len(text), 0, len(ref))
    return m.size >= thresh * len(text)


def trim_text_overlap(prev: str, new: str, min_len: int = 2, max_len: int = 40) -> str:
    """若 prev 的結尾與 new 的開頭相同（重疊錄到的同一句話），把 new 重複的開頭砍掉。"""
    prev, new = prev.strip(), new.strip()
    for k in range(min(len(prev), len(new), max_len), min_len - 1, -1):
        if prev[-k:] == new[:k]:
            return new[k:].lstrip()
    return new


def merge_overlap(prev_all: list, new: list, ov_start: float, ov_end: float, tol: float = 0.5):
    """把新一段（時間為絕對秒數）接到已累積的逐字稿後面，並去掉重疊區重複的句子。
    重疊區 [ov_start, ov_end] 是前一段尾巴與這一段開頭錄到的同一段聲音。
    做法：(1) 完全落在重疊區、且內容已出現在前一段結尾的句子 → 丟掉；
          (2) 開頭跨在重疊區的句子 → 砍掉與前一句結尾重複的文字。
    這是盡力而為：兩次辨識的用字可能不同，偶爾仍會留下少量重複。
    回傳 (kept, merged_all)。"""
    kept = list(new)
    if prev_all and ov_end > ov_start:
        tail = [s for s in prev_all if s["end"] > ov_start - 1.0]
        tail_text = "".join(s["text"] for s in tail)
        kept = [s for s in new
                if not (s["start"] >= ov_start - tol and s["end"] <= ov_end + tol
                        and contained(s["text"], tail_text))]
        if kept and kept[0]["start"] < ov_end + tol:
            trimmed = trim_text_overlap(prev_all[-1]["text"], kept[0]["text"])
            if trimmed != kept[0]["text"].strip():
                if trimmed:
                    kept[0] = {**kept[0], "text": trimmed}
                else:
                    kept.pop(0)
    return kept, prev_all + kept


def chunk_overlap_zone(store: "ChunkStore", cid: int):
    """第 cid 段與前一段的重疊區間（秒）；第一段沒有。"""
    if cid <= 1:
        return 0.0, 0.0
    start = store.get(cid)["start_sec"]
    prev = store.items.get(cid - 1)
    end = prev["end_sec"] if prev else start + store.overlap_sec
    return start, end


def rebuild_merged(store: "ChunkStore") -> list:
    """依序用各段的 Whisper 原始輸出重算去重結果（補跑某一段轉文字之後需要），回傳整合後的逐字稿。"""
    merged = []
    for cid in store.ids():
        if store.get(cid)["transcription_status"] != "completed":
            continue
        raw, _ = store.load_segments(cid)
        ov_start, ov_end = chunk_overlap_zone(store, cid)
        kept, merged = merge_overlap(merged, raw, ov_start, ov_end)
        store.save_segments(cid, raw, kept)
    return merged

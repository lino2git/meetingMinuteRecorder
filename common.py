#!/usr/bin/env python3
"""
共用小工具：時間格式、逐字稿文字化、依時間分段、token 估算。

概念：
  - 只放不依賴其他專案模組的純函式，任何模組都可安全使用
  - 逐字稿統一格式為「句子清單」：{"start": 秒, "end": 秒, "text": 文字}
"""

from pathlib import Path

SR = 16000


# 回傳放中間檔的資料夾；舊版會議資料夾（檔案都在最外層）沿用原位置
def detail_dir(out) -> Path:
    out = Path(out)
    if any((out / n).is_file() for n in ("chunks.json", "transcript.json")):
        return out
    d = out / "detail"
    if out.is_dir():
        d.mkdir(exist_ok=True)
    return d


# 秒數轉成 時:分:秒
def fmt_time(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


# 句子清單轉成帶時間標籤的逐字稿文字
def segments_to_text(segments) -> str:
    return "\n".join(f"[{fmt_time(s['start'])}] {s['text']}" for s in segments)


# 依固定時間長度把句子分組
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


# 粗估文字的 token 數
def estimate_tokens(text: str) -> int:
    """粗估 token 數（偏保守）：中日韓字約 1 字 1 token，其他字元約 3 字 1 token。"""
    cjk = sum(1 for c in text if ord(c) >= 0x2E80)
    return int(cjk + (len(text) - cjk) / 3) + 1

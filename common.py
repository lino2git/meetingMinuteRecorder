#!/usr/bin/env python3
"""共用的小工具（時間格式、逐字稿文字化、切時段、token 估算）。"""

SR = 16000


def fmt_time(sec: float) -> str:
    sec = int(sec)
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def segments_to_text(segments) -> str:
    return "\n".join(f"[{fmt_time(s['start'])}] {s['text']}" for s in segments)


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


def estimate_tokens(text: str) -> int:
    """粗估 token 數（偏保守）：中日韓字約 1 字 1 token，其他字元約 3 字 1 token。"""
    cjk = sum(1 for c in text if ord(c) >= 0x2E80)
    return int(cjk + (len(text) - cjk) / 3) + 1

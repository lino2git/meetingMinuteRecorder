#!/usr/bin/env python3
"""
會議記錄產生模組：產生兩種版本，方便互相對照。

版本 1「逐字稿版」（minutes_transcript）
  整場逐字稿一次輸入；放不進模型上下文時，改為「分段摘要 → 逐層壓縮 → 整合」。

版本 2「議題回查版」（minutes_topics）
  1) 由各階段摘要建立議題清單與重要性
  2) 依時間範圍與關鍵字，回頭從逐字稿找出相關片段
  3) 逐議題整理討論、決議、待辦與未解問題
  4) 整合成會議記錄

概念：
  - 用上下文預算控制每次輸入長度，小模型也能處理長會議
  - 回查原文可補回分段摘要漏掉的細節
  - 一個版本失敗不影響另一個版本
"""
import re
from pathlib import Path

import llm
from common import detail_dir, estimate_tokens, fmt_time, segments_to_text
from prompts import render
from pdf_output import make_pdf
from ui import print

TIME_RE = re.compile(r"(\d{1,2}:\d{2}(?::\d{2})?)\s*[-–—~～到至]+\s*(\d{1,2}:\d{2}(?::\d{2})?)")
RESERVE = 700  # 預留給提示詞本身與輸出的 token


# 計算單次呼叫可放入的輸入 token 數
def input_budget(a) -> int:
    """單次呼叫可以放多少 token 的輸入（取上下文長度的 60%，其餘留給提示詞與模型輸出）。"""
    return int(llm.context_tokens(a) * 0.6)


# ======================= 分層壓縮 =======================
# 摘要太長時分組壓縮，直到放得進一次呼叫
def reduce_blocks(blocks, P, margs, budget: int, log=print):
    """blocks 合起來超過預算時，分組壓縮，直到放得進一次呼叫。"""
    limit = max(500, budget - RESERVE)
    rounds = 0
    while estimate_tokens("\n\n".join(blocks)) > limit and len(blocks) > 1 and rounds < 4:
        groups, cur, cur_t = [], [], 0
        for b in blocks:
            if estimate_tokens(b) > limit:
                b = b[:limit]  # 單一區塊就太長：截斷（極端情況）
            t = estimate_tokens(b)
            if cur and cur_t + t > limit:
                groups.append(cur)
                cur, cur_t = [], 0
            cur.append(b)
            cur_t += t
        if cur:
            groups.append(cur)
        if len(groups) >= len(blocks):
            break
        log(f"   ↳ 摘要太長，分成 {len(groups)} 組先壓縮（第 {rounds + 1} 輪）...")
        new_blocks = []
        for g in groups:
            joined = "\n\n".join(g)
            if len(g) == 1:
                new_blocks.append(joined)
                continue
            try:
                new_blocks.append(llm.ask_llm(render(P["condense"], text=joined, lines=12), margs, label="壓縮摘要"))
            except Exception as e:
                log(f"⚠️ 壓縮失敗，改用截斷：{e}")
                new_blocks.append(joined[:limit])
        blocks = new_blocks
        rounds += 1
    return blocks


# 超過預算時截斷文字
def _fit(text: str, budget: int) -> str:
    limit = max(500, budget - RESERVE)
    return text if estimate_tokens(text) <= limit else text[:limit]


# ======================= 版本 1：逐字稿版 =======================
# 產生逐字稿版會議記錄
def minutes_full(args, P, segments, stages, log=print):
    margs = llm.minutes_args(args)
    budget = input_budget(margs)
    transcript = segments_to_text(segments)
    try:
        if estimate_tokens(transcript) + RESERVE <= budget:
            log("📋 [版本1 逐字稿版] 逐字稿放得進模型上下文，一次輸入產生會議記錄...")
            text = llm.ask_llm(render(P["minutes_direct"], text=transcript), margs, label="會議記錄（逐字稿版）")
            return {"stem": "minutes_transcript", "label": "會議記錄（逐字稿版）",
                    "note": "產生方式：整場逐字稿一次輸入", "text": text, "extra": [], "files": {}}
        if not stages:
            log("⚠️ [版本1] 逐字稿太長，而且沒有階段摘要可用，略過。")
            return None
        log("📋 [版本1 逐字稿版] 逐字稿超過模型上下文，改用分段摘要→逐層壓縮→整合...")
        blocks = reduce_blocks([f"### {l}\n{b}" for l, b in stages], P, margs, budget, log)
        text = llm.ask_llm(render(P["minutes"], text=_fit("\n\n".join(blocks), budget)), margs, label="會議記錄（逐字稿版・整合）")
        return {"stem": "minutes_transcript", "label": "會議記錄（逐字稿版）",
                "note": "產生方式：逐字稿超過模型上下文，已自動改用分段摘要後整合",
                "text": text, "extra": [("階段性摘要", "")] + list(stages), "files": {}}
    except Exception as e:
        log(f"⚠️ [版本1] 會議記錄產生失敗：{e}")
        return None


# ======================= 版本 2：議題回查版 =======================
# 把重要性文字轉成排序值
def _importance(s: str) -> int:
    s = s.lower()
    if "高" in s or "high" in s:
        return 0
    if "低" in s or "low" in s:
        return 2
    return 1


# 解析 AI 輸出的議題清單
def parse_topics(raw: str) -> list:
    """解析 AI 輸出的議題清單（一行一個，欄位用｜或 | 分隔）。小模型比較容易遵守這種格式，比 JSON 穩定。"""
    topics = []
    for line in raw.splitlines():
        line = re.sub(r"^\s*(?:[-*•]|\d+[.)、]|#+)\s*", "", line).strip().strip("*")
        if "｜" not in line and "|" not in line:
            continue
        parts = [p.strip() for p in re.split(r"[｜|]", line)]
        name = parts[0].strip("*「」\"' ")
        if len(parts) < 2 or not name or name.lower() in ("議題名稱", "topic name", "topic"):
            continue
        keywords = [k.strip() for k in re.split(r"[,，、;；/]", parts[2])] if len(parts) > 2 else []
        keywords = [k for k in keywords if len(k) >= 2]
        time_text = " ".join(parts[3:]) if len(parts) > 3 else line
        topics.append({"name": name, "rank": _importance(parts[1]), "keywords": keywords, "time_text": time_text})
    return topics


# 時間字串轉成秒數
def _to_sec(t: str) -> float:
    nums = [int(x) for x in t.split(":")]
    return nums[0] * 3600 + nums[1] * 60 + nums[2] if len(nums) == 3 else nums[0] * 60 + nums[1]  # 兩段視為 分:秒


# 依時間範圍與關鍵字回查相關逐字稿
def retrieve_segments(segments, topic: dict, max_chars: int, pad: float = 60.0):
    """回頭從逐字稿找出和議題相關的句子：落在 AI 標的時間範圍內（前後各多抓 pad 秒），或含有關鍵字。
    超過字數上限時，依相關程度挑分數高的。回傳 (文字, 資訊)。"""
    ranges = [(_to_sec(a), _to_sec(b)) for a, b in TIME_RE.findall(topic["time_text"])]
    ranges = [(a, b) for a, b in ranges if b >= a]
    kws = [k.lower() for k in topic["keywords"]]
    scores = [0.0] * len(segments)
    for i, s in enumerate(segments):
        if any(s["end"] >= a - pad and s["start"] <= b + pad for a, b in ranges):
            scores[i] += 1.0
        hits = sum(1 for k in kws if k in s["text"].lower())
        if hits:
            scores[i] += 1.5 * hits
            for j in (i - 1, i + 1):  # 關鍵字所在句子的前後句也帶進來，保留上下文
                if 0 <= j < len(segments):
                    scores[j] += 0.5
    chosen = [i for i, sc in enumerate(scores) if sc > 0]
    if not chosen:
        return "", {"segments": 0, "ranges": ranges}
    total, picked = 0, []
    for i in sorted(chosen, key=lambda i: -scores[i]):
        n = len(segments[i]["text"]) + 12
        if total + n <= max_chars:
            picked.append(i)
            total += n
    picked.sort()
    sel = [segments[i] for i in picked]
    return segments_to_text(sel), {"segments": len(sel), "ranges": ranges,
                                   "span": f"{fmt_time(sel[0]['start'])}-{fmt_time(sel[-1]['end'])}" if sel else ""}


# 產生議題回查版會議記錄
def minutes_topics(args, P, segments, stages, notes, log=print):
    margs = llm.minutes_args(args)
    budget = input_budget(margs)
    try:
        stage_block = "\n\n".join(f"### {l}\n{b}" for l, b in stages)
        note_block = "\n\n".join(f"### {l}\n{b}" for l, b in notes)
        if not stage_block and not note_block:
            log("⚠️ [版本2] 沒有任何摘要可以建立議題清單，略過。")
            return None
        summaries = "## 各時段摘要（由整場逐字稿產生）\n" + stage_block if stage_block else ""
        if note_block and estimate_tokens(summaries + note_block) + RESERVE <= budget:
            summaries += "\n\n## 錄音中每 N 分鐘的重點摘要\n" + note_block  # 放得下才一起給，放不下就只用階段摘要
        summaries = _fit(summaries or note_block, budget)

        log("📋 [版本2 議題回查版] 步驟 1/3：建立議題清單...")
        raw = llm.ask_llm(render(P["topics_extract"], text=summaries, max_topics=args.max_topics), margs, label="議題清單")
        topics = parse_topics(raw)
        if not topics:
            log("⚠️ [版本2] 模型沒有輸出可解析的議題清單，略過（可換較大的模型，或用 --minutes-backend 指定）。")
            return None
        main = sorted((t for t in topics if t["rank"] < 2), key=lambda t: t["rank"])[:args.max_topics] or topics[:args.max_topics]
        other = [t["name"] for t in topics if t not in main]

        max_chars = max(1200, budget - RESERVE)
        details, audit = [], ["# 議題清單與回查範圍\n"]
        for n, t in enumerate(main, 1):
            excerpt, info = retrieve_segments(segments, t, max_chars)
            imp = ("高", "中", "低")[t["rank"]]
            audit.append(f"## {t['name']}（重要性：{imp}）\n- 關鍵字：{', '.join(t['keywords']) or '（無）'}\n"
                         f"- AI 標示的時間範圍：{t['time_text']}\n- 回查到的逐字稿：{info['segments']} 句 {info.get('span', '')}\n")
            if not excerpt:
                log(f"   ⚠️ 議題「{t['name']}」找不到對應的逐字稿片段，改列為次要議題。")
                other.append(f"{t['name']}（找不到對應逐字稿）")
                continue
            log(f"📋 [版本2] 步驟 2/3：回查並整理議題 {n}/{len(main)}「{t['name']}」（{info['segments']} 句逐字稿）...")
            try:
                body = llm.ask_llm(render(P["topic_detail"], topic=t["name"], text=excerpt), margs, label=f"議題「{t['name']}」")
            except Exception as e:
                log(f"   ⚠️ 議題「{t['name']}」整理失敗：{e}")
                other.append(f"{t['name']}（整理失敗）")
                continue
            details.append((t["name"], body))
        if not details:
            log("⚠️ [版本2] 沒有任何議題整理成功，略過。")
            return None

        log("📋 [版本2] 步驟 3/3：整合成會議記錄...")
        cap = max(300, (budget - RESERVE) // len(details))  # 每個議題整理最多佔的字數（保守以字元計）
        combined = "\n\n".join(f"### {name}\n{body[:cap]}" for name, body in details)
        text = llm.ask_llm(render(P["minutes_topics"], text=combined, other="、".join(other) or "無"), margs, label="會議記錄（議題回查版）")
        return {"stem": "minutes_topics", "label": "會議記錄（議題回查版）",
                "note": "產生方式：依各階段摘要建立議題清單，再回頭對照逐字稿逐議題整理",
                "text": text, "extra": [("各議題整理（已回頭對照逐字稿）", "")] + details,
                "files": {"topics.md": "\n".join(audit)}}
    except Exception as e:
        log(f"⚠️ [版本2] 會議記錄產生失敗：{e}")
        return None


# 依設定產生一種或兩種版本
def generate(args, P, segments, stages, notes, log=print) -> list:
    """依 --minutes-versions（both/full/topics）產生會議記錄，回傳成功的結果清單。"""
    results = []
    v = args.minutes_versions
    if v in ("both", "full"):
        r = minutes_full(args, P, segments, stages, log)
        if r:
            results.append(r)
    if v in ("both", "topics"):
        r = minutes_topics(args, P, segments, stages, notes, log)
        if r:
            results.append(r)
    return results


# 做階段摘要、產生會議記錄並寫出檔案
def make_all_minutes(args, out: Path, segments, analyzer, store, cached_stages=None):
    """Create stage summaries, meeting-minute Markdown/PDF files, and topic audit files."""
    analyzer.summarize_stages(segments, cached=cached_stages)
    notes = store.notes() if store else []
    results = generate(args, analyzer.P, segments, analyzer.stage_pairs(), notes, log=print)
    if not results:
        print("⚠️ 沒有產生任何會議記錄。若是 AI 出錯，可用 retry --retry-minutes 重試（不會重跑 Whisper）。")
    for result in results:
        (detail_dir(out) / f"{result['stem']}.md").write_text(
            f"> {result['note']}\n\n{result['text']}\n", encoding="utf-8")
        sections = [("產生方式", result["note"]), ("", result["text"])] + result["extra"]
        make_pdf(out / f"{result['stem']}.pdf", f"{args.title} - {result['label']}", sections)
        for name, content in result["files"].items():
            (detail_dir(out) / name).write_text(content, encoding="utf-8")
    return results

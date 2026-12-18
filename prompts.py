#!/usr/bin/env python3
"""
提示詞模組：meeting.py 所有給 AI 的提示詞都放在這裡。

每一組提示詞（prompt set）依「輸出語言」分成 zh / en，每個語言有 4 個欄位：
    asr_hint   給語音辨識的引導文字（Whisper 的 initial_prompt；不支援的引擎會忽略）
    note       錄音中，每 N 分鐘的「重點摘要」        可用變數：{prev} 前一段重點、{text} 本段逐字稿
    stage      整場轉完後，每個時段的階段性總結       可用變數：{text}
    minutes    把所有階段總結整合成正式會議記錄       可用變數：{text}

換提示詞的三種方式：
    1. 直接改下面的 PROMPT_SETS["default"]
    2. 在 PROMPT_SETS 新增一組，例如 PROMPT_SETS["weekly"]，執行時加 --prompts weekly
    3. 不動程式，寫一個 JSON 檔，執行時加 --prompts my_prompts.json
       JSON 只需要寫想覆蓋的欄位，其餘沿用 default：
           {"zh": {"minutes": "你是秘書……\n{text}"}}
"""
import json
from pathlib import Path

REQUIRED_KEYS = ("asr_hint", "note", "stage", "minutes")

PROMPT_SETS = {
    "default": {
        "zh": {
            "asr_hint": "以下是繁體中文的會議記錄，內容夾雜台語與 English 專有名詞。",
            "note": """你是會議記錄員。以下是會議剛結束的一段逐字稿（語音辨識產生，可能有錯字，
台語部分常誤轉，不確定處標註「(待確認)」）。請用繁體中文（不得使用簡體字），不超過 3 行：
- 這段在討論什麼
- 決議、待辦或問題：逐字稿沒有明確提到的，一律寫「無」，不要推測或編造

前一段的重點（供接續上下文）：{prev}

本段逐字稿：
{text}
""",
            "stage": """你是專業的會議記錄員。以下是會議其中一個時段的逐字稿
（語音辨識產生，可能有錯字，台語部分常被誤轉，請依上下文合理推測，不確定處標註「(待確認)」）。
請用繁體中文整理：
1. 本時段討論的主題
2. 重點內容（條列）
3. 已達成的共識或決議
4. 尚未解決的問題

規則：
- 必須使用繁體中文，不得使用簡體字。
- 逐字稿沒有明確提到的決議與待辦，一律寫「無」，不要推測或編造。

逐字稿：
{text}
""",
            "minutes": """你是專業的會議記錄員。以下是一場會議各階段的摘要，請整合成正式會議記錄（繁體中文），格式：
# 會議記錄
## 會議概述
## 討論事項（依主題整理）
## 決議事項
## 待辦事項（負責人 / 期限；逐字稿未提及則寫「未指定」）
## 待釐清事項

規則：
- 必須使用繁體中文，不得使用簡體字。
- 不要編造逐字稿沒有的內容；「決議事項」與「待辦事項」只寫摘要中明確提到的，沒有就寫「無」。

各階段摘要：
{text}
""",
        },
        "en": {
            "asr_hint": "The following is a transcript of a business meeting in English.",
            "note": """You are a meeting note-taker. Below is the latest transcript segment (from speech
recognition; it may contain errors, so mark uncertain parts with "(unverified)").
In English, at most 3 lines:
- What this segment discussed
- Any decisions, action items or open questions (write "none" if there are none)

Notes on the previous segment (for context): {prev}

Transcript:
{text}
""",
            "stage": """You are a professional meeting note-taker. Below is the transcript of one part of a meeting
(from speech recognition; it may contain errors, so infer from context and mark uncertain parts "(unverified)").
Write in English:
1. Topics discussed in this part
2. Key points (bullets)
3. Agreements or decisions reached
4. Unresolved questions

Transcript:
{text}
""",
            "minutes": """You are a professional meeting note-taker. Below are summaries of each stage of a meeting.
Combine them into formal meeting minutes in English, using this format:
# Meeting Minutes
## Overview
## Discussion (organized by topic)
## Decisions
## Action Items (owner / due date; write "unassigned" if not mentioned)
## Open Questions

Do not invent anything that is not in the material.

Stage summaries:
{text}
""",
        },
    },
}


def load_prompts(lang: str, source: str = "default") -> dict:
    """回傳指定語言的提示詞 dict。source：內建組名，或 JSON 檔路徑（缺的欄位沿用 default）。"""
    default = PROMPT_SETS["default"]
    result = dict(default.get(lang) or default["zh"])
    if source and source != "default":
        if source in PROMPT_SETS:
            custom = PROMPT_SETS[source]
        else:
            path = Path(source)
            if not path.is_file():
                raise SystemExit(f"❌ 找不到提示詞組或檔案：{source}（內建組：{', '.join(PROMPT_SETS)}）")
            custom = json.loads(path.read_text(encoding="utf-8"))
        result.update(custom.get(lang) or {})
    missing = [k for k in REQUIRED_KEYS if not result.get(k) and k != "asr_hint"]
    if missing:
        raise SystemExit(f"❌ 提示詞缺少欄位：{', '.join(missing)}")
    result.setdefault("asr_hint", "")
    return result


def render(template: str, **values) -> str:
    """把 {text}、{prev} 換成內容。用 replace 而不是 str.format，
    所以自訂提示詞裡出現其他大括號（例如 JSON 範例）也不會出錯。"""
    for k, v in values.items():
        template = template.replace("{" + k + "}", str(v))
    return template

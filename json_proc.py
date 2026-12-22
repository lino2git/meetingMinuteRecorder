"""
JSONC 讀取模組：讓設定檔可以寫註解。

概念：
  - 先移除 // 與 /* */ 註解，再用標準 json 解析
  - 逐字掃描並辨識字串，因此字串內的 //（例如網址）會保留
  - 結尾多餘逗號仍視為錯誤
"""
import json
from pathlib import Path


# 把自由欄位的值（物件或 JSON 字串）轉成字典
def json_object(value) -> dict:
    if isinstance(value, str):
        value = json.loads(value)
    if not isinstance(value, dict):
        raise ValueError("必須是 JSON 物件，例如 {\"temperature\": 0}")
    return value


# 讀取含註解的 JSON 檔並回傳內容
def load_jsonc(path) -> dict:
    text = Path(path).read_text(encoding="utf-8-sig")
    out, i, n, in_string, escaped = [], 0, len(text), False, False
    while i < n:
        char = text[i]
        if in_string:
            out.append(char)
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
        elif char == '"':
            in_string = True
            out.append(char)
        elif char == "/" and text[i:i + 2] == "//":
            while i < n and text[i] != "\n":
                i += 1
            continue
        elif char == "/" and text[i:i + 2] == "/*":
            end = text.find("*/", i + 2)
            if end == -1:
                raise ValueError(f"Unclosed block comment in {path}")
            i = end + 2
            continue
        else:
            out.append(char)
        i += 1
    # json.loads deliberately rejects trailing commas.
    return json.loads("".join(out))

"""
設定整合模組：讀取設定檔，檢查後設為命令列參數的預設值。

主要功能：
  - 合併主設定檔與 ASR / LLM 子設定檔
  - 相容舊欄位名稱
  - 檢查型別與可用值，寫錯就在啟動時停止

概念：
  - 優先順序：程式預設 < 子設定檔 < 主設定檔 < 命令列參數
  - 合法欄位以 meeting.py 的 argparse 定義為準，新增參數只需改該處
"""
import argparse
from pathlib import Path

from json_proc import load_jsonc

LEGACY_KEYS = {"whisper_model": "asr_model", "whisper_prompt": "asr_prompt"}


# 檢查單一設定值並轉成正確型別
def check_value(action, key, value):
    """檢查設定檔的值並轉成正確型別（argparse 的 set_defaults 不會檢查）。"""
    # 以一致的格式回報設定錯誤並結束
    def fail(msg):
        raise SystemExit(f"❌ 設定檔欄位 {key}={value!r} 不正確：{msg}")

    if value is None:
        if action.default not in (None, ""):
            fail("不可為 null（不想指定就刪掉這一行）")
        return value
    if action.nargs == 0:  # 開關型參數
        if not isinstance(value, bool):
            fail("必須是 true 或 false（不要加引號）")
        return value
    if action.type:
        if isinstance(value, bool) or (action.type is int and isinstance(value, float) and not value.is_integer()):
            fail(f"型別應為 {action.type.__name__}")
        try:
            value = action.type(value)
        except (TypeError, ValueError):
            fail(f"型別應為 {action.type.__name__}")
    if action.choices and value not in action.choices:
        fail(f"可用值：{', '.join(map(str, action.choices))}")
    return value


# 合併所有設定檔並套用為參數預設值
def apply_config_defaults(parser, config_path, log=print) -> dict:
    """讀取主設定與子設定，將合併後的合法欄位設為 argparse 預設值。"""
    config_path = Path(config_path)
    config_dir = config_path.resolve().parent
    main_config = load_jsonc(config_path)
    merged = {}

    for key in ("asr_config", "llm_config"):
        sidecar = main_config.get(key)
        if not sidecar:
            continue
        sidecar_path = Path(sidecar)
        if not sidecar_path.is_absolute():
            sidecar_path = config_dir / sidecar_path
        merged.update(load_jsonc(sidecar_path))

    # 主設定檔可覆蓋子設定；舊版單檔設定也因此維持相容。
    merged.update({k: v for k, v in main_config.items() if k not in ("asr_config", "llm_config")})
    merged = {LEGACY_KEYS.get(key, key): value for key, value in merged.items()}

    actions = {a.dest: a for a in parser._actions if not isinstance(a, argparse._HelpAction)}
    valid = set(actions) - {"mode"}
    for key in merged:
        if key not in valid:
            log(f"⚠️ 設定檔中未知的欄位已忽略：{key}")
    defaults = {key: check_value(actions[key], key, value) for key, value in merged.items() if key in valid}
    parser.set_defaults(**defaults)
    return defaults

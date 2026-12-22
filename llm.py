#!/usr/bin/env python3
"""

LLM 呼叫模組：其他模組一律透過 llm.ask_llm() 呼叫 AI。

主要功能：
  - 內建 ollama / claude / openai 三種後端
  - 開始前檢查服務是否可用、提供上下文長度
  - 組出最終會議記錄專用的設定

概念：
  - 以「註冊表」管理後端，換 AI 服務不必改其他模組
  - Ollama 以背景執行緒串流接收：持續吐字就不逾時，完全沒資料超過 --llm-timeout 才放棄，且可取消

新增後端（另寫 my_llm.py，執行時加 --llm-plugin my_llm.py --backend my-llm）：

    from llm import LLMBackend, register_llm

    @register_llm("my-llm")
    class MyLLM(LLMBackend):
        default_model = "模型名稱"
        def generate(self, prompt, args, model, cancel=None, label=""):
            return "模型回覆的文字"
        def check(self, args, model):           # 可省略；回傳問題說明，正常回 None
            return None
        def context_tokens(self, args):         # 可省略；預設 100000
            return 32000

"""
import argparse
import builtins
import importlib.util
import json
import os
import threading
import time
from pathlib import Path

log = builtins.print      # meeting.py 會換成「會避開錄音狀態列」的 print
PROGRESS_SEC = 10.0       # 每隔幾秒印一次處理進度（可用 --llm-progress-sec 覆蓋）


# AI 長時間沒有回應的例外
class LLMTimeout(RuntimeError):
    """AI 在設定的秒數內完全沒有回應。"""


# 呼叫被外部取消的例外
class LLMCancelled(RuntimeError):
    """呼叫被外部取消（例如已停止錄音，不需要再等）。"""


# 取出自由欄位 llm_options
def _options(args) -> dict:
    return dict(getattr(args, "llm_options", None) or {})


# 取得逾時秒數
def _timeout(args) -> float:
    return float(getattr(args, "llm_timeout", None) or 180)


# 中止進行中的 Ollama 連線
def _abort(box: dict) -> None:
    box["abort"] = True
    r = box.get("resp")
    if r is not None:
        try:
            r.close()
        except Exception:
            pass


# 以串流呼叫 Ollama，並監看逾時與取消
def _ollama(prompt: str, args, model: str, cancel, label: str) -> str:
    import requests
    base = (args.base_url or "http://localhost:11434").rstrip("/")
    timeout = _timeout(args)
    what = f"：{label}" if label else ""
    log(f"🤖 Ollama 處理中{what}（模型 {model}；連續 {timeout:.0f} 秒沒有回應就放棄）")

    box = {"last": time.time(), "resp": None, "text": None, "err": None, "abort": False, "chars": 0}
    done = threading.Event()

    # 背景執行緒：送出請求並收集串流回應
    def worker():
        try:
            r = requests.post(
                f"{base}/api/generate",
                json={"model": model, "prompt": prompt, "stream": True,
                      "options": {"num_ctx": args.num_ctx, **_options(args)}},
                stream=True, timeout=(10, timeout + 30),  # 真正的逾時判斷在下面的看守迴圈；這裡只是保險
            )
            box["resp"] = r
            if r.status_code != 200:
                raise RuntimeError(f"Ollama 回應 {r.status_code}：{r.text[:300]}")
            parts = []
            for line in r.iter_lines():
                box["last"] = time.time()
                if box["abort"]:
                    return
                if not line:
                    continue
                d = json.loads(line)
                if d.get("error"):
                    raise RuntimeError(f"Ollama 錯誤：{d['error']}")
                parts.append(d.get("response", ""))
                box["chars"] += len(parts[-1])
                if d.get("done"):
                    break
            box["text"] = "".join(parts).strip()
        except requests.exceptions.RequestException as e:
            if box["resp"] is None:
                box["err"] = RuntimeError(f"無法連線到 Ollama（{base}），請確認 Ollama 已啟動")
            else:
                box["err"] = RuntimeError(f"與 Ollama 的連線中斷：{e}")
        except Exception as e:
            box["err"] = e
        finally:
            done.set()

    threading.Thread(target=worker, name="ollama-request", daemon=True).start()

    interval = getattr(args, "llm_progress_sec", None)
    interval = PROGRESS_SEC if interval is None else float(interval)
    start = last_print = time.time()
    while not done.wait(min(1.0, interval or 1.0)):
        if cancel is not None and cancel.is_set():
            _abort(box)
            raise LLMCancelled("已取消")
        idle = time.time() - box["last"]
        if idle >= timeout:
            _abort(box)
            raise LLMTimeout(f"Ollama 超過 {timeout:.0f} 秒沒有回應，已放棄這次請求")
        now = time.time()
        if interval and now - last_print >= interval:
            state = f"已產生 {box['chars']} 字" if box["chars"] else "尚未開始輸出（可能在載入模型或讀取內容）"
            log(f"⏳ 已執行 {now - start:.0f} 秒｜{state}｜距上次回應 {idle:.0f}/{timeout:.0f} 秒{what}")
            last_print = now
    if box["err"] is not None:
        raise box["err"]
    return box["text"] or ""


# ======================= 介面與註冊 =======================
# 所有 LLM 後端的共同介面
class LLMBackend:
    default_model = None

    # 送出提示詞並回傳模型文字（由子類別實作）
    def generate(self, prompt: str, args, model: str, cancel=None, label: str = "") -> str:
        raise NotImplementedError

    # 開始前檢查服務是否可用
    def check(self, args, model: str):
        """開始前的檢查：有問題回傳說明文字，正常回傳 None。"""
        return None

    # 回報模型可用的上下文長度
    def context_tokens(self, args) -> int:
        return 100000


_REGISTRY: dict = {}


# 裝飾器：用名稱註冊一個 LLM 後端
def register_llm(name: str):
    # 實際把後端放進註冊表
    def deco(cls):
        _REGISTRY[name] = cls()
        return cls
    return deco


# 列出已註冊的後端名稱
def available_backends() -> list:
    return sorted(_REGISTRY)


# 載入使用者自訂的後端程式檔
def load_plugin(path: str) -> None:
    """載入自訂的 .py（裡面用 @register_llm 註冊後端）。"""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"❌ 找不到 LLM 外掛檔：{path}")
    spec = importlib.util.spec_from_file_location(p.stem, p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


# 確認指定的後端名稱存在
def validate_backends(args) -> None:
    """外掛載入後呼叫：確認 backend 名稱存在。"""
    for key, value, extra in (("backend", args.backend, ["none"]), ("minutes_backend", args.minutes_backend, [])):
        allowed = available_backends() + extra
        if value is not None and value not in allowed:
            raise SystemExit(f"❌ 未知的 {key}：{value}（可用：{', '.join(allowed)}）")


# 依名稱取得後端
def _get(name: str) -> LLMBackend:
    if name not in _REGISTRY:
        raise ValueError(f"未知的 backend：{name}")
    return _REGISTRY[name]


# 從指定的環境變數讀取 API key
def _key(args):
    return os.environ.get(args.api_key_env) if args.api_key_env else None


# 檢查 API key 環境變數是否存在
def _key_problem(args, default_env: str, name: str):
    env = args.api_key_env or default_env
    return None if os.environ.get(env) else f"找不到環境變數 {env}（{name} 的 API key）。"


# ======================= 內建後端 =======================
# 本機 Ollama 後端
@register_llm("ollama")
class OllamaBackend(LLMBackend):
    default_model = "qwen2.5:3b"

    # 呼叫 Ollama 產生文字
    def generate(self, prompt, args, model, cancel=None, label=""):
        return _ollama(prompt, args, model, cancel, label)

    # 確認 Ollama 已啟動且模型已下載
    def check(self, args, model):
        return _ollama_problem(args.base_url, model)

    # 以 num_ctx 作為上下文長度
    def context_tokens(self, args):
        return int(_options(args).get("num_ctx", args.num_ctx))


# Claude API 後端
@register_llm("claude")
class ClaudeBackend(LLMBackend):
    default_model = "claude-sonnet-5-5"

    # 呼叫 Claude 產生文字
    def generate(self, prompt, args, model, cancel=None, label=""):
        import anthropic
        client = anthropic.Anthropic(api_key=_key(args), timeout=_timeout(args))  # key 為 None 時讀取 ANTHROPIC_API_KEY
        msg = client.messages.create(**{"model": model, "max_tokens": 3000,
                                        "messages": [{"role": "user", "content": prompt}], **_options(args)})
        return msg.content[0].text.strip()

    # 確認有設定 Claude 金鑰
    def check(self, args, model):
        return _key_problem(args, "ANTHROPIC_API_KEY", "claude")


# OpenAI 及相容服務後端
@register_llm("openai")
class OpenAIBackend(LLMBackend):
    default_model = "gpt-4o-mini"  # 請改成你帳號可用的模型

    # 呼叫 OpenAI 相容介面產生文字
    def generate(self, prompt, args, model, cancel=None, label=""):
        from openai import OpenAI
        client = OpenAI(api_key=_key(args), base_url=args.base_url, timeout=_timeout(args))  # None 時讀取 OPENAI_API_KEY
        r = client.chat.completions.create(**{"model": model,
                                              "messages": [{"role": "user", "content": prompt}], **_options(args)})
        return r.choices[0].message.content.strip()

    # 確認有金鑰或自訂服務位址
    def check(self, args, model):
        return None if args.base_url else _key_problem(args, "OPENAI_API_KEY", "openai")


# ======================= 對外介面 =======================
# 其他模組呼叫 AI 的統一入口
def ask_llm(prompt: str, args, cancel=None, label: str = "") -> str:
    """cancel：threading.Event，被 set 時盡快放棄（內建後端只有 ollama 支援）。label：印在進度訊息裡的說明。"""
    backend = _get(args.backend)
    return backend.generate(prompt, args, args.llm_model or backend.default_model, cancel=cancel, label=label)


# 組出最終會議記錄專用的 LLM 設定
def minutes_args(args):
    """最終會議記錄用的設定。與分段摘要同一個後端時沿用模型、位址、金鑰變數；
    換後端時不沿用（避免把 A 服務的位址或金鑰送給 B 服務）。"""
    backend, model, url, key_env = (getattr(args, k, None) for k in
                                    ("minutes_backend", "minutes_model", "minutes_base_url", "minutes_api_key_env"))
    options = getattr(args, "minutes_llm_options", None)
    if not (backend or model or url or key_env or options is not None):
        return args
    margs = argparse.Namespace(**vars(args))
    margs.backend = backend or args.backend
    same = margs.backend == args.backend
    margs.llm_model = model or (args.llm_model if same else None)
    margs.base_url = url or (args.base_url if same else None)
    margs.api_key_env = key_env or (args.api_key_env if same else None)
    margs.llm_options = options if options is not None else (getattr(args, "llm_options", None) if same else None)
    return margs


# 取得模型上下文長度（可手動覆蓋）
def context_tokens(args) -> int:
    """模型上下文長度（token）。可用 --llm-context 覆蓋；否則由後端決定。"""
    if getattr(args, "llm_context", None):
        return int(args.llm_context)
    backend = _REGISTRY.get(args.backend)
    return backend.context_tokens(args) if backend else 100000


# 查詢 Ollama 服務與模型是否就緒
def _ollama_problem(base_url, model):
    import requests
    base = (base_url or "http://localhost:11434").rstrip("/")
    try:
        r = requests.get(f"{base}/api/tags", timeout=3)
        r.raise_for_status()
        names = {m.get("name", "") for m in r.json().get("models", [])}
    except Exception:
        return f"無法連線到 Ollama（{base}）。請先啟動 Ollama（開啟 Ollama 應用程式，或在另一個視窗執行 ollama serve）。"
    if model not in names and f"{model}:latest" not in names:
        return f"Ollama 裡找不到模型 {model}。請先執行：ollama pull {model}"
    return None


# 檢查會用到的所有 AI 服務並回傳問題清單
def check_backend(args) -> list:
    """開始前檢查 AI 服務能不能用，回傳問題清單（空清單 = 正常）。基本分析與最終會議記錄用的 backend 都會檢查。"""
    problems, seen = [], set()
    for a in (args, minutes_args(args)):
        if a.backend == "none":
            continue
        backend = _get(a.backend)
        model = a.llm_model or backend.default_model
        key = (a.backend, model, a.base_url, a.api_key_env)
        if key in seen:
            continue
        seen.add(key)
        msg = backend.check(a, model)
        if msg:
            problems.append(msg)
    return problems

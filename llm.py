#!/usr/bin/env python3
"""LLM 呼叫模組：ollama / claude / openai。其他模組一律透過 llm.ask_llm() 呼叫。

Ollama 的處理方式（為了「AI 卡住也不能拖累其他事」）：
  - 請求在背景小執行緒裡進行，呼叫端只在旁邊看守，不會被 Ollama 卡死
  - 以「串流」接收回應：只要 Ollama 還在持續吐字，就算生成很久也不會逾時；
    連續 --llm-timeout 秒（預設 180）完全沒有任何資料，才判定卡住並放棄這次請求
  - 等待超過 30 秒會每 30 秒印一行，方便觀察
  - 可從外部取消（cancel 事件），停止錄音後不必乾等
"""
import argparse
import builtins
import json
import os
import threading
import time

log = builtins.print      # meeting.py 會換成「會避開錄音狀態列」的 print
HEARTBEAT_SEC = 30.0      # 等待多久開始印「還在等」


class LLMTimeout(RuntimeError):
    """AI 在設定的秒數內完全沒有回應。"""


class LLMCancelled(RuntimeError):
    """呼叫被外部取消（例如已停止錄音，不需要再等）。"""


DEFAULT_MODELS = {
    "ollama": "qwen2.5:3b",
    "claude": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",  # 請改成你帳號可用的模型
}


def _timeout(args) -> float:
    return float(getattr(args, "llm_timeout", None) or 180)


def _abort(box: dict) -> None:
    box["abort"] = True
    r = box.get("resp")
    if r is not None:
        try:
            r.close()
        except Exception:
            pass


def _ollama(prompt: str, args, model: str, cancel, label: str) -> str:
    import requests
    base = (args.base_url or "http://localhost:11434").rstrip("/")
    timeout = _timeout(args)
    what = f"：{label}" if label else ""
    log(f"🤖 Ollama 處理中{what}（模型 {model}；連續 {timeout:.0f} 秒沒有回應就放棄）")

    box = {"last": time.time(), "resp": None, "text": None, "err": None, "abort": False}
    done = threading.Event()

    def worker():
        try:
            r = requests.post(
                f"{base}/api/generate",
                json={"model": model, "prompt": prompt, "stream": True,
                      "options": {"num_ctx": args.num_ctx}},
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

    last_print = time.time()
    while not done.wait(1.0):
        if cancel is not None and cancel.is_set():
            _abort(box)
            raise LLMCancelled("已取消")
        idle = time.time() - box["last"]
        if idle >= timeout:
            _abort(box)
            raise LLMTimeout(f"Ollama 超過 {timeout:.0f} 秒沒有回應，已放棄這次請求")
        if idle >= HEARTBEAT_SEC and time.time() - last_print >= HEARTBEAT_SEC:
            log(f"⏳ Ollama 已 {idle:.0f} 秒沒有回應（{timeout:.0f} 秒會放棄）{what}")
            last_print = time.time()
    if box["err"] is not None:
        raise box["err"]
    return box["text"] or ""


def ask_llm(prompt: str, args, cancel=None, label: str = "") -> str:
    """cancel：threading.Event，被 set 時盡快放棄（目前只有 ollama 支援）。label：印在進度訊息裡的說明。"""
    b = args.backend
    model = args.llm_model or DEFAULT_MODELS[b]
    key = os.environ.get(args.api_key_env) if args.api_key_env else None

    if b == "ollama":
        return _ollama(prompt, args, model, cancel, label)
    if b == "claude":
        import anthropic
        client = anthropic.Anthropic(api_key=key, timeout=_timeout(args))  # key 為 None 時讀取 ANTHROPIC_API_KEY
        msg = client.messages.create(model=model, max_tokens=3000,
                                     messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text.strip()
    if b == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=key, base_url=args.base_url, timeout=_timeout(args))  # None 時讀取 OPENAI_API_KEY
        r = client.chat.completions.create(model=model,
                                           messages=[{"role": "user", "content": prompt}])
        return r.choices[0].message.content.strip()
    raise ValueError(f"未知的 backend：{b}")


def minutes_args(args):
    """最終會議記錄用的設定：有指定 --minutes-backend 就改用它（例如平常用本機，最後一次用 claude）。"""
    if not args.minutes_backend:
        return args
    margs = argparse.Namespace(**vars(args))
    margs.backend = args.minutes_backend
    margs.llm_model = args.minutes_model
    margs.base_url = None
    return margs


def context_tokens(args) -> int:
    """模型上下文長度（token）。可用 --llm-context 覆蓋；ollama 取 num_ctx，雲端模型預設 100000。"""
    if getattr(args, "llm_context", None):
        return int(args.llm_context)
    return int(args.num_ctx) if args.backend == "ollama" else 100000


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


def check_backend(args) -> list:
    """開始前檢查 AI 服務能不能用，回傳問題清單（空清單 = 正常）。基本分析與最終會議記錄用的 backend 都會檢查。"""
    problems, seen = [], set()
    for a in (args, minutes_args(args)):
        b = a.backend
        model = a.llm_model or DEFAULT_MODELS.get(b)
        if b == "none" or (b, model) in seen:
            continue
        seen.add((b, model))
        if b == "ollama":
            msg = _ollama_problem(a.base_url, model)
            if msg:
                problems.append(msg)
        elif b in ("claude", "openai"):
            env = a.api_key_env or ("ANTHROPIC_API_KEY" if b == "claude" else "OPENAI_API_KEY")
            if not os.environ.get(env) and not (b == "openai" and a.base_url):
                problems.append(f"找不到環境變數 {env}（{b} 的 API key）。")
    return problems

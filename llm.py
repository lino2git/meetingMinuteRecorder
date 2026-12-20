#!/usr/bin/env python3
"""LLM 呼叫模組：ollama / claude / openai。其他模組一律透過 llm.ask_llm() 呼叫。"""
import argparse
import os

DEFAULT_MODELS = {
    "ollama": "qwen2.5:3b",
    "claude": "claude-sonnet-5-5",
    "openai": "gpt-4o-mini",  # 請改成你帳號可用的模型
}


def ask_llm(prompt: str, args) -> str:
    b = args.backend
    model = args.llm_model or DEFAULT_MODELS[b]
    key = os.environ.get(args.api_key_env) if args.api_key_env else None

    if b == "ollama":
        import requests
        base = (args.base_url or "http://localhost:11434").rstrip("/")
        r = requests.post(
            f"{base}/api/generate",
            json={"model": model, "prompt": prompt, "stream": False,
                  "options": {"num_ctx": args.num_ctx}},
            timeout=1800,
        )
        if r.status_code != 200:
            raise RuntimeError(f"Ollama 回應 {r.status_code}：{r.text[:500]}")
        return r.json()["response"].strip()
    if b == "claude":
        import anthropic
        client = anthropic.Anthropic(api_key=key)  # key 為 None 時讀取 ANTHROPIC_API_KEY
        msg = client.messages.create(model=model, max_tokens=3000,
                                     messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text.strip()
    if b == "openai":
        from openai import OpenAI
        client = OpenAI(api_key=key, base_url=args.base_url)  # None 時讀取 OPENAI_API_KEY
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

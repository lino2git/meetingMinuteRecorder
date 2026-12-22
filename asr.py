#!/usr/bin/env python3
"""
語音辨識（ASR）模組：其他模組只透過這裡的介面辨識語音，換引擎不必改流程。

主要功能：
  - 定義引擎介面 ASREngine 與設定 ASROptions
  - 內建 faster-whisper、hf-whisper 兩種引擎
  - 讀取音檔並統一成 16kHz 單聲道

概念：
  - 以「註冊表」管理引擎：用 @register_asr("名稱") 註冊，執行時以 --asr 選用
  - 模型名稱（--asr-model）與引擎（--asr）分開設定
  - 轉完呼叫 close() 釋放顯示卡記憶體，讓本機 LLM 有空間載入

自訂引擎（另寫 my_asr.py，執行時加 --asr-plugin my_asr.py --asr my-engine）：

    from asr import ASREngine, register_asr

    @register_asr("my-engine")
    class MyASR(ASREngine):
        def __init__(self, opts):
            super().__init__(opts)
            ...載入模型...
        def transcribe(self, audio, offset=0.0, prompt="", on_segment=None, batch_size=0):
            # audio：16kHz 單聲道 float32 numpy 陣列
            # 回傳 [{"start": 秒, "end": 秒, "text": "..."}]，時間要加上 offset
            # 每產生一句就呼叫 on_segment(item)（若不是 None）
            ...
        def close(self):
            ...
"""
import gc
import importlib.util
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Optional

import numpy as np

SR = 16000


# Windows 上把 NVIDIA DLL 資料夾加入搜尋路徑
def _add_nvidia_dll_dirs():
    """Windows：讓 pip 安裝的 nvidia-cublas-cu12 / nvidia-cudnn-cu12 的 DLL 能被找到。"""
    if os.name != "nt":
        return
    import site
    bases = list(site.getsitepackages()) + [site.getusersitepackages()]
    for base in bases:
        for pkg in ("cublas", "cudnn"):
            d = Path(base) / "nvidia" / pkg / "bin"
            if d.is_dir():
                try:
                    os.add_dll_directory(str(d))
                except (OSError, AttributeError):
                    pass
                os.environ["PATH"] = str(d) + os.pathsep + os.environ.get("PATH", "")


_add_nvidia_dll_dirs()


# ======================= 介面與註冊 =======================
# 語音辨識的設定值集合
@dataclass
class ASROptions:
    engine: str = "faster-whisper"
    model: Optional[str] = None          # None：由引擎決定預設值
    device: str = "auto"                 # auto / cuda / cpu
    compute_type: Optional[str] = None
    language: str = "zh"                 # zh / en / ja ... / auto
    multilingual: bool = False
    beam_size: int = 5
    no_repeat_ngram_size: int = 0
    repetition_penalty: float = 1.0
    condition_on_previous_text: bool = True
    extra: dict = field(default_factory=dict)  # 自由欄位 asr_options，由各引擎自行解讀

    # 回傳決定「能否共用已載入模型」的識別值
    def key(self):
        """兩組設定的 key 相同，代表可以共用同一個已載入的模型。"""
        return (self.engine, self.model, self.device, self.compute_type, repr(sorted(self.extra.items())))


# 由命令列參數組出 ASR 設定（區分錄音中與整場轉錄）
def build_options(args, final: bool = False) -> ASROptions:
    """final=True：整場轉文字用的設定（可另外指定引擎/模型，沒指定就沿用錄音中的）。"""
    engine, model = args.asr, args.asr_model
    extra = getattr(args, "asr_options", None)
    if final and (args.final_asr or args.final_asr_model):
        engine = args.final_asr or args.asr
        model = args.final_asr_model
    if final:
        override = getattr(args, "final_asr_options", None)
        if override is not None:
            extra = override
        elif engine != args.asr:  # 換引擎就不沿用，避免參數名稱不相容
            extra = None
    return ASROptions(
        engine=engine, model=model, device=args.device, compute_type=args.compute_type,
        language=args.language, multilingual=args.multilingual, beam_size=args.beam_size,
        no_repeat_ngram_size=args.no_repeat_ngram_size, repetition_penalty=args.repetition_penalty,
        condition_on_previous_text=args.condition_on_previous_text,
        extra=dict(extra or {}),
    )


# 組合引導文字、專有名詞與前一段結尾
def build_prompt(args, prompts, tail: str = "") -> str:
    """辨識引導文字 = 提示詞檔的 asr_hint（或 --asr-prompt）+ 關鍵字 + 前一段結尾。"""
    base = args.asr_prompt if args.asr_prompt is not None else prompts.get("asr_hint", "")
    if args.vocab:
        base = f"{base} 關鍵字/Terms: {args.vocab}。"
    return (base + " " + tail).strip()


# 所有語音辨識引擎的共同介面
class ASREngine:
    name = "base"

    # 保存辨識設定
    def __init__(self, opts: ASROptions):
        self.opts = opts

    # 把音訊轉成含時間的句子清單（由子類別實作）
    def transcribe(self, audio: np.ndarray, offset: float = 0.0, prompt: str = "",
                   on_segment: Optional[Callable] = None, batch_size: int = 0) -> list:
        raise NotImplementedError

    # 釋放模型資源
    def close(self) -> None:
        """釋放模型與顯示卡記憶體。"""


_REGISTRY: dict = {}


# 裝飾器：用名稱註冊一個辨識引擎
def register_asr(name: str):
    # 實際把引擎類別放進註冊表
    def deco(cls):
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return deco


# 列出已註冊的引擎名稱
def available_engines():
    return sorted(_REGISTRY)


# 載入使用者自訂的引擎程式檔
def load_plugin(path: str) -> None:
    """載入使用者自己寫的 .py（裡面用 @register_asr 註冊引擎）。"""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"❌ 找不到 ASR 外掛檔：{path}")
    spec = importlib.util.spec_from_file_location(p.stem, p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


# 依設定建立辨識引擎
def load_engine(opts: ASROptions) -> ASREngine:
    if opts.engine not in _REGISTRY:
        raise SystemExit(f"❌ 未知的 ASR 引擎：{opts.engine}（可用：{', '.join(available_engines())}）")
    return _REGISTRY[opts.engine](opts)


# 回收記憶體與顯示卡快取
def _free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# 整理辨識結果並加上時間偏移，同時逐句回報
def _collect(segments, offset: float, on_segment) -> list:
    out = []
    for s in segments:
        text = s.text.strip()
        if not text:
            continue
        item = {"start": offset + s.start, "end": offset + s.end, "text": text}
        if on_segment:
            on_segment(item)  # 這裡丟出例外可以中途取消（meeting.py 用來中止背景轉錄）
        out.append(item)
    return out


# ======================= 音訊讀取 =======================
# 讀取音檔成 16kHz 單聲道陣列
def load_audio(path) -> np.ndarray:
    """讀成 16kHz 單聲道 float32。本程式錄的 wav 直接讀；其他格式（m4a/mp3...）交給 faster-whisper 的解碼器。"""
    p = Path(path)
    if p.suffix.lower() in (".wav", ".flac"):
        try:
            import soundfile as sf
            data, sr = sf.read(str(p), dtype="float32", always_2d=True)
            if sr == SR:
                return data.mean(axis=1)
        except Exception:
            pass
    try:
        from faster_whisper.audio import decode_audio
    except ImportError as e:
        raise RuntimeError("讀取此音檔格式需要 faster-whisper（pip install faster-whisper）；"
                           "或先把音檔轉成 16kHz 單聲道 wav") from e
    return decode_audio(str(p), sampling_rate=SR)


# ======================= 引擎 1：faster-whisper =======================
# 使用 faster-whisper 的辨識引擎（預設）
@register_asr("faster-whisper")
class FasterWhisperASR(ASREngine):
    # 選擇裝置與精度並載入模型
    def __init__(self, opts: ASROptions):
        super().__init__(opts)
        from faster_whisper import WhisperModel

        device = opts.device
        if device == "auto":
            try:
                import ctranslate2
                device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
            except Exception:
                device = "cpu"
        size = opts.model or ("large-v3" if device == "cuda" else "small")
        ctype = opts.compute_type or ("float16" if device == "cuda" else "int8")
        print(f"🧠 載入 faster-whisper：{size}（{device}, {ctype}），第一次會自動下載模型...")
        self.model = WhisperModel(size, device=device, compute_type=ctype)
        self._batched = None

    # 辨識音訊，可用批次推論加速
    def transcribe(self, audio, offset=0.0, prompt="", on_segment=None, batch_size=0):
        o = self.opts
        lang = None if (o.language == "auto" or o.multilingual) else o.language
        common = dict(
            language=lang,
            initial_prompt=prompt or None,
            beam_size=o.beam_size,
            no_repeat_ngram_size=o.no_repeat_ngram_size,
            repetition_penalty=o.repetition_penalty,
            vad_filter=True,
        )
        common.update(o.extra)  # asr_options 可覆蓋或新增 transcribe() 參數
        segs = None
        # 批次推論：整段錄音一次轉時明顯比較快（長音檔最有感）；不支援就自動退回一般模式
        if batch_size and batch_size > 1 and not o.multilingual:
            try:
                from faster_whisper import BatchedInferencePipeline
                if self._batched is None:
                    self._batched = BatchedInferencePipeline(model=self.model)
                segs, _ = self._batched.transcribe(audio, batch_size=batch_size, **common)
            except (ImportError, TypeError) as e:
                print(f"ℹ️ 批次推論不可用（{e}），改用一般模式。可升級：pip install -U faster-whisper")
                segs = None
        if segs is None:
            kwargs = {"condition_on_previous_text": o.condition_on_previous_text, **common}
            if o.multilingual:
                kwargs["multilingual"] = True
            segs, _ = self.model.transcribe(audio, **kwargs)
        return _collect(segs, offset, on_segment)

    # 卸載模型並釋放顯示卡記憶體
    def close(self):
        self._batched = None
        self.model = None
        _free_gpu()


# ======================= 引擎 2：transformers Whisper（任何 HF 微調模型） =======================
# 使用 transformers 載入 Whisper 微調模型的引擎
@register_asr("hf-whisper")
class HFWhisperASR(ASREngine):
    # 建立 transformers 辨識管線
    def __init__(self, opts: ASROptions):
        super().__init__(opts)
        if not opts.model:
            raise SystemExit("❌ hf-whisper 需要 --asr-model（Hugging Face 模型名稱或本機資料夾）")
        import torch
        from transformers import pipeline

        cuda = torch.cuda.is_available() if opts.device == "auto" else opts.device == "cuda"
        dtype = torch.float16 if cuda else torch.float32
        print(f"🧠 載入 hf-whisper：{opts.model}（{'cuda' if cuda else 'cpu'}），第一次會自動下載模型...")
        kw = dict(model=opts.model, device=0 if cuda else -1)
        try:
            self.pipe = pipeline("automatic-speech-recognition", torch_dtype=dtype, **kw)
        except TypeError:  # 新版 transformers 把參數改名為 dtype
            self.pipe = pipeline("automatic-speech-recognition", dtype=dtype, **kw)

    # 辨識音訊並轉成統一的句子格式
    def transcribe(self, audio, offset=0.0, prompt="", on_segment=None, batch_size=0):
        o = self.opts
        gen = {"task": "transcribe", "num_beams": o.beam_size}
        if o.language not in ("auto", None) and not o.multilingual:
            gen["language"] = o.language
        if o.no_repeat_ngram_size:
            gen["no_repeat_ngram_size"] = o.no_repeat_ngram_size
        if o.repetition_penalty != 1.0:
            gen["repetition_penalty"] = o.repetition_penalty
        gen.update(o.extra)  # asr_options 併入 generate 參數
        # 注意：此引擎沒有 VAD，也不使用 prompt（initial_prompt / 關鍵字提示）
        out = self.pipe({"raw": audio, "sampling_rate": SR}, chunk_length_s=30,
                        batch_size=batch_size or 4, return_timestamps=True, generate_kwargs=gen)
        result = []
        for c in out.get("chunks", []):
            text = c["text"].strip()
            if not text:
                continue
            start, end = c["timestamp"]
            start = start or 0.0
            end = end if end is not None else start
            item = {"start": offset + start, "end": offset + end, "text": text}
            if on_segment:
                on_segment(item)
            result.append(item)
        return result

    # 卸載模型並釋放顯示卡記憶體
    def close(self):
        self.pipe = None
        _free_gpu()

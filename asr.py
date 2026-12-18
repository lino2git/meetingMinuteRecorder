#!/usr/bin/env python3
"""
語音辨識（ASR）模組：meeting.py 只透過這裡的介面呼叫辨識引擎，換模型不必改 meeting.py。

內建引擎（--asr）：
    faster-whisper   預設。--asr-model 可填 large-v3 / medium / small，
                     也可填 Hugging Face 上「已轉成 CTranslate2 格式」的模型名稱，或本機資料夾
    hf-whisper       用 transformers 載入任何 Whisper 微調模型（沒有 CTranslate2 版本的台語/國語微調模型）
                     pip install transformers torch accelerate

自己加引擎（不用改這個檔，另寫一個 my_asr.py，執行時加 --asr-plugin my_asr.py --asr my-engine）：

    from asr import ASREngine, register_asr

    @register_asr("my-engine")
    class MyASR(ASREngine):
        def __init__(self, opts):          # opts 是 ASROptions：model / device / language ...
            super().__init__(opts)
            ...載入模型...
        def transcribe(self, audio, offset=0.0, prompt="", on_segment=None, batch_size=0):
            # audio：16kHz 單聲道 float32 numpy 陣列
            # 回傳 [{"start": 秒, "end": 秒, "text": "..."}]，時間要加上 offset
            # 每產生一句就呼叫 on_segment(item)（若不是 None）
            ...
        def close(self):                   # 釋放顯示卡記憶體（可省略）
            ...
"""
import gc
import importlib.util
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np

SR = 16000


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

    def key(self):
        """兩組設定的 key 相同，代表可以共用同一個已載入的模型。"""
        return (self.engine, self.model, self.device, self.compute_type)


class ASREngine:
    name = "base"

    def __init__(self, opts: ASROptions):
        self.opts = opts

    def transcribe(self, audio: np.ndarray, offset: float = 0.0, prompt: str = "",
                   on_segment: Optional[Callable] = None, batch_size: int = 0) -> list:
        raise NotImplementedError

    def close(self) -> None:
        """釋放模型與顯示卡記憶體。"""


_REGISTRY: dict = {}


def register_asr(name: str):
    def deco(cls):
        cls.name = name
        _REGISTRY[name] = cls
        return cls
    return deco


def available_engines():
    return sorted(_REGISTRY)


def load_plugin(path: str) -> None:
    """載入使用者自己寫的 .py（裡面用 @register_asr 註冊引擎）。"""
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"❌ 找不到 ASR 外掛檔：{path}")
    spec = importlib.util.spec_from_file_location(p.stem, p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)


def load_engine(opts: ASROptions) -> ASREngine:
    if opts.engine not in _REGISTRY:
        raise SystemExit(f"❌ 未知的 ASR 引擎：{opts.engine}（可用：{', '.join(available_engines())}）")
    return _REGISTRY[opts.engine](opts)


def _free_gpu():
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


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
@register_asr("faster-whisper")
class FasterWhisperASR(ASREngine):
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
            extra = {"multilingual": True} if o.multilingual else {}
            segs, _ = self.model.transcribe(
                audio, condition_on_previous_text=o.condition_on_previous_text, **common, **extra)
        return _collect(segs, offset, on_segment)

    def close(self):
        self._batched = None
        self.model = None
        _free_gpu()


# ======================= 引擎 2：transformers Whisper（任何 HF 微調模型） =======================
@register_asr("hf-whisper")
class HFWhisperASR(ASREngine):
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

    def transcribe(self, audio, offset=0.0, prompt="", on_segment=None, batch_size=0):
        o = self.opts
        gen = {"task": "transcribe", "num_beams": o.beam_size}
        if o.language not in ("auto", None) and not o.multilingual:
            gen["language"] = o.language
        if o.no_repeat_ngram_size:
            gen["no_repeat_ngram_size"] = o.no_repeat_ngram_size
        if o.repetition_penalty != 1.0:
            gen["repetition_penalty"] = o.repetition_penalty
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

    def close(self):
        self.pipe = None
        _free_gpu()

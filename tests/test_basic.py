"""
基本測試：不需要麥克風、模型或 AI 服務。執行：python -m unittest discover tests

涵蓋範圍：設定檔檢查、LLM 後端註冊與設定沿用、議題解析與回查、
重疊去重、JSONC 讀取、retry 更新逐字稿。

概念：
  - 用假的 ASR 引擎與 LLM 後端取代真實服務
"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import asr
import llm
from chunks import ChunkStore, merge_overlap
from common import detail_dir
from json_proc import load_jsonc
from meeting import build_parser
from config import apply_config_defaults
from minutes import generate, parse_topics, retrieve_segments
from prompts import load_prompts
from workflows import mode_retry


# 把字典寫成暫存設定檔並解析
def parse_config(data):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "c.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        parser = build_parser()
        apply_config_defaults(parser, path)
        return parser.parse_args(["batch"])


# 用指定的命令列參數建立 args
def args_for(*extra):
    return build_parser().parse_args(["batch", *extra])


# 設定檔讀取與檢查的測試
class ConfigTest(unittest.TestCase):
    # 錯誤的值應被拒絕
    def test_bad_values_rejected(self):
        for bad in ({"minutes_versions": "bothh"}, {"final_pass": "false"},
                    {"batch_size": "x"}, {"chunk_min": None}):
            with self.subTest(bad), self.assertRaises(SystemExit):
                parse_config(bad)

    # 合法的值應正確轉型
    def test_good_values(self):
        a = parse_config({"batch_size": "4", "mic": None, "final_pass": False, "vocab": None})
        self.assertEqual((a.batch_size, a.final_pass), (4, False))

    # 範例設定檔仍可載入
    def test_examples_still_load(self):
        root = Path(__file__).resolve().parents[1]
        files = list(root.glob("*example.json*"))  # 檔名用 . 或 _ 都能找到
        self.assertTrue(files, "找不到範例設定檔")
        for f in files:
            if f.name.startswith("meeting"):
                data = load_jsonc(f)
                data.pop("asr_config", None)
                data.pop("llm_config", None)
            else:
                data = load_jsonc(f)
            with self.subTest(f.name):
                parse_config(data)


# LLM 後端相關測試
class LLMTest(unittest.TestCase):
    # 未知後端名稱應被擋下
    def test_unknown_backend(self):
        with self.assertRaises(SystemExit):
            llm.validate_backends(args_for("--backend", "olama"))

    # 自訂後端可註冊並呼叫
    def test_plugin_style_backend(self):
        # 原樣回傳提示詞的假後端
        @llm.register_llm("echo")
        class Echo(llm.LLMBackend):
            default_model = "m"

            # 回傳模型名稱與提示詞
            def generate(self, prompt, args, model, cancel=None, label=""):
                return f"{model}:{prompt}"
        a = args_for("--backend", "echo")
        llm.validate_backends(a)
        self.assertEqual(llm.ask_llm("hi", a), "m:hi")
        self.assertEqual(llm.check_backend(a), [])

    # 同後端沿用連線設定，換後端不沿用
    def test_minutes_settings(self):
        base = ["--base-url", "http://host", "--api-key-env", "K", "--llm-model", "m"]
        same = llm.minutes_args(args_for(*base, "--minutes-backend", "ollama"))
        self.assertEqual((same.base_url, same.api_key_env, same.llm_model), ("http://host", "K", "m"))
        other = llm.minutes_args(args_for(*base, "--minutes-backend", "claude"))
        self.assertEqual((other.base_url, other.api_key_env, other.llm_model), (None, None, None))


# 自由欄位與單獨使用的測試
class OptionsTest(unittest.TestCase):
    # 設定檔與命令列都能給，且換後端或引擎時不沿用
    def test_options(self):
        a = parse_config({"llm_options": {"temperature": 0}, "asr_options": {"patience": 2}})
        self.assertEqual(a.llm_options, {"temperature": 0})
        self.assertEqual(asr.build_options(a).extra, {"patience": 2})
        self.assertEqual(args_for("--asr-options", '{"patience": 2}').asr_options, {"patience": 2})
        a.minutes_backend = "claude"
        self.assertIsNone(llm.minutes_args(a).llm_options)
        a.final_asr = "hf-whisper"
        self.assertEqual(asr.build_options(a, final=True).extra, {})
        with self.assertRaises(SystemExit):
            parse_config({"llm_options": [1]})

    # 不經 CLI 流程，單獨使用會議記錄模組
    def test_minutes_standalone(self):
        @llm.register_llm("stub")
        class Stub(llm.LLMBackend):
            # 回傳固定的會議記錄
            def generate(self, prompt, args, model, cancel=None, label=""):
                return "# 會議記錄"
        a = args_for("--backend", "stub", "--minutes-versions", "full")
        results = generate(a, load_prompts("zh"), [{"start": 0, "end": 1, "text": "測試"}], [], [],
                           log=lambda *_: None)
        self.assertEqual(results[0]["text"], "# 會議記錄")


# 文字處理函式的測試
class TextTest(unittest.TestCase):
    # 議題解析後可回查到逐字稿
    def test_topics_and_retrieval(self):
        topics = parse_topics("預算｜高｜預算, 經費｜00:00:00-00:00:10")
        self.assertEqual(topics[0]["rank"], 0)
        text, info = retrieve_segments([{"start": 1, "end": 2, "text": "預算通過"}], topics[0], 500)
        self.assertIn("預算通過", text)
        self.assertEqual(info["segments"], 1)

    # 重疊去重與 JSONC 讀取正確
    def test_overlap_and_jsonc(self):
        prev = [{"start": 0, "end": 5, "text": "今天討論預算"}]
        kept, merged = merge_overlap(prev, [{"start": 4, "end": 5, "text": "討論預算"}], 4, 5)
        self.assertEqual((kept, len(merged)), ([], 1))
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.jsonc"
            p.write_text('{"u": "http://x" /* c */} // c', encoding="utf-8")
            self.assertEqual(load_jsonc(p), {"u": "http://x"})


# 固定回傳一句話的假辨識引擎
@asr.register_asr("fake")
class FakeASR(asr.ASREngine):
    # 回傳固定的辨識結果
    def transcribe(self, audio, offset=0.0, prompt="", on_segment=None, batch_size=0):
        return [{"start": offset + 1, "end": offset + 2, "text": "補回的內容"}]


# 一定失敗的假辨識引擎
class BrokenASR(asr.ASREngine):
    # 丟出例外模擬辨識失敗
    def transcribe(self, *a, **k):
        raise RuntimeError("壞掉")


asr.register_asr("broken")(BrokenASR)


# retry 流程的測試
class RetryTest(unittest.TestCase):
    # 建立假會議資料夾並執行 retry
    def run_retry(self, source, engine="fake", old_layout=False):
        import numpy as np
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            store = ChunkStore(out)
            store.register(0, 0.0, np.zeros(16000 * 3, dtype=np.int16))
            store.update(1, transcription_status="failed")
            old = [{"start": 100, "end": 101, "text": "原本內容"}]
            (store.out / "transcript.json").write_text(json.dumps(old, ensure_ascii=False), encoding="utf-8")
            (store.out / "transcript_source.txt").write_text(source, encoding="utf-8")
            (store.out / "stages.json").write_text("[]", encoding="utf-8")
            if old_layout:  # 模擬舊版：所有檔案都在最外層
                for f in list(store.out.iterdir()):
                    f.rename(out / f.name)
                store.out.rmdir()
            a = build_parser().parse_args(["retry", "--session", d, "--asr", engine, "--backend", "none"])
            mode_retry(a)
            data = detail_dir(out)
            self.assertEqual(data == out, old_layout)
            return (data / "transcript.json").read_text(encoding="utf-8"), (data / "stages.json").exists()

    # 即時逐字稿應被更新
    def test_live_transcript_updated(self):
        text, stages = self.run_retry("live")
        self.assertIn("補回", text)
        self.assertFalse(stages)

    # 舊版資料夾沿用原位置
    def test_old_layout(self):
        text, _ = self.run_retry("live", old_layout=True)
        self.assertIn("補回", text)

    # 全部失敗時不改寫逐字稿
    def test_all_failed_keeps_transcript(self):
        text, stages = self.run_retry("live", "broken")
        self.assertIn("原本內容", text)
        self.assertTrue(stages)

    # 整場重轉的逐字稿不被覆蓋
    def test_full_transcript_untouched(self):
        text, stages = self.run_retry("full")
        self.assertIn("100", text)
        self.assertTrue(stages)


if __name__ == "__main__":
    unittest.main()

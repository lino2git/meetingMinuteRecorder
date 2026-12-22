"""錄音停止流程的測試：用假的錄音函式模擬 Ctrl+C，不需要麥克風。"""
import signal
import sys
import threading
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import audio_recording


# 停止錄音的測試
class StopTest(unittest.TestCase):
    # run_recorder 必須等最後一段處理完才返回
    @unittest.skipUnless(hasattr(signal, "pthread_kill"), "Windows 無法用程式模擬 Ctrl+C")
    def test_waits_for_last_chunk(self):
        saved = []

        # 模擬收到停止訊號後，還要一段時間才交出最後一段
        def fake(out_wav, on_chunk, stop, *rest):
            stop.wait(5)
            time.sleep(0.8)
            saved.append("last chunk")

        main = threading.main_thread().ident
        threading.Timer(0.4, signal.pthread_kill, (main, signal.SIGINT)).start()
        with mock.patch.object(audio_recording, "recorder", fake):
            audio_recording.run_recorder("x.wav", SimpleNamespace(chunk_min=1, overlap_sec=2), None)
        self.assertEqual(saved, ["last chunk"])


if __name__ == "__main__":
    unittest.main()

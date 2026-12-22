"""
會議工作流程模組：決定 record / live / batch / process / retry 各模式的執行順序。

主要功能：
  - 串接錄音、轉錄、分析、會議記錄與檔案輸出
  - 開始前檢查 AI 服務
  - 失敗後補跑未完成的步驟

概念：
  - 本模組只做「協調」，實際功能在各專責模組
  - 中間結果都寫入該場會議資料夾，中斷或失敗後可接著做
"""
import json
import shutil
import sys
from pathlib import Path

import asr
import llm
from chunks import ChunkStore, rebuild_merged
from common import detail_dir, fmt_time, segments_to_text
from prompts import load_prompts
from analysis import Analyzer
from live_pipeline import LivePipeline
from transcription import transcribe_final
from pdf_output import make_pdf
from minutes import make_all_minutes
from ui import print, print_segment
from audio_recording import choose_mic, check_mic, effective_overlap, report_saved_audio, run_recorder

# record 模式：只錄音
def mode_record(args, out: Path) -> None:
    """選擇麥克風並只錄音，不執行轉錄或 AI 分析。"""
    mic = choose_mic(args)
    check_mic(mic)
    run_recorder(out / "audio.wav", args, mic)
    report_saved_audio(out / "audio.wav")


# 決定摘要與會議記錄的輸出語言
def output_lang(args) -> str:
    """Resolve the requested output language, using the ASR language when set to auto."""
    if args.output_lang != "auto":
        return args.output_lang
    return "en" if args.language == "en" else "zh"


# 寫出逐字稿的 txt、json、pdf
def write_transcript(args, out: Path, segments):
    transcript = segments_to_text(segments)
    (detail_dir(out) / "transcript.txt").write_text(transcript, encoding="utf-8")
    (detail_dir(out) / "transcript.json").write_text(json.dumps(segments, ensure_ascii=False), encoding="utf-8")
    make_pdf(out / "transcript.pdf", f"{args.title} - 逐字稿", [("", transcript)])


# 寫出逐字稿並產生會議記錄
def finish(args, out: Path, segments, an: Analyzer, store=None):
    """7. 寫出逐字稿，並產生會議記錄。"""
    write_transcript(args, out, segments)
    results = make_all_minutes(args, out, segments, an, store)
    if results or args.backend == "none":
        print(f"\n🎉 完成：{out.resolve()}")
    else:
        print(f"\n✅ 音檔與逐字稿已完成：{out.resolve()}")
        print("⚠️ 但 AI 會議記錄沒有產生。處理好 AI 服務（例如啟動 Ollama）後，執行下面指令補產生"
              "（不用重錄、不重跑 Whisper；命令列參數請與原本相同，例如 --config）：\n"
              f"   python meeting.py retry --session \"{out}\" --retry-minutes")


# 開始前檢查 AI 服務，讓使用者決定是否繼續
def preflight_llm(args) -> bool:
    """開始前檢查 AI 服務。有問題時說明原因；互動模式下讓你選擇繼續（AI 步驟之後可用 retry 補跑）或結束。
    回傳 False 代表使用者選擇結束。"""
    problems = llm.check_backend(args)
    if not problems:
        return True
    print("\n⚠️ AI 分析服務目前不能用：")
    for msg in problems:
        print(f"   - {msg}")
    print("   錄音與轉文字不受影響；AI 摘要與會議記錄會失敗，之後可用 retry 補跑（不用重錄、不重跑 Whisper）。")
    if args.non_interactive or not sys.stdin.isatty():
        return True
    try:
        ans = input("   Enter=先繼續錄音，q=結束（先去處理再回來）：").strip().lower()
    except (KeyboardInterrupt, EOFError):
        return False
    return ans != "q"


# live / batch 模式的完整流程
def mode_session(args, out: Path, live: bool):
    """live=True：1~7 全流程；live=False（batch）：錄音中不處理。"""
    if not preflight_llm(args):
        return
    prompts = load_prompts(output_lang(args), args.prompts)
    store = ChunkStore(out, effective_overlap(args), args.save_chunk_audio) if live else None
    an = Analyzer(args, out, prompts, store)
    audio_path = out / "audio.wav"

    mic = choose_mic(args)                                   # 1. 選擇麥克風
    check_mic(mic)

    engine, pipe = None, None
    if live:
        engine = asr.load_engine(asr.build_options(args))          # 先載入模型，錄音開始後才不會延遲
        pipe = LivePipeline(args, engine, prompts, an, out, store)
        pipe.start()

    if not args.non_interactive and sys.stdin.isatty():
        try:
            input("\n✅ 準備完成，按 Enter 開始錄音 ...")
        except (KeyboardInterrupt, EOFError):
            if pipe:
                pipe.close(cancel=True)
            return
    try:
        run_recorder(audio_path, args, mic, pipe.feed if pipe else None,
                     pipe.status if pipe else None)          # 2~4. 錄音 / 背景處理 / 停止
    except SystemExit:
        if pipe:
            pipe.close(cancel=True)
        raise

    if not report_saved_audio(audio_path):                   # 5. 原始音檔
        if pipe:
            pipe.close(cancel=True)
        print("⚠️ 沒有錄到任何聲音。")
        return

    live_segments = []
    if pipe:
        print("⏳ 等待錄音中的背景處理收尾...")
        pipe.close(cancel=args.final_pass)  # 之後要重轉整場，就不必等還沒處理完的段落
        live_segments = pipe.segments
        an.write_notes_file()
        report_chunk_status(store, out)

    try:
        segments = transcribe_final(args, prompts, audio_path, engine, live_segments)   # 6
        if not segments:
            print("⚠️ 沒有辨識到任何內容。")
            return
        source = "live" if live_segments and segments is live_segments else "full"
        (detail_dir(out) / "transcript_source.txt").write_text(source, encoding="utf-8")   # retry 依此決定是否更新逐字稿
        finish(args, out, segments, an, store)                                           # 7
    except KeyboardInterrupt:
        print(f"\n⏹️ 已中斷。原始音檔已保留：{audio_path}\n"
              f"   之後可重跑：python meeting.py process --audio \"{audio_path}\"")


# 顯示區段處理結果與補跑指令
def report_chunk_status(store: ChunkStore, out: Path):
    """Print live chunk completion counts and the retry command when work failed."""
    total, asr_done, sum_done = store.counts()
    if not total:
        return
    skipped = sum(1 for i in store.items.values() if i["transcription_status"] == "cancelled")
    note = f"，{skipped} 段因為停止後會重轉整場而略過" if skipped else ""
    print(f"📊 錄音中處理狀態：共 {total} 段，轉文字完成 {asr_done}，摘要完成 {sum_done}{note}")
    asr_bad, sum_bad = store.needs_retry()
    if asr_bad or sum_bad:
        print(store.table())
        print(f"   有段落沒處理完。補跑指令（不用重錄、不會重跑已成功的步驟）：\n"
              f"   python meeting.py retry --session \"{out}\"")


# process 模式：處理現成錄音檔
def mode_process(args, out: Path, src: Path):
    """對現成錄音檔做 6、7。"""
    if not preflight_llm(args):
        return
    prompts = load_prompts(output_lang(args), args.prompts)
    audio_path = out / f"audio{src.suffix}"
    shutil.copy(src, audio_path)
    an = Analyzer(args, out, prompts)
    segments = transcribe_final(args, prompts, audio_path, None, [])
    if not segments:
        print("⚠️ 沒有辨識到任何內容。")
        return
    finish(args, out, segments, an)


# 補轉成功後更新逐字稿並讓舊階段摘要失效
def refresh_live_transcript(args, session: Path, merged: list):
    """補轉成功後：若整場逐字稿來自錄音中的區段，就用新內容更新它，並讓舊的階段摘要失效。"""
    detail = detail_dir(session)
    tj, marker = detail / "transcript.json", detail / "transcript_source.txt"
    if not tj.is_file():
        return
    if marker.is_file():
        from_live = marker.read_text(encoding="utf-8").strip() == "live"
    else:  # 舊版產生的資料夾沒有記錄來源，依目前的參數判斷
        from_live = not args.final_pass
    if not from_live or json.loads(tj.read_text(encoding="utf-8")) == merged:
        return
    write_transcript(args, session, merged)
    (detail / "stages.json").unlink(missing_ok=True)
    print("📝 逐字稿已更新。要讓會議記錄納入補回的內容，請執行 retry --retry-minutes。")


# retry 模式：只補跑失敗的步驟
def mode_retry(args):
    """補跑失敗的步驟。不重錄；已成功的轉文字與摘要不會重跑。"""
    if not args.session:
        raise SystemExit("retry 模式需要 --session 某場會議的資料夾（例如 meetings/20261218_1530）")
    session = Path(args.session)
    try:
        store = ChunkStore.load(session)
    except FileNotFoundError as e:
        if not args.retry_minutes:
            raise SystemExit(f"❌ {e}")
        store = None
    if not preflight_llm(args):
        return
    prompts = load_prompts(output_lang(args), args.prompts)
    an = Analyzer(args, session, prompts, store)

    if store:
        print("📋 目前狀態：\n" + store.table())
        asr_todo, _ = store.needs_retry()
        if asr_todo:
            print(f"\n🔁 重新轉文字（Whisper）：段落 {asr_todo}")
            engine = asr.load_engine(asr.build_options(args))
            try:
                for cid in asr_todo:
                    it = store.get(cid)
                    store.update(cid, transcription_status="running")
                    try:
                        new = engine.transcribe(store.load_audio(cid), it["start_sec"],
                                                asr.build_prompt(args, prompts), on_segment=print_segment)
                    except Exception as e:
                        print(f"⚠️ 第 {cid} 段仍然失敗：{e}")
                        store.update(cid, transcription_status="failed", transcription_error=str(e))
                        continue
                    store.save_segments(cid, new, new)
                    store.update(cid, transcription_status="completed", transcription_error=None)
            finally:
                engine.close()
            merged = rebuild_merged(store)  # 重新做重疊去重
            if any(store.get(c)["transcription_status"] == "completed" for c in asr_todo):
                refresh_live_transcript(args, session, merged)

        _, sum_todo = store.needs_retry()
        if sum_todo:
            print(f"\n🔁 重新產生 AI 重點摘要（只跑摘要）：段落 {sum_todo}")
            for cid in sum_todo:
                an.chunk_note(cid)
        an.write_notes_file()
        print("\n📋 補跑後狀態：\n" + store.table())
        if not (asr_todo or sum_todo):
            print("✅ 所有段落都已完成，沒有需要補跑的。")

    if args.retry_minutes:
        tj = detail_dir(session) / "transcript.json"
        if not tj.is_file():
            raise SystemExit("❌ 找不到 transcript.json（整場文字稿還沒產生過）。請改用：python meeting.py process --audio ...")
        segments = json.loads(tj.read_text(encoding="utf-8"))
        print("\n🔁 重新產生會議記錄（不重跑 Whisper；成功的階段性總結會沿用）...")
        make_all_minutes(args, session, segments, an, store, cached_stages=an.load_stages())
        print(f"\n🎉 完成：{session.resolve()}")


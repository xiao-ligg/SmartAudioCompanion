"""部署机上逐个检查 TTS 引擎：按需启动 → 用一份固定配音脚本渲染 → 保存音频 → 打印 RTF、时长、被忽略的功能。

用法：
  .venv/bin/python scripts/tts_check.py --engine all
  .venv/bin/python scripts/tts_check.py --engine indextts25,fish_s2 --asr      # 顺带用千问 ASR 算字错误率
  .venv/bin/python scripts/tts_check.py --engine fish_s2 --keep                # 检查完不停止 worker
输出：runtime/exports/tts_check_<引擎>.wav
"""

from __future__ import annotations

import argparse
import sys
import time

from eqrole.cards import Catalog
from eqrole.config import get_settings
from eqrole.eval.metrics import cer
from eqrole.schemas import SpeechScript, SpeechSegment, TTSBinding
from eqrole.speech.audio_utils import read_wav, resample, write_wav
from eqrole.speech.tts_service import TTSService

SCRIPT = SpeechScript(director="rules", segments=[
    SpeechSegment(text="准备了这么久，却没有得到想要的结果，确实会很难受。", style="温柔、关切、克制", emotion="concerned",
                  emotion_intensity=0.4, speed=0.92, pause_after_ms=400, nonverbal="sigh", emphasis=["很难受"]),
    SpeechSegment(text="你愿意和我说说，最让你在意的是哪一部分吗？", style="真诚、轻柔、带有询问感", emotion="warm",
                  emotion_intensity=0.25, speed=0.97)])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--engine", default="all")
    ap.add_argument("--voice", help="音色 id（默认取角色卡的 default_voices）")
    ap.add_argument("--asr", action="store_true")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args()

    s = get_settings()
    svc = TTSService(s)
    card = Catalog(s.data_path).role("study_buddy")
    engines = [e.id for e in svc.registry.engines.values() if not e.dev] if args.engine == "all" \
        else args.engine.split(",")
    text = "".join(g.text for g in SCRIPT.segments)
    ok = True
    for eid in engines:
        voice = args.voice or card.default_voices.get(eid) or svc.registry.voice_options(eid)[0]["id"]
        binding = TTSBinding(engine=eid, voice_id=voice, base_style=card.voice_style.instruction)
        print(f"\n== {eid}（音色 {voice}）")
        try:
            t0 = time.perf_counter()
            svc.ensure_engine(eid)
            print(f"  就绪：{time.perf_counter() - t0:.1f}s")
            wav, info = svc.render(SCRIPT, binding)
            out = s.exports_dir / f"tts_check_{eid}.wav"
            out.write_bytes(wav)
            print(f"  时长 {info.duration_s}s · 推理 {info.infer_ms}ms · RTF {info.rtf} · 忽略的功能 {info.dropped or '无'}")
            for g in info.segments:
                print(f"    段：{g.duration_s}s 原生语速={g.native_speed} 请求={ {k: v for k, v in g.request.items() if k != 'text'} }")
            if args.asr:
                from eqrole.speech.base import build_asr

                x, sr = read_wav(wav)
                res = build_asr(s).transcribe(write_wav(resample(x, sr, 16000), 16000))
                print(f"  ASR：{res.text}（字错误率 {cer(text, res.text):.1%}）")
            print(f"  → {out}")
        except Exception as e:  # noqa: BLE001
            ok = False
            print(f"  失败：{e}")
        finally:
            if not args.keep:
                svc.stop_engine(eid)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

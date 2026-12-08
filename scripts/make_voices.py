"""生成音色库的参考音频（Qwen3-TTS VoiceDesign，按 description 设计音色，不涉及任何真人），
并可生成 audio.cpp 的 server.json（Fish S2 用 audio.cpp 运行时需要把音色配成预设）。

用法（部署机）：
  .venv/bin/python scripts/make_voices.py                       # 给缺参考音频的音色生成
  .venv/bin/python scripts/make_voices.py --voices xiaozhou_f --force --takes 3   # 重做，生成 3 版挑一版
  .venv/bin/python scripts/make_voices.py --audiocpp-config runtime/audiocpp_server.json \\
      --fish-gguf ~/tts/models/s2-pro-q6_k.gguf
VoiceDesign 每次结果不同：--takes N 会保存 N 个候选（refs/<id>.take<k>.wav），听完把满意的改名为 refs/<id>.wav。
也可以用自己的录音代替（需本人同意），ref_text 要与录音逐字一致。
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx

from eqrole.config import get_settings
from eqrole.speech.audio_utils import read_wav, write_wav
from eqrole.speech.engines.registry import EngineRegistry
from eqrole.speech.postprocess import trim_silence
from eqrole.speech.supervisor import Supervisor


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--voices", help="逗号分隔的音色 id，默认全部缺参考音频的")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--takes", type=int, default=1)
    ap.add_argument("--worker", default="qwen3", help="提供 /design 接口的 worker（引擎清单里的 key）")
    ap.add_argument("--audiocpp-config", help="生成 audio.cpp 的 server.json 到这个路径")
    ap.add_argument("--fish-gguf", default="~/tts/models/s2-pro-q6_k.gguf")
    ap.add_argument("--audiocpp-port", type=int, default=8080)
    args = ap.parse_args()

    s = get_settings()
    reg = EngineRegistry(s.tts_engines_file, s.voice_library_file)
    lib = reg.library
    wanted = args.voices.split(",") if args.voices else list(lib.voices)
    todo = [v for v in wanted if args.force or not lib.available(v)]
    if todo:
        http = httpx.Client(timeout=600)
        sup = Supervisor(reg, s, http)
        print(f"启动 {args.worker}（VoiceDesign 第一次加载模型可能要几分钟）……")
        sup.ensure(args.worker)
        url = reg.workers[args.worker].url
        for vid in todo:
            v = lib.voices[vid]
            dest = lib.ref_path(v)
            dest.parent.mkdir(parents=True, exist_ok=True)
            for k in range(args.takes):
                r = http.post(f"{url}/design", json={"text": v["ref_text"], "language": "Chinese",
                                                     "instruct": v["description"]})
                r.raise_for_status()
                x, sr = read_wav(r.content)
                out = dest if args.takes == 1 else dest.with_name(f"{dest.stem}.take{k + 1}.wav")
                out.write_bytes(write_wav(trim_silence(x, sr), sr))
                print(f"  {vid} → {out}（{len(x) / sr:.1f}s）")
        sup.stop_all()
    else:
        print("音色库里的参考音频都已存在（用 --force 重做）。")

    if args.audiocpp_config:
        presets = {vid: {"voice_ref": str(lib.ref_path(v)), "reference_text": v.get("ref_text", "")}
                   for vid, v in lib.voices.items() if lib.available(vid)}
        cfg = {"host": "127.0.0.1", "port": args.audiocpp_port, "backend": "cuda", "device": 0,
               "busy_timeout_ms": 600000,
               "models": [{"id": "fish", "family": "fish_audio", "task": "tts", "mode": "offline",
                           "path": str(Path(args.fish_gguf).expanduser()), "voice_presets": presets}]}
        path = Path(args.audiocpp_config)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已生成 audio.cpp 配置：{path}（{len(presets)} 个音色预设；字段请按 audio.cpp 文档核对）")


if __name__ == "__main__":
    main()

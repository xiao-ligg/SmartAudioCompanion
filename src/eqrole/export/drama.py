"""有声短剧导出：把一个角色实例的对话（用户台词与角色回复）拼接成一段 WAV。

- 用户台词：有原声用原声；没有（文字/脚本）则用实例的 TTS 引擎、换一个音色合成（引擎清单里的 user_voice，
  或 --user-voice 指定），使用该轮实际保存的声音线索调整语气；
- 角色回复：用已合成的音频，没有则按该版本的配音脚本合成。
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from ..agent.pipeline import Pipeline, PipelineError
from ..schemas import SpeechScript, SpeechSegment
from ..speech.audio_utils import concat, read_wav, write_wav

EMOTION = {  # 声音提示的情绪 → (配音情绪, 风格描述)
    "sad": ("sad", "语气低落，语速偏慢"), "happy": ("happy", "语气兴奋"), "angry": ("serious", "语气烦躁"),
    "fearful": ("concerned", "语气紧张不安"), "surprised": ("playful", "语气惊讶"), "neutral": ("neutral", "语气平淡"),
    "disgusted": ("serious", "语气不耐烦"),
}


def build_drama(pipeline: Pipeline, instance_id: str, *, user_voice: Optional[str] = None, gap_s: float = 0.5,
                out_path: Optional[Path] = None) -> Path:
    inst = pipeline.store.get_instance(instance_id)
    audio_dir = pipeline.settings.audio_dir
    sr = pipeline.settings.tts_output_sr
    engine = pipeline.tts.registry.engine(inst.tts.engine)
    voice = user_voice or engine.user_voice
    if not voice:
        raise PipelineError(f"引擎 {engine.id} 没有配置用户台词的音色（user_voice），请用 --user-voice 指定")
    user_binding = inst.tts.model_copy(update={"voice_id": voice, "director": "plain", "base_style": "像大学生自然地说话"})

    segments = []
    for t in inst.turns:
        if t.user_audio_path and (audio_dir / t.user_audio_path).exists():
            segments.append(read_wav((audio_dir / t.user_audio_path).read_bytes()))
        else:
            hint = t.voice_evidence
            emo = (hint.ser_scores[0].label if hint.ser_scores else hint.asr_emotion) if hint else None
            emotion, style = EMOTION.get(emo or "", ("neutral", "语气自然"))
            script = SpeechScript(director="plain", segments=[SpeechSegment(
                text=t.user_text, style=f"像大学生自然地说话，{style}", emotion=emotion, emotion_intensity=0.35)])
            wav, _ = pipeline.tts.render(script, user_binding)
            segments.append(read_wav(wav))

        v = t.selected_variant()
        if v is None:
            continue
        n = len(v.bubbles())
        if not all((a := v.part_audio(i)) and (audio_dir / a.audio_path).exists() for i in range(n)):
            v, _ = pipeline.synthesize(v.id)
        # 多条消息依次拼接（消息之间的间隔比轮次之间短一些）
        pieces = [read_wav((audio_dir / v.part_audio(i).audio_path).read_bytes()) for i in range(n)]
        segments.append(pieces[0] if n == 1 else (concat(pieces, sr, gap_s=0.3), sr))

    out = out_path or pipeline.settings.exports_dir / f"{inst.id}_drama.wav"
    out.write_bytes(write_wav(concat(segments, sr, gap_s=gap_s), sr))
    return out

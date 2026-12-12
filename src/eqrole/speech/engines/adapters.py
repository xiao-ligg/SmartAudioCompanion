"""各引擎的适配器。映射规则见 docs/tts.md。"""

from __future__ import annotations

import json
import re
import time

import httpx

from ...schemas import SegmentCue, SpeechSegment
from ..base import TTSError
from ..levels import segment_level
from ..prep.profiles import EMO_KEYS, QA_CONTROL, TAG, normalize_emo
from ..prep.qwen_audio import QA_NONVERBAL, delivery_text, leading_control, transition_tag
from .qwen_enrollment import enrolled_voice
from .base import CuedSegment, EngineAdapter, EngineCaps, SegmentAudio, WorkerAdapter, common_dropped, cue_of, decode_audio

# IndexTTS-2.5 情感向量顺序：happy, angry, sad, afraid, disgusted, melancholic, surprised, calm
EMO_VECTORS = {
    "neutral": [0, 0, 0, 0, 0, 0, 0, 1.0],
    "calm": [0, 0, 0, 0, 0, 0, 0, 1.0],
    "warm": [0.4, 0, 0, 0, 0, 0, 0, 0.6],
    "happy": [0.8, 0, 0, 0, 0, 0, 0.05, 0.15],
    "concerned": [0, 0, 0.1, 0, 0, 0.35, 0, 0.55],
    "sad": [0, 0, 0.55, 0, 0, 0.4, 0, 0.05],
    "serious": [0, 0, 0, 0, 0, 0.1, 0, 0.9],
    "encouraging": [0.6, 0, 0, 0, 0, 0, 0, 0.4],
    "apologetic": [0, 0, 0.1, 0, 0, 0.4, 0, 0.5],
    "playful": [0.7, 0, 0, 0, 0, 0, 0.2, 0.1],
}

# Fish S2：情绪 → 英文语气标签（固定映射，不直接使用 LLM 写的自由文本）
FISH_TONES = {
    "warm": "warm gentle tone", "happy": "warm and happy", "concerned": "soft caring tone",
    "sad": "soft low voice", "serious": "calm serious tone", "encouraging": "warm encouraging tone",
    "apologetic": "soft apologetic tone", "playful": "light playful tone", "calm": "calm tone",
}
FISH_NONVERBAL = {"light_laugh": "[chuckle]", "sigh": "[sigh]", "breath": "[inhale]", "hmm": "[short pause]"}
FISH_STYLE_CUES = {"耳语": "whisper", "轻声": "low volume", "压低声音": "low voice", "坚定": "firm tone",
                   "询问": "questioning tone", "好奇": "curious tone"}


FLASH_TEXT_MAX = 600  # qwen3-tts-flash 单次请求的文字上限


def emo_vector(emotion: str, intensity: float) -> list[float]:
    base = EMO_VECTORS.get(emotion, EMO_VECTORS["neutral"])
    scale = 0.3 + intensity  # 0.3–0.9：强度越高，情绪分量越明显
    vec = [round(min(0.9, v * scale), 3) for v in base[:7]]
    calm = round(max(0.1, 1.0 - sum(vec)), 3) if base[7] else 0.0
    return vec + [calm]


def seg_vector(seg: SpeechSegment) -> list[float]:
    """IndexTTS 实际使用的向量：优先用输入转换给的情感权重，否则查表；都按官方 webui 的方式归一化。"""
    cue = cue_of(seg)
    raw = [cue.emo_weights.get(k, 0.0) for k in EMO_KEYS] if cue and cue.emo_weights \
        else emo_vector(seg.emotion, seg.emotion_intensity)
    return normalize_emo(raw)


def language_type(text: str) -> str:
    cjk = len(re.findall(r"[\u3400-\u9fff]", text))
    latin = len(re.findall(r"[A-Za-z]", text))
    if cjk and cjk >= latin / 2:
        return "Chinese"
    return "English" if latin and not cjk else "Auto"


class Qwen3TTSAdapter(WorkerAdapter):
    """Qwen3-TTS 1.7B：custom（预设音色 + instruct）/ clone（音色库参考音频，无风格指令）。"""

    @property
    def caps(self) -> EngineCaps:  # type: ignore[override]
        if self.options.get("mode") == "clone":
            return EngineCaps(style="none", voice_kind="library")
        return EngineCaps(style="instruct", voice_kind="preset", prep="instruct")

    def payload(self, seg, voice, binding):
        p = {"mode": self.options.get("mode", "custom"), "text": seg.text,
             "language": self.options.get("language", "Chinese")}
        if p["mode"] == "clone":
            p.update(ref_audio=str(voice.ref_audio), ref_text=voice.ref_text)
        else:
            p.update(speaker=voice.preset, instruct=self.instruction(seg, binding))
        return p, False, []


class IndexTTSAdapter(WorkerAdapter):
    """IndexTTS-2.5：克隆 + 8 维情感向量 + 原生语速（duration_factor）。"""

    caps = EngineCaps(style="vector", native_speed=True, voice_kind="library", prep="emo_vector")

    def delivery_key(self, seg, binding):
        return tuple(round(v, 2) for v in seg_vector(seg))

    def payload(self, seg, voice, binding):
        rate = binding.base_speed * seg.speed
        p = {"text": seg.text, "spk_audio_prompt": str(voice.ref_audio), "lang": self.options.get("lang", "ZH"),
             "emo_vector": seg_vector(seg),
             "emo_alpha": float(self.options.get("emo_alpha", 0.8)),
             "duration_factor": round(max(0.5, min(2.0, 1.0 / rate)), 3)}
        dropped = ["风格描述（用情感向量代替）"] if seg.style else []
        return p, True, dropped


class VoxCPMAdapter(WorkerAdapter):
    """VoxCPM2：参考音频克隆 + 文本前括号风格描述（可控克隆）。"""

    caps = EngineCaps(style="prefix", voice_kind="library", prep="instruct")

    def payload(self, seg, voice, binding):
        style = self.instruction(seg, binding).replace("(", "（").replace(")", "）")
        text = re.sub(r"^\s*\(", "（", seg.text)  # 正文开头的半角括号会被当成风格描述
        p = {"text": f"({style}){text}" if style else text, "reference_wav_path": str(voice.ref_audio),
             "cfg_value": float(self.options.get("cfg_value", 2.0)),
             "inference_timesteps": int(self.options.get("inference_timesteps", 10))}
        if self.options.get("clone_mode", "combined") == "combined" and voice.ref_text:
            p.update(prompt_wav_path=str(voice.ref_audio), prompt_text=voice.ref_text)
        return p, False, []


class GenericAdapter(WorkerAdapter):
    """测试用 fake worker（假音频）；也可以对接任何实现同一协议的 worker。"""

    caps = EngineCaps(style="instruct", nonverbal=("light_laugh", "sigh", "breath", "hmm"), emphasis=True,
                      voice_kind="preset", prep="instruct")

    def payload(self, seg, voice, binding):
        return {"text": seg.text, "voice": voice.preset or voice.id, "instruct": self.instruction(seg, binding),
                "nonverbal": seg.nonverbal}, False, []


def _fish_style(seg: SpeechSegment, base_style: str) -> str | None:
    return next((label for word, label in FISH_STYLE_CUES.items() if word in (seg.style or base_style)), None)


def fish_text(seg: SpeechSegment, *, previous: SpeechSegment | None = None, base_style: str = "") -> str:
    parts = []
    tone = FISH_TONES.get(seg.emotion)
    cue = _fish_style(seg, base_style)
    prev_cue = _fish_style(previous, base_style) if previous else None
    changed = previous is None or (seg.emotion, seg.emotion_intensity < 0.3) != (
        previous.emotion, previous.emotion_intensity < 0.3)
    reset_cue = bool(prev_cue and not cue)
    if (changed or reset_cue) and tone:
        parts.append(f"[{'slightly ' if seg.emotion_intensity < 0.3 else ''}{tone}]")
    elif previous and (previous.emotion != "neutral" or reset_cue) and seg.emotion == "neutral":
        parts.append("[neutral tone]")
    if previous and previous.speed != seg.speed:
        parts.append("[slightly faster]" if seg.speed > previous.speed else "[slightly slower]")
    if cue and (cue != prev_cue or changed):
        parts.append(f"[{cue}]")
    if seg.nonverbal:
        parts.append(FISH_NONVERBAL[seg.nonverbal])
    text = seg.text
    for w in seg.emphasis:
        text = text.replace(w, f"[emphasis]{w}", 1)
    parts.append(text)
    return " ".join(parts)


class FishS2Adapter(EngineAdapter):
    """Fish Audio S2 Pro（GGUF 量化）：s2.cpp（POST /generate，multipart）或 audio.cpp（/v1/audio/speech）。
    行内标签：语气、非语言声音、强调。"""

    caps = EngineCaps(style="tags", nonverbal=("light_laugh", "sigh", "breath", "hmm"), emphasis=True,
                      voice_kind="library", prep="fish_tags")
    inline_speed_tolerance = 0.05  # 更明显的变速用独立音频精确处理

    def can_continue(self, previous, following, binding):
        pair = {previous.emotion, following.emotion}
        bright = {"playful", "happy"}
        somber = {"sad", "serious", "apologetic", "concerned"}
        intensity_jump = round(abs(previous.emotion_intensity - following.emotion_intensity), 3)
        return not (pair & bright and pair & somber) and intensity_jump < 0.3

    def synthesize_segment(self, seg, voice, binding):
        return self.synthesize_group([seg], voice, binding)

    def synthesize_group(self, group, voice, binding):
        # 有输入转换结果的段用 LLM 写的标签版，其余段按固定映射生成标签
        text = "".join(cue_of(seg).tagged_text if cue_of(seg) and cue_of(seg).tagged_text else
                       fish_text(seg, previous=group[i - 1] if i else None, base_style=binding.base_style)
                       for i, seg in enumerate(group))
        backend = self.options.get("backend", "s2cpp")
        params = {k: self.options[k] for k in ("temperature", "top_p", "top_k", "max_new_tokens") if k in self.options}
        params.update(binding.engine_params)
        t0 = time.perf_counter()
        try:
            if backend == "audiocpp":
                body = {"model": self.options.get("model_id", "fish"), "input": text, "voice": voice.id,
                        "response_format": "wav"}
                resp = self.http.post(f"{self.url}/v1/audio/speech", json=body, timeout=self.timeout())
                request = {"backend": backend, **body}
            else:
                if not voice.ref_audio or not voice.ref_audio.exists():
                    raise TTSError(f"音色 {voice.id} 没有参考音频")
                files = {"reference": ("reference.wav", voice.ref_audio.read_bytes(), "audio/wav")}
                data = {"text": text, "reference_text": voice.ref_text, "params": json.dumps(params)}
                resp = self.http.post(f"{self.url}/generate", data=data, files=files, timeout=self.timeout())
                request = {"backend": backend, "text": text, "params": params}
        except httpx.HTTPError as e:
            raise TTSError(f"fish_s2 服务连接失败（{self.url}）：{e}") from e
        if resp.status_code >= 400:
            raise TTSError(f"fish_s2 合成失败（HTTP {resp.status_code}）：{resp.text[:300]}")
        x, sr = decode_audio(resp.content, resp.headers.get("content-type", ""),
                             pcm_sr=int(resp.headers.get("x-audio-sample-rate") or self.options.get("sample_rate", 44100)))
        return SegmentAudio(x, sr, int((time.perf_counter() - t0) * 1000), request=request)


class QwenCloudAdapter(EngineAdapter):
    """千问云端 TTS。

    - qwen3-tts-flash：预设音色，没有风格控制（instruct 版已下线）；按文字设置 language_type；
    - qwen-audio-3.x（如 qwen-audio-3.1-tts-plus）：instruction 整段指令 + 行内情绪/副语言标签，
      rate 原生变速；预设音色可带 language_hints（方言）。
    """

    @property
    def model(self) -> str:
        return self.options.get("model") or getattr(self.settings, "qwen_tts_model", "qwen3-tts-flash")

    @property
    def audio_model(self) -> bool:
        return self.model.startswith("qwen-audio")

    @property
    def caps(self) -> EngineCaps:  # type: ignore[override]
        if self.audio_model:
            instruct = bool(self.options.get("instructions", True))
            kind = "mixed" if self.model == "qwen-audio-3.1-tts-plus" else "preset"
            return EngineCaps(style="instruct" if instruct else "none", native_speed=True,
                              nonverbal=tuple(QA_NONVERBAL), voice_kind=kind, prep="qwen_audio" if instruct else None)
        supports_instruct = self.options.get("instructions", True) and "instruct" in self.model
        return EngineCaps(style="instruct" if supports_instruct else "none", voice_kind="preset")

    def can_continue(self, previous, following, binding):
        if not self.audio_model:
            return super().can_continue(previous, following, binding)
        if segment_level(previous, binding.base_style) != segment_level(following, binding.base_style):
            return False
        if round(abs(previous.emotion_intensity - following.emotion_intensity), 3) > 0.3:
            return False
        if leading_control(following):
            return True
        if previous.emotion != following.emotion:
            return bool(transition_tag(following))
        if any(tag in QA_CONTROL for tag in TAG.findall(delivery_text(previous))):
            return False  # 后段没有接续标签时，不让前段的局部情绪泄漏
        return self.instruction(previous, binding) == self.instruction(following, binding)

    def synthesize_group(self, group, voice, binding):
        if not self.audio_model or len(group) == 1:
            return super().synthesize_group(group, voice, binding)

        pieces = []
        for i, seg in enumerate(group):
            neighbor = group[i - 1] if i else group[1]
            prefix = transition_tag(seg) if seg.emotion != neighbor.emotion else ""
            pieces.append(prefix + delivery_text(seg))
        text = "".join(seg.text for seg in group)
        instructions = {self.instruction(seg, binding) for seg in group}
        instruction = self.instruction(group[0], binding)
        if len(instructions) > 1:
            instruction = binding.base_style or "自然连贯地说话，随语意平缓转换语气"
        cue = SegmentCue(source_text=text, tagged_text="".join(pieces), instruction=instruction)
        combined = CuedSegment(**group[0].model_dump(exclude={"cue", "text", "nonverbal"}), text=text, cue=cue)
        return self.synthesize_segment(combined, voice, binding)

    def synthesize_segment(self, seg, voice, binding):
        s = self.settings
        if not s or not s.dashscope_api_key:
            raise TTSError("未配置 DASHSCOPE_API_KEY，无法使用千问云端 TTS。")
        model = self.model
        if self.audio_model:
            base = s.qwen_audio_tts_base_url or s.dashscope_http_api_url
            url = f"{base.rstrip('/')}/services/audio/tts/SpeechSynthesizer"
            text = delivery_text(seg)
            voice_id = voice.preset
            if voice.kind == "library":
                voice_id = enrolled_voice(voice, model, base, s.dashscope_api_key, self.http, s.runtime_path)
            inp = {"text": text, "voice": voice_id, **voice.params, "format": "wav", "sample_rate": 24000,
                   "rate": round(max(0.5, min(2.0, binding.base_speed * seg.speed)), 3)}
            if self.caps.style == "instruct":
                inp["instruction"] = self.instruction(seg, binding)
        else:
            url = f"{s.dashscope_http_api_url.rstrip('/')}/services/aigc/multimodal-generation/generation"
            inp = {"text": seg.text[:FLASH_TEXT_MAX], "voice": voice.preset, **voice.params}
            inp.setdefault("language_type", language_type(seg.text))
            if self.caps.style == "instruct":
                inp.update(instructions=self.instruction(seg, binding), optimize_instructions=True)
        t0 = time.perf_counter()
        try:
            resp = self.http.post(url, json={"model": model, "input": inp}, timeout=min(self.timeout(), 60),
                                  headers={"Authorization": f"Bearer {s.dashscope_api_key}"})
            data = resp.json() if resp.headers.get("content-type", "").startswith("application/json") else {}
            if resp.status_code >= 400:
                raise TTSError(f"千问云端 TTS 调用失败（HTTP {resp.status_code}）：{data.get('code', '')} "
                               f"{data.get('message', resp.text[:200])}")
            audio_url = ((data.get("output") or {}).get("audio") or {}).get("url")
            if not audio_url:
                raise TTSError(f"千问云端 TTS 没有返回音频：{str(data)[:300]}")
            content = self.http.get(audio_url, timeout=min(self.timeout(), 60)).raise_for_status().content
        except httpx.HTTPError as e:
            raise TTSError(f"千问云端 TTS 网络错误：{e}") from e
        x, sr = decode_audio(content)
        dropped = common_dropped(seg, self.caps)
        return SegmentAudio(x, sr, int((time.perf_counter() - t0) * 1000), native_speed=self.audio_model,
                            request={"model": model, **inp}, dropped=dropped)


ADAPTERS = {"qwen3_tts": Qwen3TTSAdapter, "indextts": IndexTTSAdapter, "voxcpm": VoxCPMAdapter,
            "fish": FishS2Adapter, "qwen_cloud": QwenCloudAdapter, "generic": GenericAdapter}

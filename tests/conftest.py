"""测试夹具：用 Fake 组件替换千问 / 豆包 / emotion2vec，全部离线运行。"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Optional

import httpx
import numpy as np
import pytest

from eqrole.agent.pipeline import Pipeline
from eqrole.cards import Catalog
from eqrole.config import PROJECT_ROOT, Settings
from eqrole.schemas import EmotionScore
from eqrole.speech.audio_utils import write_wav
from eqrole.speech.base import ASRResult, SERResult
from eqrole.speech.tts_service import TTSService
from eqrole.store import Store


def default_analyze_payload(primary: str = "comfort", intent: str = "seek_support", confidence: float = 0.8,
                            needs_clarification: bool = False) -> dict:
    return {
        "task_scope": "respond",
        "perception": {
            "text_cues": ["“52 分”", "“复习了很久”"],
            "affect_hypothesis": "可能感到沮丧和自责",
            "affect_confidence": 0.6,
            "intents": [{"label": intent, "confidence": confidence, "evidence": ["语气低落地陈述结果"]},
                        {"label": "vent", "confidence": 0.4, "evidence": []}],
            "uncertainties": ["不清楚对方是否想要具体建议"],
            "risk_flags": [],
            "needs_clarification": needs_clarification,
        },
        "plan": {
            "primary": primary, "secondary": "listen", "rationale": "对方受挫，先接住情绪",
            "key_points": ["承认努力了却没结果很难受", "区分一次考试和能力"],
            "avoid": ["马上分析错题"], "question_to_ask": None, "tone": "温和",
            "voice_style": {"speech_rate": -10, "loudness_rate": -5, "pitch": 0, "instruction": "温柔、语速稍慢"},
            "length": "short",
        },
    }


AUXILIARY_KINDS = ("extract", "summarize", "episode", "guard", "scope_review", "edit_dialogue", "director",
                   "tts_prep")


def classify(kind: str, messages) -> str:
    system = messages[0]["content"]
    if kind == "chat":
        return "chat"
    for marker, name in (("“配音输入转换”", "tts_prep"), ("“配音导演”", "director"), ("感知与策略规划", "analyze"), ("“策略规划”模块", "replan"), ("记忆整理员", "extract"),
                         ("对话摘要员", "summarize"), ("情节回顾员", "episode"), ("安全审查员", "guard"),
                         ("角色任务审核员", "scope_review"), ("中文口语编辑", "edit_dialogue"), ("你正在扮演", "generate")):
        if marker in system:
            return name
    return "unknown"


class FakeLLM:
    """按 system prompt 的类型返回预设结果，并记录所有调用。

    - replies：依次返回的 say（用完后重复最后一个），用来测试输出防护的重写 / 兜底；
    - extract_ops：记忆抽取返回的操作（可以是函数：messages → ops）。
    """

    def __init__(self, analyze_payload: Optional[dict] = None, reply: str = "听起来这次真的挺打击人的。",
                 json_hook: Optional[Callable[[list], Optional[dict]]] = None, note: Optional[str] = None,
                 extract_ops=None, episode_payload: Optional[dict] = None):
        self.analyze_payload = analyze_payload or default_analyze_payload()
        self.reply = reply
        self.replies: list[str] = []
        self.note = note
        self.json_hook = json_hook
        self.extract_ops = extract_ops or []
        self.episode_payload = episode_payload or {"summary": "对方聊了考试安排，约好今晚先过错题。", "ops": []}
        self.director_hook: Optional[Callable[[str], dict]] = None  # 编号的句子清单 → 自定义的导演输出
        self.prep_hook: Optional[Callable[[dict], dict]] = None  # 配音输入转换的请求数据 → 自定义输出
        self.calls: list[tuple[str, list]] = []

    def chat(self, messages, *, model=None, temperature=0.7, max_tokens=None) -> str:
        self.calls.append(("chat", messages))
        return self.reply

    def _next_reply(self):
        if self.replies:
            return self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        return self.reply

    def chat_json(self, messages, *, model=None, temperature=0.3, response_format=None) -> dict:
        self.calls.append(("json", messages))
        if self.json_hook:
            out = self.json_hook(messages)
            if out is not None:
                return out
        system = messages[0]["content"]
        kind = classify("json", messages)
        if kind == "analyze":
            return self.analyze_payload
        if kind == "replan":
            plan = dict(self.analyze_payload["plan"])
            m = re.search(r'primary 必须等于 "(\w+)"', system)
            if m:
                plan["primary"] = m.group(1)
            return plan
        if kind == "generate":
            reply = self._next_reply()
            if isinstance(reply, list):  # 多条消息：[(正文, 目的), ...]
                return {"messages": [{"say": t, "purpose": p} for t, p in reply], "note": self.note}
            return {"say": reply, "note": self.note}
        if kind == "extract":
            ops = self.extract_ops(messages) if callable(self.extract_ops) else self.extract_ops
            return {"ops": ops}
        if kind == "summarize":
            return {"summary": f"段摘要{sum(1 for k, _ in self.calls if k == 'json')}：对方聊了复习。"}
        if kind == "episode":
            return self.episode_payload
        if kind == "guard":
            return {"level": "safe", "categories": [], "reason": ""}
        if kind == "scope_review":
            return {"reply_action": "接住对方的话", "scope_violation": False, "language_mismatch": False, "style_issue": "none"}
        if kind == "edit_dialogue":
            return json.loads(messages[1]["content"])["draft"]
        if kind == "director":
            m = re.search(r"<<<(data-[0-9a-f]+)\n(.*)\n\1>>>", messages[-1]["content"], re.S)
            listing = m.group(2) if m else ""
            if self.director_hook:
                return self.director_hook(listing)
            numbers = [int(i) for i in re.findall(r"^\s+\[(\d+)\]", listing, re.M)]
            return {"groups": [{"sentences": [i], "style": "温柔、关切", "emotion": "concerned", "emotion_intensity": 0.8,
                                "speed": 0.9, "pause_after_ms": 300, "nonverbal": "sigh" if i == 0 else None,
                                "emphasis": []} for i in numbers]}
        if kind == "tts_prep":
            data = json.loads(messages[1]["content"])
            if self.prep_hook:
                return self.prep_hook(data)
            return {"items": [{"i": seg["i"], "tagged_text": None, "instruction": "轻声关切，语速放慢",
                               "emotions": None} for seg in data["sentences"]]}
        raise AssertionError(f"未预期的 JSON 请求：{system[:80]}")

    def kinds(self, dialog_only: bool = True) -> list[str]:
        out = [classify(k, m) for k, m in self.calls]
        return [k for k in out if k not in AUXILIARY_KINDS] if dialog_only else out

    def last(self, kind: str) -> list:
        for k, m in reversed(self.calls):
            if classify(k, m) == kind:
                return m
        raise AssertionError(f"没有 {kind} 调用")


class FakeASR:
    name = "fake-asr"

    def __init__(self, text: str = "没事啊，我挺好的，就是有点累。", emotion: str = "neutral"):
        self.text, self.emotion = text, emotion
        self.calls = 0
        self.contexts: list[str] = []

    def transcribe(self, wav: bytes, context: str = "") -> ASRResult:
        self.calls += 1
        self.contexts.append(context)
        return ASRResult(text=self.text, emotion=self.emotion, language="zh")


class FakeSER:
    name = "fake-ser"

    def __init__(self, scores: Optional[list[tuple[str, float]]] = None):
        self.scores = scores or [("sad", 0.55), ("neutral", 0.30), ("fearful", 0.06), ("happy", 0.04)]
        self.paths: list[Path] = []

    def predict_file(self, wav_path: Path) -> SERResult:
        self.paths.append(Path(wav_path))
        return SERResult(scores=[EmotionScore(label=lb, prob=p) for lb, p in self.scores], model="fake")


class FakeWorkers:
    """httpx MockTransport：模拟本地 TTS worker（项目协议）、s2.cpp（/generate）和 audio.cpp（/v1/audio/speech）。"""

    def __init__(self):
        self.requests: list[tuple[str, str, object]] = []
        self.healthy = True
        self.fail_with: Optional[int] = None

    @staticmethod
    def tone(text: str, sr: int, factor: float = 1.0) -> bytes:
        n = int(sr * 0.12 * max(1, len(text)) * factor)
        t = np.arange(n) / sr
        x = (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)
        pad = np.zeros(int(sr * 0.2), dtype=np.float32)
        return write_wav(np.concatenate([pad, x, pad]), sr)

    def handler(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "GET":
            return httpx.Response(200 if self.healthy else 503, json={"ready": self.healthy})
        if self.fail_with:
            return httpx.Response(self.fail_with, json={"detail": "boom"})
        if path.endswith("/synthesize"):
            payload = json.loads(request.content)
            self.requests.append(("worker", str(request.url), payload))
            text = re.sub(r"^\(.*?\)", "", payload.get("text", ""))
            return httpx.Response(200, content=self.tone(text, 22050, float(payload.get("duration_factor", 1.0))),
                                  headers={"content-type": "audio/wav", "x-infer-ms": "40"})
        if path.endswith("/generate"):
            self.requests.append(("s2cpp", str(request.url), request.content))
            return httpx.Response(200, content=self.tone("一二三四五六七八", 44100), headers={"content-type": "audio/wav"})
        if path.endswith("/v1/audio/speech"):
            payload = json.loads(request.content)
            self.requests.append(("audiocpp", str(request.url), payload))
            return httpx.Response(200, content=self.tone(payload["input"], 44100), headers={"content-type": "audio/wav"})
        return httpx.Response(404)

    def worker_payloads(self) -> list[dict]:
        return [p for kind, _, p in self.requests if kind == "worker"]


def make_voice_library(root: Path) -> Path:
    """测试用音色库：两个有参考音频的音色、一个缺参考音频的音色。"""
    refs = root / "refs"
    refs.mkdir(parents=True, exist_ok=True)
    (refs / "xiaozhou_f.wav").write_bytes(write_wav(np.zeros(1600, dtype=np.float32), 16000))
    (refs / "user_m.wav").write_bytes(write_wav(np.zeros(1600, dtype=np.float32), 16000))
    lib = root / "library.yaml"
    lib.write_text("voices:\n"
                   "  - {id: xiaozhou_f, name: 测试女声, ref_text: 参考文本, ref_audio: refs/xiaozhou_f.wav}\n"
                   "  - {id: user_m, name: 测试男声, ref_text: 参考文本二, ref_audio: refs/user_m.wav}\n"
                   "  - {id: missing, name: 缺参考, ref_text: x, ref_audio: refs/missing.wav}\n", encoding="utf-8")
    return lib


def speech_like(seconds: float = 2.0, sr: int = 16000) -> np.ndarray:
    """带停顿的合成“语音”：两段 220Hz 正弦，中间静音。"""
    t = np.arange(int(sr * seconds)) / sr
    x = 0.3 * np.sin(2 * np.pi * 220 * t).astype(np.float32)
    mid = len(x) // 2
    x[mid - int(0.3 * sr): mid + int(0.3 * sr)] = 0.0
    x[: int(0.1 * sr)] = 0.0
    return x


@pytest.fixture
def settings(tmp_path) -> Settings:
    return Settings(_env_file=None, runtime_dir=tmp_path / "runtime", data_dir=PROJECT_ROOT / "data",
                    web_dir=PROJECT_ROOT / "web", dashscope_api_key="", memory_async=False, embed_provider="none",
                    guard_provider="rules", director_async=False, tts_show_dev_engines=True,
                    tts_default_engine="fake", voice_library_file=make_voice_library(tmp_path / "voices"))


@pytest.fixture
def catalog(settings) -> Catalog:
    return Catalog(settings.data_path)


@pytest.fixture
def store(settings) -> Store:
    return Store(settings.db_path)


@pytest.fixture
def fakes():
    return {"llm": FakeLLM(), "asr": FakeASR(), "workers": FakeWorkers(), "ser": FakeSER()}


@pytest.fixture
def tts(settings, fakes) -> TTSService:
    svc = TTSService(settings, http=httpx.Client(transport=httpx.MockTransport(fakes["workers"].handler)))
    svc.registry.workers["fish"].health = "/"  # s2.cpp 没有健康检查接口；测试里走 HTTP 检查
    return svc


@pytest.fixture
def pipeline(settings, catalog, store, fakes, tts) -> Pipeline:
    return Pipeline(settings, catalog, store, llm=fakes["llm"], asr=fakes["asr"], tts=tts, ser=fakes["ser"])


def op(kind="event", content="对方后天考高数", quote="后天考高数", **kw) -> dict:
    """构造一条记忆抽取操作（给 FakeLLM.extract_ops 用）。"""
    return {"op": kw.pop("op", "add"), "kind": kind, "content": content, "evidence_quote": quote,
            "importance": kw.pop("importance", 4), "confidence": kw.pop("confidence", 0.9),
            "origin": kw.pop("origin", "stated"), **kw}

"""HTTP API。所有业务逻辑在 Pipeline / MemoryManager 中，这里只做参数解析与序列化。

角色实例：创建后音色与基础设定不可修改（没有修改接口）；一个实例只有一条对话。
"""

from __future__ import annotations

import random
from typing import Optional

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel

from ..agent.pipeline import Pipeline
from ..export.script import instance_to_markdown
from ..schemas import INTENT_LABELS, MemoryMode, Mode, Overrides, Rating, SpeechScript, TTSBinding
from ..store import new_id

router = APIRouter()
MAX_UPLOAD = 10 * 1024 * 1024


def _pl(request: Request) -> Pipeline:
    return request.app.state.pipeline


def _audio_url(name: Optional[str]) -> Optional[str]:
    return f"/audio/{name}" if name else None


def _variant_out(v) -> dict:
    d = v.model_dump()
    d["audio_url"] = _audio_url(v.audio_path)
    return d


def _turn_out(t) -> dict:
    d = t.model_dump(exclude={"variants"})
    d["user_audio_url"] = _audio_url(t.user_audio_path)
    d["variants"] = [_variant_out(v) for v in t.variants]
    return d


# ---------------------------------------------------------------- 配置类
@router.get("/health")
def health(request: Request):
    s = _pl(request).settings
    return {
        "llm_configured": bool(s.dashscope_api_key),
        "tts": {"max_resident": s.tts_max_resident, "output_sr": s.tts_output_sr, "default_engine": s.tts_default_engine},
        "ser_provider": s.ser_provider,
        "guard_provider": s.guard_provider,
        "embed_provider": s.embed_provider if s.dashscope_api_key else "hash",
        "memory": {"recent_turns": s.recent_turns, "episode_gap_min": s.episode_gap_min,
                   "segment_turns": s.segment_turns},
        "models": {"llm": s.llm_model, "analyze": s.analyze_model, "judge": s.judge_model, "asr": s.asr_model,
                   "memory": s.memory_model, "embed": s.embed_model, "director": s.director_model,
                   "qwen_tts": s.qwen_tts_model,
                   "ser": s.ser_model if s.ser_provider != "none" else None,
                   "guard": s.guard_model if s.guard_provider == "qwen3guard" else (
                       s.guard_llm_model if s.guard_provider == "llm" else None)},
    }


@router.get("/roles")
def roles(request: Request):
    return [r.model_dump() for r in _pl(request).catalog.roles.values()]


@router.get("/scenarios")
def scenarios(request: Request):
    out = []
    for s in _pl(request).catalog.scenarios.values():
        d = s.model_dump()
        d["script"] = [line.model_dump() for line in s.script()]
        out.append(d)
    return out


@router.get("/strategies")
def strategies(request: Request):
    return [s.model_dump() for s in _pl(request).catalog.strategies.values()]


@router.get("/intents")
def intents():
    return INTENT_LABELS


# ---------------------------------------------------------------- TTS 引擎
@router.get("/tts/engines")
def tts_engines(request: Request, include_dev: Optional[bool] = None):
    return _pl(request).tts.engines_info(include_dev)


@router.post("/tts/engines/{engine_id}/start")
def tts_start(engine_id: str, request: Request):
    """按需启动（阻塞到就绪；首次加载模型可能要几十秒）。"""
    pl = _pl(request)
    pl.tts.ensure_engine(engine_id)
    return {"engine": engine_id, "status": pl.tts.engine_status(engine_id)}


@router.post("/tts/engines/{engine_id}/stop")
def tts_stop(engine_id: str, request: Request):
    pl = _pl(request)
    return {"engine": engine_id, "stopped": pl.tts.stop_engine(engine_id), "status": pl.tts.engine_status(engine_id)}


class PreviewIn(BaseModel):
    card_id: str
    tts: TTSBinding
    text: str = ""


@router.post("/tts/preview")
def tts_preview(body: PreviewIn, request: Request):
    fname, info = _pl(request).preview_voice(body.card_id, body.tts, text=body.text)
    return {"audio_url": _audio_url(fname), "render": info}


# ---------------------------------------------------------------- 角色实例
class InstanceIn(BaseModel):
    card_id: str
    label: str = ""
    tts: Optional[TTSBinding] = None
    mode: Mode = "strategy"
    memory_mode: MemoryMode = "layered"
    scenario_id: Optional[str] = None
    tags: list[str] = []
    intro: str = ""


def _instance_out(pl: Pipeline, inst, with_turns: bool = True) -> dict:
    d = inst.model_dump(exclude={"turns", "canary"})
    if with_turns:
        d["turns"] = [_turn_out(t) for t in inst.turns]
        vids = [v.id for t in inst.turns for v in t.variants]
        d["ratings"] = [r.model_dump() for r in pl.store.ratings_for(vids)]
    return d


@router.post("/instances")
def create_instance(body: InstanceIn, request: Request):
    pl = _pl(request)
    inst = pl.create_instance(body.card_id, label=body.label, tts=body.tts, mode=body.mode,
                              memory_mode=body.memory_mode, scenario_id=body.scenario_id, tags=body.tags,
                              intro=body.intro)
    return _instance_out(pl, inst, with_turns=False)


@router.get("/instances")
def list_instances(request: Request, tag: Optional[str] = None, scenario_id: Optional[str] = None):
    return _pl(request).store.list_instances(tag=tag, scenario_id=scenario_id)


@router.get("/instances/{instance_id}")
def get_instance(instance_id: str, request: Request):
    pl = _pl(request)
    return _instance_out(pl, pl.store.get_instance(instance_id))


@router.delete("/instances/{instance_id}")
def delete_instance(instance_id: str, request: Request):
    _pl(request).delete_instance(instance_id)
    return {"ok": True}


@router.get("/instances/{instance_id}/export", response_class=PlainTextResponse)
def export_instance(instance_id: str, request: Request, annotate: bool = True):
    pl = _pl(request)
    md = instance_to_markdown(pl.store.get_instance(instance_id), pl.catalog, annotate=annotate)
    return PlainTextResponse(md, media_type="text/markdown; charset=utf-8")


# ---------------------------------------------------------------- 对话轮次
@router.post("/instances/{instance_id}/turns")
def post_turn(instance_id: str, request: Request, text: Optional[str] = Form(None),
              mode: Optional[Mode] = Form(None), scenario_turn: Optional[int] = Form(None),
              audio: Optional[UploadFile] = File(None)):
    pl = _pl(request)
    audio_bytes = None
    if audio is not None:
        audio_bytes = audio.file.read(MAX_UPLOAD + 1)
        if len(audio_bytes) > MAX_UPLOAD:
            raise HTTPException(413, "音频超过 10MB")
    hint = None
    if scenario_turn is not None and audio_bytes is None:
        inst = pl.store.get_instance(instance_id, with_turns=False)
        if inst.scenario_id:
            line = pl.catalog.scenario(inst.scenario_id).line(scenario_turn)
            if line is not None:
                hint = line.voice_hint
                text = text or line.user
    turn = pl.run_turn(instance_id, text=text, audio=audio_bytes, voice_hint=hint, mode=mode)
    return _turn_out(turn)


@router.post("/turns/{turn_id}/regenerate")
def regenerate(turn_id: str, overrides: Overrides, request: Request):
    return _variant_out(_pl(request).regenerate(turn_id, overrides))


class SelectIn(BaseModel):
    variant_id: str


@router.post("/turns/{turn_id}/select")
def select_variant(turn_id: str, body: SelectIn, request: Request):
    _pl(request).store.select_variant(turn_id, body.variant_id)
    return {"ok": True}


# ---------------------------------------------------------------- 语音与评分
class SpeechIn(BaseModel):
    script: Optional[SpeechScript] = None  # 用户编辑过的配音脚本；不传则用配音导演的结果


@router.get("/variants/{variant_id}/script")
def speech_script(variant_id: str, request: Request):
    return _pl(request).get_script(variant_id).model_dump()


@router.post("/variants/{variant_id}/speech")
def speech(variant_id: str, body: SpeechIn, request: Request):
    v, info = _pl(request).synthesize(variant_id, body.script)
    return {"variant": _variant_out(v), "audio_url": _audio_url(v.audio_path), "render": info}


class RatingIn(BaseModel):
    scores: dict[str, float]
    notes: str = ""
    rater: str = "human"


@router.post("/variants/{variant_id}/rating")
def rate(variant_id: str, body: RatingIn, request: Request):
    pl = _pl(request)
    pl.store.get_variant(variant_id)
    rating = Rating(id=new_id("r"), variant_id=variant_id, rater="llm" if body.rater == "llm" else "human",
                    scores=body.scores, notes=body.notes)
    return pl.store.add_rating(rating).model_dump()


# ---------------------------------------------------------------- 记忆（对用户透明、可编辑）
@router.get("/instances/{instance_id}/memory")
def memory_view(instance_id: str, request: Request):
    return _pl(request).memory.view(instance_id)


@router.get("/instances/{instance_id}/memory/log")
def memory_log(instance_id: str, request: Request, limit: int = 200):
    pl = _pl(request)
    pl.store.get_instance(instance_id, with_turns=False)
    return pl.store.memory_log(instance_id, limit=limit)


class MemoryIn(BaseModel):
    kind: str = "profile"
    content: str
    pinned: bool = False


@router.post("/instances/{instance_id}/memory")
def memory_add(instance_id: str, body: MemoryIn, request: Request):
    pl = _pl(request)
    inst = pl.store.get_instance(instance_id, with_turns=False)
    if inst.memory_mode == "window":
        raise HTTPException(400, "这个实例使用“仅最近原文”的记忆模式（对照组），不保存长期记忆")
    try:
        return pl.memory.add_manual(instance_id, kind=body.kind, content=body.content, pinned=body.pinned).model_dump()
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.post("/instances/{instance_id}/memory/consolidate")
def memory_consolidate(instance_id: str, request: Request):
    return _pl(request).memory.consolidate(instance_id)


class MemoryPatch(BaseModel):
    content: Optional[str] = None
    pinned: Optional[bool] = None
    importance: Optional[int] = None
    status: Optional[str] = None
    kind: Optional[str] = None
    event_date: Optional[str] = None


@router.patch("/memories/{memory_id}")
def memory_patch(memory_id: str, body: MemoryPatch, request: Request):
    try:
        return _pl(request).memory.edit(memory_id, **body.model_dump(exclude_none=True)).model_dump()
    except ValueError as e:
        raise HTTPException(400, str(e)) from e


@router.delete("/memories/{memory_id}")
def memory_delete(memory_id: str, request: Request):
    return _pl(request).memory.edit(memory_id, status="deleted").model_dump()


# ---------------------------------------------------------------- TTS 受控比较与盲听
@router.get("/tts/comparisons")
def comparisons(request: Request):
    return _pl(request).store.list_comparisons()


@router.get("/tts/comparisons/{comparison_id}")
def comparison(comparison_id: str, request: Request, reveal: bool = False, rater: str = ""):
    """盲听视图：同一条文字的样本按评分人打乱顺序，标为 A/B/C…；reveal=true 时显示引擎和指标。"""
    data = _pl(request).store.get_comparison(comparison_id)
    items: dict[int, dict] = {}
    for smp in data["samples"]:
        if smp["error"] or not smp["audio_path"]:
            continue
        it = items.setdefault(smp["item_idx"], {"item_idx": smp["item_idx"], "text": smp["text"], "samples": []})
        out = {"id": smp["id"], "audio_url": _audio_url(smp["audio_path"])}
        if reveal:
            out.update(engine=smp["engine"], voice_id=smp["voice_id"], director=smp["director"],
                       metrics=smp["metrics"], render=smp["render"])
        it["samples"].append(out)
    for it in items.values():
        random.Random(f"{comparison_id}:{rater}:{it['item_idx']}").shuffle(it["samples"])
        for i, smp in enumerate(it["samples"]):
            smp["label"] = chr(ord("A") + i)
    return {"id": data["id"], "name": data["name"], "config": data["config"] if reveal else {},
            "items": [items[k] for k in sorted(items)]}


class ListenIn(BaseModel):
    rater: str
    scores: dict[str, float]
    best: bool = False
    notes: str = ""


@router.post("/tts/samples/{sample_id}/rating")
def listen_rate(sample_id: str, body: ListenIn, request: Request):
    if not body.rater.strip():
        raise HTTPException(400, "请填写评分人")
    rid = _pl(request).store.add_listen_rating(sample_id, body.rater.strip()[:40], body.scores, body.best, body.notes)
    return {"id": rid}


@router.get("/tts/comparisons/{comparison_id}/ratings")
def listen_ratings(comparison_id: str, request: Request):
    return _pl(request).store.listen_ratings(comparison_id)

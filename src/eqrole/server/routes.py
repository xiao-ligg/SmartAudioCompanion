"""HTTP API。所有业务逻辑在 Pipeline / MemoryManager 中，这里只做参数解析与序列化。

角色实例：创建后音色与基础设定不可修改（没有修改接口）；一个实例只有一条对话。
"""

from __future__ import annotations

from typing import Literal, Optional

import yaml
from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from ..agent.pipeline import Pipeline
from ..config import ModelControls
from ..llm.client import chat_model
from ..export.script import instance_to_markdown
from ..schemas import INTENT_LABELS, LLMBinding, MemoryMode, Overrides, RoleCard, Scenario, SpeechScript, TTSBinding

router = APIRouter()
MAX_UPLOAD = 10 * 1024 * 1024


def _pl(request: Request) -> Pipeline:
    return request.app.state.pipeline


def _audio_url(name: Optional[str]) -> Optional[str]:
    return f"/audio/{name}" if name else None


def _variant_out(v) -> dict:
    d = v.model_dump()
    d["audio_url"] = _audio_url(v.audio_path)
    d["parts"] = [p.model_dump() for p in v.bubbles()]  # 旧数据也按一条消息返回
    d["audio_urls"] = [_audio_url(a.audio_path) if (a := v.part_audio(i)) else None for i in range(len(d["parts"]))]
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
        "input_rules": s.input_rules,
        # source=ui：使用界面保存的设置（runtime/model-controls.json），覆盖 .env；env 是 .env 里的值
        "model_controls": {"source": _pl(request).controls_source, "env": _pl(request).env_controls.model_dump()},
        # Gemini 只在创建实例时选用（演示与人工评测）；usage 是今天的调用次数和 token 数
        "gemini": {"configured": bool(s.gemini_api_key), "model": s.gemini_model, "proxy": bool(s.gemini_proxy),
                   "usage": _pl(request).gemini_usage.snapshot() if s.gemini_api_key else None},
        "embed_provider": s.embed_provider if s.dashscope_api_key else "hash",
        "memory": {"recent_turns": s.recent_turns, "episode_gap_min": s.episode_gap_min,
                   "segment_turns": s.segment_turns},
        "models": {"llm": s.llm_model, "analyze": s.analyze_model, "asr": s.asr_model,
                   "memory": s.memory_model, "embed": s.embed_model, "director": s.director_model,
                   "qwen_tts": s.qwen_tts_model,
                   "ser": s.ser_model if s.ser_provider != "none" else None,
                   "guard": s.guard_model if s.guard_provider == "qwen3guard" else (
                       s.guard_llm_model if s.guard_provider == "llm" else None)},
    }


@router.put("/model-controls")
def update_model_controls(body: ModelControls, request: Request):
    try:
        _pl(request).set_model_controls(body)
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        raise HTTPException(503, f"模型设置未生效：{exc}") from exc
    return health(request)


@router.delete("/model-controls")
def reset_model_controls(request: Request):
    """恢复为 .env 的设置，并删除界面保存的设置。"""
    try:
        _pl(request).reset_model_controls()
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        raise HTTPException(503, f"模型设置未恢复：{exc}") from exc
    return health(request)


@router.get("/roles")
def roles(request: Request):
    pl = _pl(request)
    return [*pl.catalog.roles.values(), *pl.store.custom_roles()]


class CustomRoleIn(RoleCard):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    id: str = ""  # 导入时允许携带原卡 id，保存时分配本地 id
    name: str = Field(min_length=1, max_length=80)
    identity: str = Field(min_length=1, max_length=500)
    persona: str = Field(min_length=1, max_length=4000)


@router.post("/roles", status_code=201)
def create_role(body: CustomRoleIn, request: Request):
    return _pl(request).store.create_custom_role(body)


@router.post("/roles/import", status_code=201)
def import_role(request: Request, file: UploadFile = File(...)):
    limit = 128 * 1024
    raw = file.file.read(limit + 1)
    if len(raw) > limit:
        raise HTTPException(413, "角色卡文件超过 128 KB")
    try:
        card = CustomRoleIn.model_validate(yaml.safe_load(raw.decode("utf-8-sig")))
    except (UnicodeError, yaml.YAMLError, RecursionError):
        raise HTTPException(422, "请提供 UTF-8 编码的 YAML 或 JSON 角色卡") from None
    except ValidationError as exc:
        fields = "、".join(".".join(map(str, err["loc"])) or "角色卡" for err in exc.errors()[:6])
        raise HTTPException(422, f"请检查角色卡字段：{fields}") from None
    return _pl(request).store.create_custom_role(card)


@router.get("/scenarios")
def scenarios(request: Request):
    out = []
    for s in _pl(request).catalog.scenarios.values():
        d = s.model_dump()
        d["script"] = [line.model_dump() for line in s.script()]
        out.append(d)
    return out


class ScenarioIn(Scenario):
    model_config = ConfigDict(str_strip_whitespace=True, extra="forbid")
    id: str = ""
    title: str = Field(min_length=1, max_length=100)
    category: str = Field(default="mixed", min_length=1)

    @model_validator(mode="before")
    @classmethod
    def discard_legacy_role_ids(cls, data):
        if isinstance(data, dict) and "role_ids" in data:
            return {k: v for k, v in data.items() if k != "role_ids"}
        return data

    @model_validator(mode="after")
    def validate_lines(self):
        lines = self.script()
        if len(lines) > 100 or any(not line.turn.user.strip() for line in lines):
            raise ValueError("示例台词最多 100 句，每句至少一个非空白字符")
        return self


@router.post("/scenarios", status_code=201)
def create_scenario(body: ScenarioIn, request: Request):
    pl = _pl(request)
    _, scenario = pl.store.save_materials(None, body)
    return scenario


class StudioMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=5000)


class StudioRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    kind: Literal["role", "scenario", "pair"]
    prompt: str = Field(min_length=1, max_length=2400)
    history: list[StudioMessage] = Field(default_factory=list, max_length=8)


class MaterialPair(BaseModel):
    role: CustomRoleIn
    scenario: ScenarioIn


@router.post("/studio/generate", status_code=201)
def generate_material(body: StudioRequest, request: Request):
    pl = _pl(request)
    kind = body.kind
    role_format = '{"name":"角色名","identity":"身份","persona":"性格、动机与待人方式","background":"爱好与经历","speaking_style":["措辞与节奏"],"supported_tasks":["能提供的具体帮助"],"boundaries":["边界"],"fallback_lines":{"task_scope":["简短婉拒"]},"catchphrases":[],"sample_lines":[]}'
    scene_format = '{"title":"情境名","category":"类别","background":"对话发生的时间、地点和事件","goal":"可自然探索的话题"}'
    shape = {"role": role_format, "scenario": scene_format, "pair": '{"role":' + role_format + ',"scenario":' + scene_format + '}'}[kind]
    system = ("你是课程项目的角色与情境编剧。根据用户最新要求和最近的创作记录，创作可直接使用的中文材料。"
              "角色应有清晰的虚构身份和边界。情境用于即兴语音聊天，请给出具体背景，给用户留出自由发挥的空间。"
              "用性格、选择和待人方式体现个性。爱好和经历放在 background，能力只写能提供什么帮助。"
              "仅当创作要求明确指定口头禅或示例台词时，把它们分别放进 catchphrases 或 sample_lines，其他情况下这两个数组留空。"
              "supported_tasks 每项只写一条动宾短语，不附演示台词、引号内举例或括注。只有用户点名要求擅长类比时，才把类比列为能力。"
              "各字段各写一次，不要在 persona、能力、婉拒台词里重复编入口号、拟声词或比喻范例。用户指定的表达特点仍应保留。"
              '仅当用户明确要求示例台词时，可加入 turns 数组，每项形如 {"user":"示例说法"}。'
              "声音线索只能作为不确定的判断。"
              "若同时生成两项，确保情境适合新角色。只返回 JSON，字段结构为 " + shape)
    messages = [{"role": "system", "content": system}, *[m.model_dump() for m in body.history],
                {"role": "user", "content": body.prompt}]
    draft = chat_model(pl.llm, messages, {"role": CustomRoleIn, "scenario": ScenarioIn, "pair": MaterialPair}[kind],
                       model=pl.settings.llm_model, temperature=0.7)
    role = draft.role if kind == "pair" else draft if kind == "role" else None
    scene = draft.scenario if kind == "pair" else draft if kind == "scenario" else None
    role, scene = pl.store.save_materials(role, scene)
    return {"role": role, "scenario": scene}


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


@router.get("/tts/voices")
def tts_voices(request: Request):
    pl = _pl(request)
    registry = pl.tts.registry
    return {e.id: registry.voice_options(e.id) for e in registry.engines.values()
            if not e.dev or pl.settings.tts_show_dev_engines}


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
    llm: Optional[LLMBinding] = None  # 各环节用千问还是 Gemini；不传则全部千问
    memory_mode: MemoryMode = "layered"
    scenario_id: Optional[str] = None
    tags: list[str] = []
    intro: str = ""


def _instance_out(inst, with_turns: bool = True) -> dict:
    d = inst.model_dump(exclude={"turns", "canary"})
    if with_turns:
        d["turns"] = [_turn_out(t) for t in inst.turns]
    return d


@router.post("/instances")
def create_instance(body: InstanceIn, request: Request):
    pl = _pl(request)
    inst = pl.create_instance(body.card_id, label=body.label, tts=body.tts, llm=body.llm,
                              memory_mode=body.memory_mode, scenario_id=body.scenario_id, tags=body.tags,
                              intro=body.intro)
    return _instance_out(inst, with_turns=False)


@router.get("/instances")
def list_instances(request: Request, tag: Optional[str] = None, scenario_id: Optional[str] = None):
    return _pl(request).store.list_instances(tag=tag, scenario_id=scenario_id)


@router.get("/instances/{instance_id}")
def get_instance(instance_id: str, request: Request):
    pl = _pl(request)
    return _instance_out(pl.store.get_instance(instance_id))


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
              scenario_turn: Optional[int] = Form(None),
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
            if line is not None and (not text or text.strip() == line.user.strip()):
                hint = line.voice_hint
                text = text or line.user
    turn = pl.run_turn(instance_id, text=text, audio=audio_bytes, voice_hint=hint)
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


# ---------------------------------------------------------------- 语音
class SpeechIn(BaseModel):
    script: Optional[SpeechScript] = None  # 用户编辑过的配音脚本；不传则用配音导演的结果
    part: Optional[int] = None  # 只合成第几条消息（从 0 开始）；不传则依次合成全部


@router.get("/variants/{variant_id}/script")
def speech_script(variant_id: str, request: Request):
    return _pl(request).get_script(variant_id).model_dump()


@router.post("/variants/{variant_id}/speech")
def speech(variant_id: str, body: SpeechIn, request: Request):
    v, info = _pl(request).synthesize(variant_id, body.script, part=body.part)
    out = _variant_out(v)
    url = out["audio_urls"][body.part] if body.part is not None else out["audio_url"] or out["audio_urls"][0]
    return {"variant": out, "audio_url": url, "part": body.part, "render": info}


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
        raise HTTPException(400, "这个实例使用“仅最近原文”的记忆模式，不保存长期记忆")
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

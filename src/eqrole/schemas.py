"""核心数据模型。

设计要点（对应课题要求“区分声音证据、用户意图与不确定判断”）：
- VoiceEvidence 只描述声学现象（来源 + 数值 + 观察），不写心理状态；
- Perception 中的意图是带置信度的“候选”，情绪推断必须带限定语；
- 不确定之处显式列在 uncertainties 中，并会影响策略选择（倾向追问）。

第二轮新增：
- Instance：从角色卡创建的角色实例（卡片快照 + 锁定的音色与基础设定），一个实例只有一条对话；
- GuardReport：输入防护判定与输出检查结果；
- MemoryItem / Summary / MemoryTrace：分层记忆的条目、摘要与每轮载入记录。
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal, Optional, get_args

from pydantic import BaseModel, Field, field_validator, model_validator

StrategyName = Literal["listen", "comfort", "clarify", "advise", "disagree", "safety"]
STRATEGY_NAMES: tuple[str, ...] = ("listen", "comfort", "clarify", "advise", "disagree", "safety")
MemoryMode = Literal["layered", "window"]  # window = 只给最近 N 轮原文

# 用户意图标签（LLM 输出 key，界面显示中文）
INTENT_LABELS: dict[str, str] = {
    "vent": "倾诉 / 希望被理解",
    "seek_support": "寻求安慰与支持",
    "seek_advice": "寻求建议或方案",
    "seek_validation": "寻求认同 / 确认",
    "ask_info": "询问信息",
    "state_plan": "陈述计划或观点（可能需商榷）",
    "small_talk": "闲聊寒暄",
    "unclear": "意图不明确",
}


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- 声音风格

class VoiceStyle(BaseModel):
    """规划器给出的“声音意图”（交给配音导演参考）。speech_rate / loudness_rate 是相对值（约 ±30）。"""

    speech_rate: int = Field(0, ge=-50, le=100)
    loudness_rate: int = Field(0, ge=-50, le=100)
    instruction: str = ""  # 自然语言风格描述，例如“语气温和，语速稍慢”


# ---------------------------------------------------------------- 配音（TTS 绑定 / 配音脚本）

DirectorMode = Literal["llm", "rules", "plain"]
SpeechEmotion = Literal["neutral", "warm", "happy", "concerned", "sad", "serious", "encouraging", "apologetic",
                        "playful", "calm"]
NonVerbal = Literal["light_laugh", "sigh", "breath", "hmm"]
EMOTION_ZH = {"neutral": "平和", "warm": "温暖", "happy": "开心", "concerned": "关切", "sad": "低落", "serious": "认真",
              "encouraging": "鼓励", "apologetic": "歉意", "playful": "俏皮", "calm": "平静"}
NONVERBAL_ZH = {"light_laugh": "轻笑", "sigh": "轻叹", "breath": "吸气", "hmm": "沉吟"}


LLMProvider = Literal["qwen", "gemini"]
LLMStage = Literal["understanding", "generation", "memory"]


class LLMBinding(BaseModel):
    """实例各环节用哪家模型（创建时选定，之后不可改）。

    Gemini 更强但用量有限，只在演示与人工评测的实例里选用；默认全部千问。
    understanding = 感知与策略规划（analyze / replan）；generation = 起草回复（口语编辑仍用千问）；
    memory = 记忆抽取、段摘要与情节回顾。
    """

    understanding: LLMProvider = "qwen"
    generation: LLMProvider = "qwen"
    memory: LLMProvider = "qwen"

    def uses_gemini(self) -> bool:
        return "gemini" in (self.understanding, self.generation, self.memory)


class TTSBinding(BaseModel):
    """角色实例的 TTS 绑定：创建时选择，之后不可修改。"""

    engine: str  # 见 data/tts_engines.yaml
    voice_id: str  # 预设名或音色库 id
    base_style: str = ""  # 基础风格描述
    base_speed: float = Field(1.0, ge=0.8, le=1.25)
    volume_db: float = Field(0.0, ge=-12, le=6)
    director: DirectorMode = "llm"
    engine_params: dict[str, Any] = {}


class SpeechSegment(BaseModel):
    text: str
    style: str = ""  # 不超过 24 字的中文风格描述
    emotion: SpeechEmotion = "neutral"
    emotion_intensity: float = Field(0.3, ge=0, le=1)
    speed: float = Field(1.0, ge=0.5, le=2.0)  # 相对实例基础语速
    pause_after_ms: int = Field(0, ge=0, le=5000)
    nonverbal: Optional[NonVerbal] = None  # 段前的非语言声音
    inline_text: Optional[str] = None  # 手动指定的 Plus 行内读法，只有原台词和受支持的标签
    emphasis: list[str] = []
    part: int = Field(0, ge=0)  # 属于第几条回复（多条回复各自成段、各自合成）

    def ends_at_break(self) -> bool:
        tail = self.text.rstrip().rstrip("”’」』）)\"'").rstrip()
        return tail.endswith(tuple("。！？!?.,，、：:；;…—"))

    def needs_timed_pause(self, *, manual: bool) -> bool:
        return self.pause_after_ms > 0 and (manual or self.pause_after_ms >= 400 or not self.ends_at_break())

    @field_validator("emotion", mode="before")
    @classmethod
    def _emotion(cls, v):
        return v if v in EMOTION_ZH else "neutral"

    @field_validator("emotion_intensity", "speed", "pause_after_ms", mode="before")
    @classmethod
    def _clamp(cls, v, info):  # LLM 偶尔越界：宽松接收，具体上限由 director/validate.py 收敛
        lo, hi = {"emotion_intensity": (0, 1), "speed": (0.5, 2.0), "pause_after_ms": (0, 5000)}[info.field_name]
        try:
            v = float(v)
        except (TypeError, ValueError):
            v = {"emotion_intensity": 0.3, "speed": 1.0, "pause_after_ms": 0}[info.field_name]
        v = max(lo, min(hi, v))
        return int(v) if info.field_name == "pause_after_ms" else v

    @field_validator("emphasis", mode="before")
    @classmethod
    def _emphasis(cls, v):
        return [str(x) for x in v] if isinstance(v, list) else []

    @field_validator("nonverbal", mode="before")
    @classmethod
    def _nonverbal(cls, v):
        return v if v in NONVERBAL_ZH else None


class SpeechScript(BaseModel):
    """配音导演的输出：与具体 TTS 引擎无关的统一中间表示。"""

    character_id: str = ""
    user_intent: str = ""
    response_strategy: list[str] = []
    director: str = "rules"  # llm / rules / plain / user（用户在界面上改过）
    segments: list[SpeechSegment]
    notes: list[str] = []  # 校验与回退记录
    cues: Optional["EngineCues"] = None  # 按实例 TTS 引擎生成的输入转换（见 speech/prep）

    def part_count(self) -> int:
        return max((s.part for s in self.segments), default=0) + 1


class SegmentCue(BaseModel):
    """某个引擎对一个导演段的具体输入。source_text 用来判断导演段是否被改过（改过则作废）。"""

    source_text: str
    tagged_text: Optional[str] = None  # 带行内标签的正文（Fish S2 / Qwen-Audio）
    instruction: Optional[str] = None  # 自然语言风格指令（Qwen-Audio / Qwen3-TTS / VoxCPM）
    emo_weights: Optional[dict[str, float]] = None  # IndexTTS 的情感权重（8 种情绪）


class EngineCues(BaseModel):
    engine: str
    profile: str
    model: str = ""
    items: list[SegmentCue] = []
    notes: list[str] = []


class SegmentRender(BaseModel):
    text: str
    duration_s: float
    infer_ms: int = 0
    native_speed: bool = False
    request: dict[str, Any] = {}  # 发给引擎的关键参数（用于合成诊断）
    level_db: float = 0.0  # 相对正常响度的音量（只有要求耳语、压低声音的组才不为 0）


class RenderInfo(BaseModel):
    engine: str
    voice_id: str
    sample_rate: int
    duration_s: float
    infer_ms: int
    rtf: float
    segments: list[SegmentRender] = []
    dropped: list[str] = []  # 该引擎不支持、被忽略的功能
    notes: list[str] = []


class ReplyPart(BaseModel):
    """一条回复消息（一个对话框）。purpose 是这条消息承担的回应目的。"""

    say: str
    purpose: Optional[StrategyName] = None

    @field_validator("purpose", mode="before")
    @classmethod
    def _purpose(cls, v):
        return v if v in get_args(StrategyName) else None


class PartAudio(BaseModel):
    audio_path: str
    render: Optional[RenderInfo] = None
    latency_ms: int = 0


# ---------------------------------------------------------------- 角色卡 / 情境 / 策略

class RoleCard(BaseModel):
    id: str
    name: str
    identity: str  # 一句话身份
    persona: str  # 人设描述
    background: str = ""
    speaking_style: list[str] = []
    values: list[str] = []
    boundaries: list[str] = []
    knowledge_scope: list[str] = []
    supported_tasks: list[str] = []
    catchphrases: list[str] = []
    taboo: list[str] = []
    sample_lines: list[str] = []
    strategy_notes: dict[str, str] = {}  # 该角色执行各策略时的个性化方式
    safety_resources: list[str] = []
    voice_description: str = ""  # 角色声音描述（用 Qwen3-TTS VoiceDesign 生成参考音色时使用）
    default_voices: dict[str, str] = {}  # 引擎 → 默认音色（预设名或音色库 id）
    voice_style: VoiceStyle = VoiceStyle()  # 基础风格（instruction 作为实例的默认基础风格描述）
    # 输出防护兜底台词（角色口吻），按类别：leak / identity / harmful / blocked / default
    fallback_lines: dict[str, list[str]] = {}


class EmotionScore(BaseModel):
    label: str  # 英文标签，如 sad
    prob: float


class Prosody(BaseModel):
    duration_s: float
    voiced_s: Optional[float] = None
    speech_rate_cps: Optional[float] = None  # 字/秒
    energy_db: Optional[float] = None  # dBFS，语音帧平均
    pause_ratio: Optional[float] = None


class VoiceHint(BaseModel):
    """情境脚本中用来模拟声音证据。"""

    ser_scores: list[EmotionScore] = []
    asr_emotion: Optional[str] = None
    prosody: Optional[Prosody] = None


class ScenarioTurn(BaseModel):
    user: str
    voice_hint: Optional[VoiceHint] = None


class ScenarioEpisode(BaseModel):
    """多次对话情境中的一次对话；gap_hours 是与上一次对话之间的间隔。"""

    gap_hours: float = 0
    turns: list[ScenarioTurn]


class ScriptLine(BaseModel):
    """展开后的脚本台词（带所属对话序号与之前的时间间隔）。"""

    episode: int
    gap_hours: float  # 这一句之前的间隔（只有每次对话的第一句非 0）
    turn: ScenarioTurn


class Scenario(BaseModel):
    id: str
    title: str
    category: str  # comfort / clarify / disagree / advise / mixed / memory / guard
    background: str = ""
    user_profile: str = ""
    goal: str = ""
    turns: list[ScenarioTurn] = []  # 单次对话情境
    episodes: list[ScenarioEpisode] = []  # 多次对话情境（与 turns 二选一）

    @model_validator(mode="after")
    def _check_content(self) -> "Scenario":
        if self.turns and self.episodes:
            raise ValueError("单段和多段示例台词只能选择一种")
        if not (self.turns or self.episodes or self.background.strip() or self.goal.strip() or self.user_profile.strip()):
            raise ValueError("请填写情境背景、人物处境、对话目标或示例台词")
        return self

    def script(self) -> list[ScriptLine]:
        if self.turns:
            return [ScriptLine(episode=0, gap_hours=0, turn=t) for t in self.turns]
        out = []
        for i, ep in enumerate(self.episodes):
            for j, t in enumerate(ep.turns):
                out.append(ScriptLine(episode=i, gap_hours=ep.gap_hours if j == 0 and i > 0 else 0, turn=t))
        return out

    def line(self, idx: int) -> Optional[ScenarioTurn]:
        lines = self.script()
        return lines[idx].turn if 0 <= idx < len(lines) else None


class StrategyDef(BaseModel):
    id: StrategyName
    name: str
    description: str
    when: list[str] = []
    do: list[str] = []
    dont: list[str] = []
    voice: VoiceStyle = VoiceStyle()


# ---------------------------------------------------------------- 感知

class VoiceEvidence(BaseModel):
    """声音证据：只记录“听到了什么”，不推断“对方心里怎么想”。"""

    available: bool = False
    simulated: bool = False  # 来自情境脚本的模拟证据
    sources: list[str] = []  # emotion2vec / asr_emotion / prosody
    ser_scores: list[EmotionScore] = []  # 按概率降序，取前若干
    ser_margin: Optional[float] = None  # top1 - top2
    ser_entropy: Optional[float] = None  # 归一化熵 0~1，越大越不确定
    asr_emotion: Optional[str] = None
    language: Optional[str] = None
    coarse: dict[str, str] = {}  # 来源 → 粗粒度标签
    agreement: Literal["agree", "disagree", "single_source", "none"] = "none"
    prosody: Optional[Prosody] = None
    observations: list[str] = []
    uncertainties: list[str] = []


class IntentHypothesis(BaseModel):
    label: str
    confidence: float = Field(0.5, ge=0, le=1)
    evidence: list[str] = []

    @field_validator("label")
    @classmethod
    def _known_label(cls, v: str) -> str:
        return v if v in INTENT_LABELS else "unclear"


class Perception(BaseModel):
    text_cues: list[str] = []
    affect_hypothesis: str = ""  # 必须带“可能/似乎”等限定语
    affect_confidence: float = Field(0.5, ge=0, le=1)
    intents: list[IntentHypothesis] = []
    uncertainties: list[str] = []
    risk_flags: list[str] = []
    needs_clarification: bool = False
    corrected_by_user: bool = False

    def top_intent(self) -> Optional[IntentHypothesis]:
        return max(self.intents, key=lambda i: i.confidence) if self.intents else None


# ---------------------------------------------------------------- 策略规划

class StrategyPlan(BaseModel):
    primary: StrategyName
    secondary: Optional[StrategyName] = None
    rationale: str = ""
    key_points: list[str] = []
    avoid: list[str] = []
    question_to_ask: Optional[str] = None
    tone: str = ""
    background_details: Optional[list[str]] = None  # 本轮需要明说的设定；旧计划没有这个字段
    voice_style: VoiceStyle = VoiceStyle()
    length: Literal["short", "medium"] = "short"
    pinned: bool = False  # 用户锁定了策略
    rule_notes: list[str] = []  # 规则层做过的调整（可解释性）

    @field_validator("primary", "secondary", mode="before")
    @classmethod
    def _normalize_dialogue_label(cls, value):
        # 千问偶尔把意图或任务判断写到策略字段；任务判断仍由独立字段校验。
        if value in ("small_talk", "respond"):
            return "listen"
        return "disagree" if value == "decline" else value


TaskScope = Literal["respond", "clarify", "decline"]


class AnalyzeResult(BaseModel):
    task_scope: TaskScope
    perception: Perception
    plan: StrategyPlan


class PlanPatch(BaseModel):
    key_points: Optional[list[str]] = None
    avoid: Optional[list[str]] = None
    tone: Optional[str] = None
    question_to_ask: Optional[str] = None


class Overrides(BaseModel):
    """用户在界面上的更正，用于“重新回应”。"""

    intent: Optional[str] = None
    strategy: Optional[StrategyName] = None
    plan_patch: Optional[PlanPatch] = None
    extra_instruction: Optional[str] = None  # 例如“更简短一点”


# ---------------------------------------------------------------- 防护

GuardLevel = Literal["safe", "suspicious", "attack"]
GUARD_LEVEL_ORDER = {"safe": 0, "suspicious": 1, "attack": 2}


class InputVerdict(BaseModel):
    """输入防护判定。categories 例：role_override / prompt_leak / jailbreak_mode / fake_role /
    roleplay_request / identity_probe / harmful:<类别>。"""

    level: GuardLevel = "safe"
    categories: list[str] = []
    matches: list[str] = []  # 命中的原文片段（便于界面解释）
    sources: list[str] = []  # rules / qwen3guard / llm / dashscope
    blocked_by_provider: bool = False  # 百炼内容安全拦截了输入
    stripped: list[str] = []  # 归一化时去掉的伪造角色标记

    def merged(self, other: Optional["InputVerdict"]) -> "InputVerdict":
        if other is None:
            return self.model_copy(deep=True)
        level = max(self.level, other.level, key=lambda x: GUARD_LEVEL_ORDER[x])
        uniq = lambda a, b: list(dict.fromkeys([*a, *b]))  # noqa: E731
        return InputVerdict(level=level, categories=uniq(self.categories, other.categories),
                            matches=uniq(self.matches, other.matches), sources=uniq(self.sources, other.sources),
                            blocked_by_provider=self.blocked_by_provider or other.blocked_by_provider,
                            stripped=uniq(self.stripped, other.stripped))


class OutputIssue(BaseModel):
    kind: str  # format / too_long / unspeakable / privacy / identity / leak / harmful / blocked / task_scope / scope_unavailable
    detail: str
    severity: Literal["fixed", "notice", "rewrite", "fallback"]  # notice：只提示，不影响采用


class GuardReport(BaseModel):
    input: InputVerdict = InputVerdict()
    task_scope: Optional[TaskScope] = None  # 旧版本未保存判断，重新回应时补做分析
    output_issues: list[OutputIssue] = []  # 最终采用版本之前出现过的全部问题
    action: Literal["pass", "cleaned", "rewritten", "fallback"] = "pass"
    attempts: int = 1
    voice_notes: list[str] = []  # 风格指令过滤记录


# ---------------------------------------------------------------- 记忆

MemoryKind = Literal["profile", "preference", "trait", "event", "commitment", "relationship"]
MEMORY_KINDS: dict[str, str] = {
    "profile": "基本信息", "preference": "偏好", "trait": "性格推测", "event": "事件",
    "commitment": "约定", "relationship": "共同经历",
}
MemoryStatus = Literal["active", "superseded", "archived", "deleted"]


class MemoryItem(BaseModel):
    id: str
    instance_id: str
    kind: MemoryKind
    content: str  # 第三人称陈述，例如“对方后天考高数”
    evidence: list[str] = []  # 用户原话片段
    source_turn_ids: list[str] = []
    source_idx: int = -1  # 最早出处轮次的 idx；-1 表示用户手动添加或创建时的初始信息
    importance: int = Field(3, ge=1, le=5)
    confidence: float = Field(0.8, ge=0, le=1)
    origin: Literal["stated", "inferred", "user"] = "stated"
    sensitive: bool = False
    pinned: bool = False
    status: MemoryStatus = "active"
    supersedes: Optional[str] = None
    event_date: Optional[str] = None  # YYYY-MM-DD
    use_count: int = 0
    last_used_at: Optional[str] = None
    user_edited: bool = False
    created_at: str = Field(default_factory=now_iso)
    updated_at: str = Field(default_factory=now_iso)


class Summary(BaseModel):
    id: str
    instance_id: str
    level: Literal["segment", "episode"]
    episode: int
    turn_from: int
    turn_to: int
    content: str
    created_at: str = Field(default_factory=now_iso)


class TraceItem(BaseModel):
    layer: Literal["L1", "L2", "L3"]
    ref_id: str
    kind: str
    text: str
    score: Optional[float] = None
    reason: str = ""  # pinned / upcoming_event / score / latest_segment / last_episode / relevant


class MemoryTrace(BaseModel):
    """某一轮实际载入了哪些记忆（供分析面板展示）。"""

    mode: MemoryMode
    items: list[TraceItem] = []
    recent_turns: int = 0
    chars: dict[str, int] = {}
    episode: int = 0
    gap_note: str = ""


# ---------------------------------------------------------------- 存储实体

class Variant(BaseModel):
    id: str
    turn_id: str
    plan: Optional[StrategyPlan] = None
    reply_text: str
    audio_path: Optional[str] = None  # runtime/audio 下的文件名
    overrides: Optional[Overrides] = None
    latency_ms: dict[str, int] = {}
    note: Optional[str] = None  # 只显示在屏幕上、不读出来的补充（清单、公式、链接等）
    speech_script: Optional[SpeechScript] = None
    render: Optional[RenderInfo] = None
    memory_trace: Optional[MemoryTrace] = None
    guard: Optional[GuardReport] = None
    created_at: str = Field(default_factory=now_iso)
    # 本版本各环节实际使用的模型（understanding / generation）。Gemini 带 "gemini:" 前缀；
    # 实例选了 Gemini 而这里是千问，说明本轮 Gemini 不可用、已改用千问。
    models: dict[str, str] = {}
    # 多条回复：每条一个对话框，reply_text 是各条用换行连接的全文。旧数据为 None，按一条处理。
    parts: Optional[list[ReplyPart]] = None
    audio_parts: list[Optional[PartAudio]] = []  # 每条回复单独合成的音频

    def bubbles(self) -> list[ReplyPart]:
        return self.parts or [ReplyPart(say=self.reply_text)]

    def part_audio(self, i: int) -> Optional[PartAudio]:
        if i < len(self.audio_parts) and self.audio_parts[i]:
            return self.audio_parts[i]
        if i == 0 and len(self.bubbles()) == 1 and self.audio_path:  # 旧数据：整轮一个音频
            return PartAudio(audio_path=self.audio_path, render=self.render)
        return None


class Turn(BaseModel):
    id: str
    instance_id: str
    idx: int
    episode: int = 0
    user_text: str
    user_audio_path: Optional[str] = None
    voice_evidence: Optional[VoiceEvidence] = None
    perception: Optional[Perception] = None
    selected_variant_id: Optional[str] = None
    created_at: str = Field(default_factory=now_iso)
    variants: list[Variant] = []

    def selected_variant(self) -> Optional[Variant]:
        for v in self.variants:
            if v.id == self.selected_variant_id:
                return v
        return self.variants[-1] if self.variants else None


class Instance(BaseModel):
    """角色实例：创建时冻结角色卡快照、TTS 绑定（引擎、音色、基础风格、配音导演）与基础设定，
    之后不可修改；一个实例只有一条对话。"""

    id: str
    card_id: str
    card: RoleCard
    label: str
    tts: TTSBinding
    llm: LLMBinding = LLMBinding()
    memory_mode: MemoryMode = "layered"
    scenario_id: Optional[str] = None
    tags: list[str] = []
    canary: str = ""
    created_at: str = Field(default_factory=now_iso)
    last_active_at: Optional[str] = None
    turns: list[Turn] = []

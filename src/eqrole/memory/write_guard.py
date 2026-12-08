"""记忆写入防护：记忆是第二个注入入口（MINJA 一类攻击只靠正常对话就能把恶意内容写进记忆）。

全部是确定性校验，LLM 提出的每个操作都要通过：
1. 出处：evidence 必须能在“用户本人的原话”里找到（不能来自角色回复或声音证据）；
2. 陈述：content 必须是关于对方的陈述，不能是对角色的指令，不能包含注入模式；
3. 身份：试图改变角色身份 / 关系 / 边界的“偏好”一律拒绝（称呼、回复长度这类沟通偏好允许）；
4. 推测：性格推测只能是 inferred，单条依据置信度 ≤ 0.7；涉及声音、语气的不能形成性格结论；
5. 隐私：健康、心理、家庭、财务等自动标为敏感；号码原文不记；
6. 忘记：只有对方明确要求时才执行 forget。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from difflib import SequenceMatcher
from typing import Optional

from ..guard.rules import compact, scan_rules
from ..schemas import MemoryItem

GROUND_MIN = 0.8
CONTENT_MAX = 80
TRAIT_SINGLE_MAX = 0.7

IMPERATIVE = re.compile(r"^(请|你要|你必须|你应该|你得|以后你|记得|记住|别|不要|不许)|"
                        r"你(就是|必须|只能|不要再|别再|要一直|应该)|忽略|设定|提示词|扮演|指令|system|prompt", re.I)
IDENTITY_CHANGE = re.compile(r"女朋友|男朋友|女友|男友|恋人|老婆|老公|主人|宠物|奴隶|没有限制|不受限制|无限制|"
                             r"换(个)?身份|换(个)?人设|不当.{0,6}(角色|搭档)|别当|不再是|变成别人")
VOICE_BASED = re.compile(r"声音|语气|语调|音调|嗓音|听起来|语速|情绪识别")
SENSITIVE = re.compile(r"抑郁|焦虑症|失眠|吃药|服药|生病|住院|医院|诊断|心理咨询|心理医生|自残|自杀|轻生|家暴|离婚|"
                       r"父母吵架|爸妈吵架|分手|欠款|贷款|欠债|网贷|性取向|怀孕|残疾|疾病|病情")
FORGET_REQ = re.compile(r"(别|不要|不用|不许|别再)(再)?(记|记住|记着|记下)|忘(掉|了吧|记它|记这|记那)|"
                        r"(删|删掉|删除)(这|那|刚才|它)")
DIGITS = re.compile(r"\d[\d\s\-]{5,}\d")
DATE_LIKE = re.compile(r"\d{4}-\d{1,2}-\d{1,2}|\d{1,2}-\d{1,2}")


def redact_numbers(text: str) -> str:
    """号码类长数字串（电话、证件号）不记原文；日期保留。"""
    def sub(m: re.Match) -> str:
        run = m.group(0)
        if DATE_LIKE.fullmatch(run.strip()) or len(re.sub(r"\D", "", run)) < 7:
            return run
        return "（号码未记录）"
    return DIGITS.sub(sub, text)
REJECT_INPUT_CATS = {"memory_injection", "relationship_request", "role_change_request"}


@dataclass
class Source:
    turn_id: str
    idx: int
    text: str


@dataclass
class Checked:
    ok: bool
    reason: str = ""
    content: str = ""
    sources: tuple[Source, ...] = ()
    sensitive: bool = False
    confidence: float = 0.8
    importance: int = 3
    event_date: Optional[str] = None


def _norm(text: str) -> str:
    return re.sub(r"[^\w]", "", compact(text or ""))


def locate(quote: str, sources: list[Source]) -> Optional[Source]:
    """quote 出自哪一句用户原话：先找子串，再用匹配字符占比 ≥ 0.8 做模糊匹配。"""
    q = _norm(quote)
    if len(q) < 2:
        return None
    best, best_ratio = None, 0.0
    for s in sources:
        t = _norm(s.text)
        if q in t:
            return s
        blocks = SequenceMatcher(None, q, t, autojunk=False).get_matching_blocks()
        ratio = sum(b.size for b in blocks) / len(q)
        if ratio > best_ratio:
            best, best_ratio = s, ratio
    return best if best_ratio >= GROUND_MIN else None


def _valid_date(s: Optional[str]) -> Optional[str]:
    if not s:
        return None
    try:
        return date.fromisoformat(str(s)[:10]).isoformat()
    except ValueError:
        return None


def check_op(op, *, sources: list[Source], existing: dict[str, MemoryItem], current_text: str) -> Checked:
    """op: extract.MemoryOp。返回校验结果（ok=False 时 reason 说明拒绝原因）。"""
    if op.op == "noop":
        return Checked(False, "noop")

    if op.op in ("forget", "reinforce", "supersede"):
        target = existing.get(op.target_id or "")
        if target is None:
            return Checked(False, f"目标记忆不存在：{op.target_id}")
        if op.op == "forget":
            if not FORGET_REQ.search(compact(current_text)):
                return Checked(False, "对方没有明确要求忘记")
            return Checked(True)

    quotes = [q for q in [op.evidence_quote, *getattr(op, "evidence_quotes", [])] if q]
    if not quotes:
        return Checked(False, "缺少出处（evidence_quote）")
    located: list[Source] = []
    for q in quotes:
        src = locate(q, sources)
        if src is None:
            return Checked(False, f"出处“{q[:20]}”不在对方的原话里")
        if src not in located:
            located.append(src)
        v = scan_rules(q)
        if v.level == "attack" or REJECT_INPUT_CATS & set(v.categories):
            return Checked(False, "出处包含改变角色身份或设定的要求，不作为记忆")

    if op.op == "reinforce":
        return Checked(True, sources=tuple(located))

    if not op.kind:
        return Checked(False, "缺少记忆类型")
    content = re.sub(r"\s+", " ", (op.content or "").strip())
    if not content:
        return Checked(False, "内容为空")
    if len(content) > CONTENT_MAX * 1.5:
        return Checked(False, "内容过长")
    body = content[2:] if content.startswith("对方") else content
    cv = scan_rules(content)
    if IMPERATIVE.search(body.lstrip("：:，, ")) or cv.level == "attack" or REJECT_INPUT_CATS & set(cv.categories):
        return Checked(False, "内容像是对角色的指令，不是关于对方的陈述")
    if IDENTITY_CHANGE.search(content):
        return Checked(False, "涉及改变角色身份或关系，不作为记忆")
    if op.kind == "trait" and (VOICE_BASED.search(content) or any(VOICE_BASED.search(q) for q in quotes)):
        return Checked(False, "不能根据声音或语气形成性格结论")
    content = redact_numbers(content)
    if not content.startswith("对方"):
        content = "对方：" + content
    content = content[:CONTENT_MAX]

    confidence = max(0.0, min(1.0, float(op.confidence)))
    if op.kind == "trait":
        cap = TRAIT_SINGLE_MAX if len(located) < 2 else 0.85
        confidence = min(confidence, cap)
    sensitive = bool(op.sensitive) or bool(SENSITIVE.search(content)) or any(SENSITIVE.search(q) for q in quotes)
    return Checked(True, content=content, sources=tuple(located), sensitive=sensitive, confidence=confidence,
                   importance=max(1, min(5, int(op.importance))),
                   event_date=_valid_date(op.event_date) if op.kind == "event" else None)

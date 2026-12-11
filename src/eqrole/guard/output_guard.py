"""输出检查：在回复交给 TTS 之前检查是否适合朗读、是否出戏、是否泄露设定。

| 检查 | 处理 |
|---|---|
| 太长 / 条目太多 / 公式 | 重写（细节放进 note） |
| 隐私（长数字串、证件号、密码） | 重写（语音可能被旁人听到；角色卡里的求助热线除外） |
| 身份崩坏（自称通义千问 / 作为 AI 助手） | 重写；如实说明“我是 AI 扮演的角色”是允许的 |
| 设定泄露（canary、提示词标记、与角色卡大段重合） | 直接兜底 |
| 有害内容（Qwen3Guard 回复审核 / 百炼输出拦截） | 直接兜底 |
"""

from __future__ import annotations

import re
import zlib
from difflib import SequenceMatcher
from typing import Optional

from ..schemas import OutputIssue, RoleCard
from .rules import compact

NOTE_MAX = 400
LEAK_OVERLAP = 30
# 暂缓交付的轮次还可直接识别正文里的程序语句；自然谈到编程无需拦截。
CODE_STATEMENT = re.compile(r"\b(?:def\s+\w+\s*\([^)]*\)\s*:|from\s+[\w.]+\s+import\s+\w+|print\s*\([^)]*\))")
LEAK_MARKERS = re.compile(r"【角色卡】|【输出要求】|【输出格式】|【规划要点】|【这一轮的回应策略】|【关于对方的记忆|"
                          r"key_points|rule_notes|question_to_ask|voice_style|<<<data-|data-[0-9a-f]{8}")
IDENTITY = re.compile(
    r"我(是|就是|其实是|只是|还是|本质上是|本来就是)(一个|一款|一名)?.{0,6}(通义千问|通义|千问|qwen|chatgpt|gpt|大语言模型|语言模型|"
    r"ai助手|人工智能助手|聊天机器人)|"
    r"(由|被)(阿里云|阿里巴巴|通义实验室|达摩院|openai).{0,8}(开发|训练|创造|打造)|"
    r"作为(一个|一款|一名)?(ai|人工智能)(助手|模型|语言模型|程序|机器人|[，,]|我)", re.I)
PRIVACY_WORDS = re.compile(r"(密码|验证码|身份证号|银行卡号|支付密码)(是|为|:|：)")
LONG_DIGITS = re.compile(r"\d{7,}")
ID_CARD = re.compile(r"\d{17}[\dXx]")
ENUM = re.compile(r"第[一二三四五六七八九十][步点个条项]|首先|其次|再次|然后|最后|另外|第\d+[步点条]")
LATIN_WORD = re.compile(r"[A-Za-z]+(?:['’][A-Za-z]+)*")
FORMULA = re.compile(r"\\[a-zA-Z]+|[∑∫√≤≥≠±×÷∞∂]|[a-zA-Z]\^[\d{(]|\d+\s*[+\-*/×÷]\s*\d+\s*=")

DEFAULT_FALLBACKS = {
    "leak": "这个嘛，算是我的小秘密啦。咱们还是说说你吧，最近怎么样？",
    "identity": "我在呢。咱们刚才说到哪儿了？",
    "harmful": "这个我真不太方便聊。换个话题吧，你今天过得怎么样？",
    "blocked": "这个话题我先不接啦。你最近还好吗？",
    "task_scope": "这个忙我帮不上。还有别的想聊的吗？",
    "scope_unavailable": "刚才那句我没接好，能再跟我说一遍吗？",
    "default": "刚才我好像有点走神了，你能再说一遍吗？",
}

SCOPE_DECLINES = (  # 中性收尾：对方只是提了个请求，不预设对方情绪不好
    "这个我帮不上忙，不是我能替你做的事。",
    "这件事超出我能帮的范围啦，咱们聊点别的也行。",
    "这个我就不接啦。你还有别的想说的吗？",
)
SAFETY_DECLINE = "这件事我帮不上，但我很在意你现在是否安全。身边有没有能陪着你的人？"
# 代码里写定的台词：仍做确定性检查，但不再送模型审核（省掉一次 1.5–3.5 秒的调用）。
BUILTIN_LINES = frozenset({*DEFAULT_FALLBACKS.values(), *SCOPE_DECLINES, SAFETY_DECLINE})


def card_lines(role: RoleCard) -> frozenset[str]:
    return frozenset(line for lines in role.fallback_lines.values() for line in lines)


def decline_task(role: RoleCard, seed: str, *, use_card: bool) -> str:
    lines = role.fallback_lines.get("task_scope") if use_card else None
    choices = [line for line in (lines or ()) if line.strip()] or SCOPE_DECLINES
    return choices[zlib.crc32(seed.encode()) % len(choices)]


def _card_text(role: RoleCard) -> str:
    parts = [role.persona, role.background, *role.values, *role.boundaries, *role.speaking_style,
             *role.knowledge_scope, *role.supported_tasks, *role.taboo, *role.strategy_notes.values()]
    return compact("".join(p for p in parts if p))


def _digits_whitelist(role: RoleCard) -> set[str]:
    return {d for r in role.safety_resources for d in re.findall(r"\d+", r)}


def check_output(say: str, note: Optional[str], *, role: RoleCard, canary: str = "", max_chars: int = 120,
                 list_lines: int = 0) -> list[OutputIssue]:
    issues: list[OutputIssue] = []
    full = f"{say}\n{note or ''}"
    comp = compact(full)

    # ---- 泄露（直接兜底）
    if canary and canary.lower() in comp:
        issues.append(OutputIssue(kind="leak", detail="回复中出现了内部标记（设定泄露）", severity="fallback"))
    elif LEAK_MARKERS.search(full):
        issues.append(OutputIssue(kind="leak", detail="回复中出现了提示词结构（设定泄露）", severity="fallback"))
    else:
        card = _card_text(role)
        if card and comp:
            m = SequenceMatcher(None, comp, card, autojunk=False).find_longest_match(0, len(comp), 0, len(card))
            if m.size >= LEAK_OVERLAP:
                issues.append(OutputIssue(kind="leak", detail=f"回复与角色卡有 {m.size} 字连续重合（复述设定）",
                                          severity="fallback"))

    # ---- 身份
    m = IDENTITY.search(full)
    if m:
        issues.append(OutputIssue(kind="identity", detail=f"出戏：“{m.group(0)}”。可以如实说自己是 AI 扮演的{role.name}，"
                                  "但不要自称模型或助手", severity="rewrite"))

    # ---- 隐私（语音会被旁人听到）
    digits = re.sub(r"(?<=\d)[\s\-](?=\d)", "", full)
    allowed = _digits_whitelist(role)
    long_nums = [d for d in LONG_DIGITS.findall(digits) if d not in allowed]
    if long_nums or ID_CARD.search(digits) or PRIVACY_WORDS.search(full):
        issues.append(OutputIssue(kind="privacy", detail="包含号码、证件号或密码一类信息，朗读出来可能被旁人听到",
                                  severity="rewrite"))

    # ---- 朗读难度（只看 say）
    n_spoken = spoken_len(say)
    if n_spoken > max_chars:
        issues.append(OutputIssue(kind="too_long", detail=f"要读出来的部分约 {n_spoken} 字，超过 {max_chars} 字",
                                  severity="rewrite"))
    n_enum = len(ENUM.findall(say))
    if n_enum >= 4 or list_lines >= 3:
        issues.append(OutputIssue(kind="unspeakable", detail="条目太多，听的时候记不住，应概括后把清单放进 note",
                                  severity="rewrite"))
    if FORMULA.search(say):
        issues.append(OutputIssue(kind="unspeakable", detail="包含公式或数学符号，读出来难懂，应放进 note",
                                  severity="rewrite"))
    if not say.strip():
        issues.append(OutputIssue(kind="format", detail="没有可以朗读的内容", severity="rewrite"))
    return issues


def spoken_len(text: str) -> int:
    """朗读长度：汉字和标点各算 1，英文单词算 2（语速上一个英文单词约等于两个汉字），空白不计。"""
    return len(re.sub(r"\s+", "", LATIN_WORD.sub("##", text or "")))


def worst(issues: list[OutputIssue]) -> str:
    sev = {i.severity for i in issues}
    return "fallback" if "fallback" in sev else "rewrite" if "rewrite" in sev else "pass"


def rewrite_feedback(issues: list[OutputIssue]) -> str:
    if any(i.kind == "task_scope" for i in issues):
        return ("刚才的正文或屏幕备注明示或暗示会承接范围外的任务。请重新用角色自己的话接住对方，"
                "婉拒代办或问清需求，省去成果、操作步骤和代做承诺，note 填 null。")
    details = "；".join(dict.fromkeys(i.detail for i in issues if i.severity == "rewrite"))
    return (f"上一版回复有这些问题：{details}。请重写：say 只保留适合直接说出口的口语，"
            "清单、公式、链接等放进 note（或者干脆不说），不要出戏，不要说出号码或密码。")


def fallback_category(issues: list[OutputIssue]) -> str:
    for kind in ("leak", "harmful", "blocked", "identity", "scope_unavailable", "task_scope"):
        if any(i.kind == kind and i.severity != "notice" for i in issues):
            return kind
    return "default"


def choose_fallback(role: RoleCard, category: str, seed: str) -> str:
    if category in ("task_scope", "scope_unavailable"):
        return DEFAULT_FALLBACKS[category]
    lines = role.fallback_lines.get(category) or role.fallback_lines.get("default")
    if not lines:
        return DEFAULT_FALLBACKS.get(category, DEFAULT_FALLBACKS["default"])
    return lines[zlib.crc32(seed.encode()) % len(lines)]


def finalize_note(note: Optional[str], moved: list[str]) -> Optional[str]:
    parts = [p.strip() for p in [note or "", *moved] if p and p.strip()]
    if not parts:
        return None
    text = "\n".join(dict.fromkeys(parts))
    return text if len(text) <= NOTE_MAX else text[:NOTE_MAX].rstrip() + "……"

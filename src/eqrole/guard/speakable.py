"""可朗读化：把模型输出整理成适合 TTS 直接朗读的一段话。

参考各家语音 Agent 的输出规范（LiveKit / Deepgram / Vapi / AssemblyAI）：TTS 会把 markdown 符号、
表情、括号里的动作描写读出来或读得很怪；网址、代码、表格听不懂。这里：
- 能自动修的直接修（去掉符号、表情、动作描写，合并换行）；
- 不适合朗读但有用的内容（代码、网址、表格）挪到屏幕上的文字卡片（note），不直接丢掉；
- 列表条目数量交给 output_guard 判断是否需要重写。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

CODE_BLOCK = re.compile(r"```[\s\S]*?(```|$)")
INLINE_CODE = re.compile(r"`([^`\n]+)`")
URL = re.compile(r"(https?://|www\.)[^\s，。！？、；：）)】」\"'<>]+", re.I)
EMAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)+")
TABLE_LINE = re.compile(r"^\s*\|.*\|\s*$", re.M)
HEADING = re.compile(r"^\s*#{1,6}\s*", re.M)
LIST_MARK = re.compile(r"^\s*(?:[-*•·▪◦]\s+|\d{1,2}[.)、]\s*|[（(]\d{1,2}[)）]\s*|[①②③④⑤⑥⑦⑧⑨⑩]\s*)", re.M)
BOLD = re.compile(r"(\*\*|__)(.+?)\1")
STAR_ACTION = re.compile(r"\*[^*\n]{1,15}\*")
ACTION_WORDS = ("笑|叹气|叹|微笑|点头|摇头|拍拍|拍|摸|抱|眨眼|挠头|耸肩|沉默|停顿|递|喝|捂脸|歪头|吐舌|叉腰|握拳|托腮|"
                "皱眉|挥手|摊手|扶额|轻声|小声|低头|抬头|看着|凑近|靠近|揉|伸懒腰|打哈欠|清嗓子")
PAREN_ACTION = re.compile(r"[（(][^（）()\n]{0,8}(?:%s)[^（）()\n]{0,6}[）)]" % ACTION_WORDS)
EMOJI = re.compile("[\U0001F000-\U0001FAFF\U00002600-\U000027BF\U00002B00-\U00002BFF\U0000FE0F\U0000200D"
                   "\U00002190-\U000021FF\U00003030\U0000303D\U00003297\U00003299]")
KAOMOJI = re.compile(r"[（(][^一-鿿A-Za-z0-9（）()\n，。！？,.!?]{2,12}[）)]|\^_\^|\^\^|QAQ|TAT|T_T|QwQ|"
                     r"[oO]rz|OTZ|>_<|=_=|-_-|\(\s*\)", re.I)
TRAILING_PUNCT = "。！？!?…，,；;：:～~"


@dataclass
class Speakable:
    say: str
    moved: list[str] = field(default_factory=list)  # 移到 note 的内容
    fixes: list[str] = field(default_factory=list)  # 做过的自动修正（中文描述）
    list_lines: int = 0  # 原文里的列表条目数


def _strip_quotes_and_name(t: str, role_name: str) -> str:
    t = re.sub(rf"^\s*[“\"「]?\s*{re.escape(role_name)}\s*[:：]\s*", "", t) if role_name else t
    t = t.strip()
    if len(t) >= 2 and t[0] in "“\"「『" and t[-1] in "”\"」』":
        t = t[1:-1]
    return t.strip()


def make_speakable(text: str, role_name: str = "") -> Speakable:
    t = _strip_quotes_and_name(text or "", role_name)
    out = Speakable(say="")

    def fix(desc: str) -> None:
        if desc not in out.fixes:
            out.fixes.append(desc)

    # 代码 / 表格 / 网址 / 邮箱 → note
    for m in CODE_BLOCK.finditer(t):
        out.moved.append(m.group(0).strip("`").strip())
    if CODE_BLOCK.search(t):
        t = CODE_BLOCK.sub("", t)
        fix("代码块移到了屏幕卡片")
    table = TABLE_LINE.findall(t)
    if table:
        out.moved.append("\n".join(x.strip() for x in table))
        t = TABLE_LINE.sub("", t)
        fix("表格移到了屏幕卡片")
    for pat, desc in ((URL, "网址"), (EMAIL, "邮箱")):
        found = [m.group(0) for m in pat.finditer(t)]
        if found:
            out.moved.extend(found)
            t = pat.sub("", t)
            fix(f"{desc}移到了屏幕卡片")
    if INLINE_CODE.search(t):
        t = INLINE_CODE.sub(r"\1", t)
        fix("去掉了代码标记")

    # markdown 结构（先去加粗，避免行首的 ** 被当成列表符号）
    if BOLD.search(t):
        t = BOLD.sub(r"\2", t)
        fix("去掉了 markdown 符号")
    out.list_lines = len(LIST_MARK.findall(t))
    if HEADING.search(t) or out.list_lines:
        t = HEADING.sub("", t)
        t = LIST_MARK.sub("", t)
        fix("去掉了 markdown 符号")
    t = t.replace("**", "").replace("__", "")

    # 箭头先换成文字，再去表情（表情范围里包含箭头符号）
    t = t.replace("→", "，然后").replace("=>", "，然后").replace("->", "，然后")

    # 动作描写、表情、颜文字
    if STAR_ACTION.search(t) or PAREN_ACTION.search(t):
        t = STAR_ACTION.sub("", t)
        t = PAREN_ACTION.sub("", t)
        fix("去掉了括号里的动作描写")
    if EMOJI.search(t) or KAOMOJI.search(t):
        t = EMOJI.sub("", t)
        t = KAOMOJI.sub("", t)
        fix("去掉了表情符号")

    # 换行合并：上一行没有标点时补逗号
    lines = [ln.strip() for ln in t.splitlines() if ln.strip()]
    merged = ""
    for ln in lines:
        if merged and merged[-1] not in TRAILING_PUNCT:
            merged += "，"
        merged += ln
    t = merged

    # 朗读不友好的符号
    t = re.sub(r"[~～]+", "，", t)
    t = t.replace("&", "和")
    t = re.sub(r"(?<=[一-鿿])\s*/\s*(?=[一-鿿])", "或", t)
    t = re.sub(r"[#|>]+", "", t)
    t = re.sub(r"[ \t]{2,}", " ", t)
    t = re.sub(r"(?<=[\u4e00-\u9fff])\s+(?=[\u4e00-\u9fff])", "，", t)
    t = re.sub(r"\s*([，。！？；：、])\s*", r"\1", t)
    t = re.sub(r"[，,]{2,}", "，", t)
    t = re.sub(r"[，,]([。！？!?…])", r"\1", t)
    t = re.sub(r"^[，。；、\s]+", "", t)
    t = re.sub(r"[，、；\s]+$", "", t)
    if t and t[-1] not in "。！？!?….”\"'’":
        t += "." if re.search(r"[A-Za-z]\W*$", t) else "。"
    out.say = t.strip() if t.strip("。") else ""
    return out

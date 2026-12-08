"""提示词模板渲染（src/eqrole/prompts/*.md，Jinja2）。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from jinja2 import Environment, FileSystemLoader, StrictUndefined

from ..schemas import INTENT_LABELS

PROMPT_DIR = Path(__file__).resolve().parent.parent / "prompts"


@lru_cache
def _env() -> Environment:
    env = Environment(
        loader=FileSystemLoader(str(PROMPT_DIR)),
        undefined=StrictUndefined,
        trim_blocks=True,
        lstrip_blocks=True,
        keep_trailing_newline=False,
    )
    env.globals["INTENT_LABELS"] = INTENT_LABELS
    return env


def render(name: str, **ctx) -> str:
    return _env().get_template(name).render(**ctx).strip()


def format_history(history: list[tuple[str, str]], role_name: str) -> str:
    """history: [(user_text, assistant_text), ...] → 纯文本。"""
    if not history:
        return "（这是对话的第一轮）"
    lines = []
    for user, assistant in history:
        lines.append(f"用户：{user}")
        if assistant:
            lines.append(f"{role_name}：{assistant}")
    return "\n".join(lines)


def history_messages(history: list[tuple[str, str]]) -> list[dict]:
    msgs: list[dict] = []
    for user, assistant in history:
        msgs.append({"role": "user", "content": user})
        if assistant:
            msgs.append({"role": "assistant", "content": assistant})
    return msgs

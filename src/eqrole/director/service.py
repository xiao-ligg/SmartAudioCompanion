"""配音导演入口。"""

from __future__ import annotations

import logging
from typing import Callable, Optional

from ..cards import Catalog
from ..config import Settings
from ..llm.client import LLMClient
from ..schemas import DirectorMode, Perception, RoleCard, SpeechScript, StrategyPlan, TTSBinding
from .llm import llm_script
from .rules import Replies, as_parts, plain_script, rule_script
from .validate import ScriptInvalid, validate_script

log = logging.getLogger(__name__)


class VoiceDirector:
    def __init__(self, settings: Settings, catalog: Catalog, llm_getter: Callable[[], LLMClient]):
        self.settings, self.catalog, self._llm_getter = settings, catalog, llm_getter

    def make(self, say: Replies, *, plan: Optional[StrategyPlan], perception: Optional[Perception], card: RoleCard,
             binding: TTSBinding, prev: Optional[SpeechScript] = None,
             mode: Optional[DirectorMode] = None) -> SpeechScript:
        """say 是这一轮的消息：一条（字符串）或多条（ReplyPart 列表）。"""
        parts = as_parts(say)
        mode = mode or binding.director
        strategy = plan.primary if plan else ""
        kw = dict(plan=plan, perception=perception, binding=binding, card_id=card.id)
        if mode == "plain":
            return validate_script(plain_script(parts, **kw), parts, strategy=strategy)
        fallback_note = None
        if mode == "llm":
            try:
                script = llm_script(self._llm_getter(), parts=parts, plan=plan, perception=perception, card=card,
                                    binding=binding, catalog=self.catalog, prev=prev,
                                    model=self.settings.director_model)
                return validate_script(script, parts, strategy=strategy, automatic=True)
            except ScriptInvalid as e:
                fallback_note = f"LLM 导演的结果未通过校验（{e}），改用规则导演"
            except Exception as e:  # noqa: BLE001 - 导演失败不影响合成
                log.warning("LLM 配音导演失败：%s", e)
                fallback_note = f"LLM 导演调用失败（{str(e)[:80]}），改用规则导演"
        script = rule_script(parts, **kw)
        if fallback_note:
            script.notes.append(fallback_note)
        return validate_script(script, parts, strategy=strategy)

    @staticmethod
    def check_user_script(script: SpeechScript, say: Replies, strategy: str = "") -> SpeechScript:
        """用户在界面上编辑过的脚本：同样校验（不能改文字，上限照旧）。"""
        out = validate_script(script, say, strategy=strategy)
        out.director = "user"
        return out

"""配音导演层：把已经通过输出防护的角色化文字，转换成与 TTS 引擎无关的配音脚本（SpeechScript）。

三种模式：llm（千问按表达转折标注）、rules（按策略确定整段语气）、plain（整段使用基础风格）。
任何模式的结果都要经过确定性校验（validate.py）：文字一个字都不能改；强度、语速、停顿有上限；
非语言声音只能从白名单里选。LLM 的结果不通过校验时退回规则导演。
"""

from .service import VoiceDirector  # noqa: F401

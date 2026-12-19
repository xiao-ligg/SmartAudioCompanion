# 语音陪伴助手

一个能在日常情境中**倾听、追问、回应**的虚构角色：学习搭档“林小舟”。它会根据用户的话语、声音表达和上下文，在**倾听 / 安慰 / 追问澄清 / 建议 / 表达不同意见**之间显式地选择回应策略，再生成文字和语音。

“高情商”在这里指回应**适切、有帮助、保持角色一致**，而不是语气夸张。系统把**声音证据、用户意图、不确定判断**分开呈现：情绪识别结果只作为线索，不当作对用户内心的定论。

| 组件 | 选型 |
|---|---|
| LLM（感知、规划、生成、配音导演） | 千问：回复生成用 `qwen4-max`；感知与策略规划、配音导演用 `qwen3.8-flash`（DashScope OpenAI 兼容接口） |
| ASR | 千问 `qwen3-asr-flash`（顺带返回 7 类情绪标签） |
| TTS | **多引擎，创建角色实例时选择**：本地 Qwen3-TTS 1.7B、IndexTTS-2.5、VoxCPM2、Fish Audio S2 Pro（GGUF 量化）；云端千问 `qwen3-tts-flash`（48 个音色）、Qwen-Audio 3.1 TTS Plus（系统音色和本地音色库复刻）。中间有**配音导演**和按引擎特性的**配音输入转换**（见 [docs/tts.md](docs/tts.md)） |
| 语音情绪识别 | 本地 emotion2vec+（部署机在 CPU 上跑 large，开发机用 base 或关闭） |
| 记忆检索向量 | 百炼 `text-embedding-v4`（千问系列）；没有 Key 时用离线字符向量 |
| 安全审核（可选） | 规则 + 本地 Qwen3Guard-Gen-4B（int4）或千问分类 |
| 后端 / 前端 | FastAPI + SQLite；原生 HTML/JS 单页，浏览器端 VAD 做连续语音 |

## 快速开始

```bash
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"            # 需要本地情绪识别时：-e ".[dev,ser]"
cp .env.example .env                         # 填写 DASHSCOPE_API_KEY

.venv/bin/pytest                             # 离线测试（不需要 Key）
.venv/bin/python scripts/smoke_test.py       # 真实 API 冒烟测试（需要 Key）
.venv/bin/python -m eqrole.server --port 8000
```

打开 `http://localhost:8000`，点“新对话”选择伙伴，或打开已有对话。首页和聊天页右上角可切换简洁模式和高级模式，同一浏览器会记住选择。远程开发机请先做 SSH 端口转发：`ssh -L 8000:localhost:8000 <host>`。浏览器只允许在 localhost 或 HTTPS 页面上使用麦克风。GPU 部署见 [docs/deployment.md](docs/deployment.md)。

开发机没有 GPU 时，在高级模式创建实例可选“千问云端 TTS”即可完整体验；本地引擎的安装与按需启停见 [docs/tts.md](docs/tts.md)。

## 功能

简洁模式提供连续语音、按住说话、文字发送和消息播放。打开高级模式后，可在同一段对话中查看本轮分析、管理记忆、调整配音。

- **角色与情境**：创建对话时可任选一张角色卡，搭配任意情境，或选择“自由对话”。高级模式首页可单独新建角色卡和情境，角色卡还支持导入 UTF-8 的 YAML / JSON 文件（格式见 `data/roles/study_buddy.yaml`）。右侧“千问创作助手”可以配套生成两份素材，分别保存到本机，之后可各自搭配使用。每个实例有独立的音色、对话和记忆。
- **Gemini（可选）**：创建实例时可为感知与策略规划、生成回答、记忆整理各自选用 Gemini（用量有限，建议只用于演示与人工评测），不可用时该轮改用千问并标注。见 [docs/deployment.md](docs/deployment.md)。
- **模型与规则**：高级模式的首页可切换 emotion2vec、输入规则和附加模型审核，查看、加载或释放本地语音引擎。设置保存在运行目录，重启后继续生效并优先于 `.env`，可一键恢复为 `.env` 设置。
- **多条回复**：一轮回复可以是 1–3 条消息，适度分条：多数时候 1 条，有两层不同的意思且较长时才拆开（比如先安慰、再建议）；回复不长时代码会把拆开的几条合回去。各条依次弹出，每条单独合成语音、按顺序连播，播放第一条时就在合成下一条。每条消息可以单独重播。
- **按“听到的话”理解**：对方的话是语音识别转写的（打字也常用语音输入法），分析和生成按读音和上下文理解，能听出本意就直接用正确的词，不说对方“打错字”，也不纠正；只有关键词听不懂时才说“没听清”。语音识别会带上角色名和最近两轮对话作上下文，人名和正在聊的术语更容易识别对。
- **配音**：配音导演按句分组标注读法（一句之内情绪不变，不同消息按各自目的换语气）；再按实例的 TTS 引擎生成具体输入，比如 Fish S2 的行内情绪与轻笑、叹气标签，Qwen-Audio 的指令与副语言标签，IndexTTS 的混合情感向量。
- **情境对话**：每轮分析、生成和重新回应都会使用实例的角色卡和所选情境背景。用户可以直接说话、打字或换话题。新建情境时可以只填写名称和背景。
- **分层记忆**：
  - 常驻的用户画像：称呼、偏好、有依据的性格推测；
  - 按需检索的长期条目：事件、约定，临近的事件一定会想起；
  - 段摘要和“上次聊天”摘要；
  - 最近几轮原文。

  记忆在后台整理，并有写入防护（必须出自对方原话，不能是对角色的指令，声音线索不会被写成性格结论）。在“记忆”页可以查看、编辑、删除、恢复全部记忆，每一轮也能看到载入了哪些记忆。见 [docs/memory.md](docs/memory.md)。
- **防护**：
  - 输入：识别提示词注入和越狱话术（规则，可加 Qwen3Guard）；角色以自己的身份轻松带过，不说教。
  - 输出：检查出戏、泄露、隐私和太长，重写一次，仍不合格就用角色口吻的兜底台词。
  - 不适合读出来的内容（清单、公式、链接）放在屏幕卡片里。

  见 [docs/guardrails.md](docs/guardrails.md)。
- **连续语音对话**：浏览器端 VAD 自动断句，依次完成识别、分析、回复、合成、播放，然后自动继续监听（半双工，播放时不录音）。另有“按住说话”和文字输入。
- **分析面板**：
  - 声音证据：emotion2vec 概率分布、ASR 情绪标签、语速/停顿/音量，以及各来源是否一致；
  - 文本线索与情绪推测；
  - 意图候选（带置信度）；
  - 不确定判断；
  - 回应策略：理由、要点、要避免的做法、规则层做过的调整。
- **可更正**：可以改意图、改策略、改要点、加额外要求，然后点“重新回应”。每次生成一个新版本，旧版本保留，可以来回切换。
- **配音导演 + 多 TTS 引擎**：生成的回复先由配音导演切分并标注每段的风格、情绪强度、语速、停顿和非语言声音，得到一份与引擎无关的配音脚本，再由各引擎的适配器转换成该模型的输入；引擎不支持的语速、停顿由音频后处理实现。TTS 引擎、音色、导演模式在创建实例时选定，之后不能修改。
- **声音表达调整**：每一轮都可以在“配音脚本”里逐段调整风格、情绪、强度、语速、停顿，然后重新合成（文字不能改，上限照旧）。
- **作品导出**：对话脚本（Markdown，含策略标注）、有声短剧（WAV）。

## 目录

```
data/          角色卡、情境脚本、策略定义、音色列表（YAML）
src/eqrole/
  agent/       perception（声音证据融合）、planner（LLM 规划 + 规则层）、safety、generator（含输出防护流程）、pipeline
  guard/       rules（输入规则）、input_guard、qwen3guard、llm_guard、speakable（可朗读化）、output_guard、voice（风格指令过滤）
  memory/      embed、extract（抽取 / 摘要 / 反思）、write_guard（写入防护）、context（分层装配与检索打分）、manager（后台整理）
  director/    配音导演：LLM / 规则 / plain 三种模式 + 确定性校验，输出与引擎无关的配音脚本
  speech/      asr_qwen、ser_emotion2vec、acoustic、audio_utils、postprocess（重采样 / 变速 / 停顿）、
               engines/（各 TTS 适配器与引擎清单）、supervisor（worker 按需启停）、tts_service
  llm/         千问客户端、提示词渲染；prompts/ 下是 Jinja2 提示词模板
  export/      对话脚本、有声短剧
  server/      FastAPI（app、routes）
web/           index.html（角色实例）、chat.html（对话 + 记忆页 + 配音脚本）
tts_workers/   各本地 TTS 引擎的 worker（在引擎自己的环境里运行）与测试用 fake_worker
scripts/       smoke_test.py、tts_check.py、make_voices.py、export_drama.py
tests/         离线测试（用 Fake 组件替换所有外部服务）
docs/          需求、架构、记忆设计、防护设计、语音合成、部署
```

## 文档

- [需求规格](docs/requirements.md)
- [架构设计](docs/architecture.md)
- [记忆设计：角色实例与分层记忆](docs/memory.md)
- [防护设计：提示词注入与不适合朗读的输出](docs/guardrails.md)
- [语音合成：本地多引擎 + 配音导演层](docs/tts.md)
- [部署说明](docs/deployment.md)

# 高情商角色扮演助手（课题 38）

一个能在日常情境中**倾听、追问、回应**的虚构角色：学习搭档“林小舟”。它会根据用户的话语、声音表达和上下文，在**倾听 / 安慰 / 追问澄清 / 建议 / 表达不同意见**之间显式地选择回应策略，再生成文字和语音。

“高情商”在这里指回应**适切、有帮助、保持角色一致**，而不是语气夸张。系统把**声音证据、用户意图、不确定判断**分开呈现：情绪识别结果只作为线索，不当作对用户内心的定论。

| 组件 | 选型 |
|---|---|
| LLM（感知、规划、生成、评审、配音导演） | 千问：回复生成用 `qwen-plus`；感知与策略规划、配音导演用 `qwen-flash`；评审用 `qwen3.8-max`（DashScope OpenAI 兼容接口） |
| ASR | 千问 `qwen3-asr-flash`（顺带返回 7 类情绪标签） |
| TTS | **本地多引擎，创建角色实例时选择**：Qwen3-TTS 1.7B、IndexTTS-2.5、VoxCPM2、Fish Audio S2 Pro（Q6 量化）；千问云端 `qwen3-tts-flash` 作开发与对照。中间有一层**配音导演**（见 [docs/tts.md](docs/tts.md)） |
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

打开 `http://localhost:8000`，先“创建角色实例”，再进入对话。远程开发机请先做 SSH 端口转发：`ssh -L 8000:localhost:8000 <host>`。浏览器只允许在 localhost 或 HTTPS 页面上使用麦克风。GPU 部署见 [docs/deployment.md](docs/deployment.md)。

开发机没有 GPU 时，创建实例选“千问云端 TTS”即可完整体验；本地引擎的安装与按需启停见 [docs/tts.md](docs/tts.md)。

## 功能

- **角色实例**：从角色卡创建实例，创建时就确定音色和基础设定，之后不能修改；同一张卡可以创建多个实例；每个实例只有一条对话，有自己的记忆。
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
- **配音导演 + 多 TTS 引擎**：生成的回复先由配音导演切分并标注每段的风格、情绪强度、语速、停顿和非语言声音，得到一份与引擎无关的配音脚本，再由各引擎的适配器转换成该模型的输入；引擎不支持的语速、停顿由音频后处理实现。TTS 引擎、音色、导演模式在创建实例时选定，之后不能修改，方便评测时比较。
- **声音表达调整**：每一轮都可以在“配音脚本”里逐段调整风格、情绪、强度、语速、停顿，然后重新合成（文字不能改，上限照旧）。
- **对话回放**（`replay.html`）：两个实例按轮次并排对比（直接提示 vs 策略规划，或分层记忆 vs 仅最近原文），可以逐轮人工评分、导出脚本。
- **A/B 实验**：`scripts/run_ab.py` 用同一组情境脚本分别跑不同的回应模式和记忆模式，LLM 评审按维度分开打分，再做交换位置的成对比较，输出 CSV 和 Markdown 汇总；`scripts/eval_guard.py` 评测输入防护的检出率和误报率；`scripts/tts_compare.py` 固定文字和配音脚本比较各 TTS 引擎（和导演模式），配合盲听页面 `listen.html` 打分。
- **作品导出**：对话脚本（Markdown，含策略标注）、有声短剧（WAV）。

## 课程交付物怎么产出

| 课程要求 | 做法 |
|---|---|
| 角色卡 | `data/roles/study_buddy.yaml`；也可以用导出脚本里的角色卡摘要 |
| 覆盖安慰、追问、表达不同意见的对话 | `data/scenarios/` 下的情境；创建实例时选好情境，在对话页点“发送脚本下一句”，也可以自己说 |
| 对话录屏 / 有声短剧 | 录屏对话页；或者运行 `scripts/export_drama.py --instance <id>` 导出 WAV（用户台词用该引擎的另一个音色） |
| （扩展）不同 TTS 引擎的比较 | `scripts/tts_compare.py --texts data/tts_texts.yaml --engines … --asr`，再到 `listen.html` 盲听评分 |
| 对话脚本 | 对话页或回放页的“导出脚本”，或 `scripts/export_drama.py --instance <id> --no-audio` |
| 直接角色提示与回应策略的对比 | `scripts/run_ab.py --judge --pairwise`，再到回放页按标签 `exp:<id>` 筛选并人工评分 |
| （扩展）记忆与防护的效果 | `run_ab.py --scenarios memory_exam_followup --modes strategy --memory-modes layered,window --judge --pairwise`；`scripts/eval_guard.py` |

## 目录

```
data/          角色卡、情境脚本、策略定义、音色列表、防护样例（YAML）
src/eqrole/
  agent/       perception（声音证据融合）、planner（LLM 规划 + 规则层）、safety、generator（含输出防护流程）、pipeline
  guard/       rules（输入规则）、input_guard、qwen3guard、llm_guard、speakable（可朗读化）、output_guard、voice（风格指令过滤）
  memory/      embed、extract（抽取 / 摘要 / 反思）、write_guard（写入防护）、context（分层装配与检索打分）、manager（后台整理）
  director/    配音导演：LLM / 规则 / plain 三种模式 + 确定性校验，输出与引擎无关的配音脚本
  speech/      asr_qwen、ser_emotion2vec、acoustic、audio_utils、postprocess（重采样 / 变速 / 停顿）、
               engines/（各 TTS 适配器与引擎清单）、supervisor（worker 按需启停）、tts_service
  llm/         千问客户端、提示词渲染；prompts/ 下是 Jinja2 提示词模板
  eval/        A/B 运行器、LLM 评审、报告
  export/      对话脚本、有声短剧
  server/      FastAPI（app、routes）
web/           index.html（角色实例）、chat.html（对话 + 记忆页 + 配音脚本）、replay.html（回放与对比）、listen.html（盲听）
tts_workers/   各本地 TTS 引擎的 worker（在引擎自己的环境里运行）与测试用 fake_worker
scripts/       smoke_test.py、run_ab.py、eval_guard.py、tts_compare.py、tts_check.py、make_voices.py、export_drama.py
tests/         离线测试（用 Fake 组件替换所有外部服务）
docs/          需求、架构、记忆设计、防护设计、语音合成、评测方案、部署
```

## 文档

- [需求规格](docs/requirements.md)
- [架构设计](docs/architecture.md)
- [记忆设计：角色实例与分层记忆](docs/memory.md)
- [防护设计：提示词注入与不适合朗读的输出](docs/guardrails.md)
- [语音合成：本地多引擎 + 配音导演层](docs/tts.md)
- [评测方案](docs/evaluation.md)
- [部署说明](docs/deployment.md)

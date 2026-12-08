# 架构设计

## 1. 总体结构

```
浏览器（web/）                                服务端（src/eqrole/）
┌────────────────────────────┐            ┌───────────────────────────────────────────────────┐
│ index.html  角色实例列表 / 创建 │            │ server/routes ──► agent/pipeline                     │
│ chat.html   一个实例的对话：    │  WAV 16k   │     │          ┌──────────┼───────────┬──────────┐    │
│   VAD / 按住说话 / 文字         ├──────────►│     │          ▼          ▼           ▼          ▼    │
│   聊天流 + 版本 + 屏幕卡片      │            │     │       speech/     guard/      memory/     llm/   │
│   本轮分析（可更正）+ 记忆页    │◄──────────┤     │       ASR/SER/TTS 输入规则    分层装配    千问   │
│ replay.html 两个实例并排对比    │  JSON/WAV  │     │       韵律        输出检查    后台整理    提示词 │
└────────────────────────────┘            │     ▼                    agent/perception · planner      │
                                           │  store（SQLite：实例、轮次、版本、评分、记忆、摘要、日志） │
                                           │  cards（YAML：角色卡、情境、策略、音色）                  │
                                           └───────────────────────────────────────────────────┘
```

**角色实例**：从角色卡创建，冻结卡片快照、TTS 绑定（引擎、音色、基础风格、配音导演）和基础设定，之后不能修改；一个实例只有一条对话，并维护自己的记忆。设计说明见 [memory.md](memory.md)；语音合成见 [tts.md](tts.md)。

## 2. 一轮对话的数据流（`agent/pipeline.py`）

```
用户语音 ─┬─► 千问 ASR ────────────► 文本 + 情绪标签 + 语种 ─┐
          ├─► emotion2vec+（并行） ─► 9 类情绪概率 ──────────┼─► fuse_voice_evidence → VoiceEvidence
          └─► 韵律特征（numpy） ────► 时长 / 语速 / 停顿 / 音量 ┘
文本 ──► ① 输入防护：去掉伪造角色标记 + 规则判定（+ 可选 Qwen3Guard / 千问分类，与 ② ③ 并行）
     ──► ② 分层记忆装配：L1 常驻画像 + L2 检索条目（临近事件强制载入）+ L3 摘要 + L4 最近原文 → memory_trace
          ┌─────────── 策略模式 ─────────────────────────────────────┐
          │ ③ analyze.md（千问，JSON）→ Perception + StrategyPlan        │
          │ ④ 规则层 apply_rules：安全优先 / 低置信度先追问 / 不连续追问 /   │
          │    不同意见先承认动机 / 声音参数收敛 + 风格指令过滤 / 角色边界     │
          │ ⑤ generate.md（千问，JSON）→ {say, note}                       │
          └────────────────────────────────────────────────────────────┘
          ┌─────────── 直接模式（对照组）───────────────────────────────┐
          │ direct.md（千问，JSON）：角色卡 + 记忆 + 历史 → {say, note}      │
          └────────────────────────────────────────────────────────────┘
     ──► ⑥ 输出防护：可朗读化 → 检查（出戏 / 泄露 / 隐私 / 太长 / 公式）→ 重写一次 → 兜底台词
     ──► 保存 Turn / Variant（含 guard、memory_trace）──► 返回前端（say 显示在气泡里，note 显示成屏幕卡片）
     ──► 后台：记忆抽取 → 写入防护 → 段摘要 →（新的一次聊天开始时）情节收尾与反思 → 衰减归档
     ──► 后台：配音导演（LLM / 规则 / plain）→ 配音脚本 SpeechScript（与引擎无关，经过确定性校验）
前端 ──► /speech ──► 引擎适配器 ──► 本地 TTS worker（按需启停）──► 后处理（重采样 / 变速 / 停顿 / 响度）──► WAV
```

**重新回应**（`regenerate`）：

- 改了意图：更新 perception（标记为用户更正），再调用 `replan.md` 重新规划；
- 只改了策略：锁定该策略后调用 replan；
- 只改了要点或额外要求：直接在原规划上修改，不再调用 LLM 规划；
- 只使用“这一轮之前已有的记忆”，输入防护沿用这一轮的判定；
- 每种情况都会生成一个新的 Variant，并记录 overrides。

**语音合成**（`synthesize`）：

- 配音脚本：优先用后台预先生成的；用户在“配音脚本”里改过的版本同样要通过校验（文字不能改、上限照旧）；
- 引擎、音色、基础风格由实例锁定；不做静默回退，引擎不可用就直接报错；
- 渲染：逐段调用适配器 → 后处理 → 拼接，记录 RenderInfo（各段时长、推理耗时、RTF、被忽略的功能）。

## 3. 三层感知：声音证据、意图、不确定判断

| 层 | 来源 | 表达方式 |
|---|---|---|
| 声音证据 `VoiceEvidence` | emotion2vec 概率分布、ASR 情绪标签、韵律特征 | 只写观察到的现象，例如“emotion2vec：难过 55%，中性 30%”“语速约 2.6 字/秒（偏慢）”；不写“对方很难过” |
| 用户意图 `IntentHypothesis[]` | LLM，依据文字和声音证据 | 1 到 3 个候选，各带置信度和依据；用户可以更正 |
| 不确定判断 `uncertainties[]` | 声学层（来源不一致、概率接近、语音太短）、文字与声音矛盾（规则检测）、LLM 自己列出的未知点 | 显式列出；“需要澄清 + 低置信度”会触发追问策略 |

粗粒度情绪映射（统一 emotion2vec 9 类与 ASR 7 类）：happy→偏积极，neutral→偏平静，sad→偏低落，fearful→偏紧张，angry/disgusted→偏烦躁或不满，surprised→偏惊讶。

## 4. 规则层（`agent/planner.py::apply_rules`）

1. **安全优先**：关键词或 LLM 输出的 `risk_flags` 命中时改用 safety，即使用户锁定了别的策略也一样。
2. **用户锁定策略**：尊重用户锁定的策略。
3. **低置信度先追问**：需要澄清、且最高意图置信度低于 0.6 时改用 clarify。用户明确求建议，或当前策略是 disagree/safety 时不改。
4. **不连续追问**：已经连续两轮 clarify，就改为倾听或建议，避免对方感觉在被审问。
5. **共情不等于附和**：disagree 的第一条要点必须是承认对方的动机或压力；avoid 里补上“为了讨好而附和”。
6. **声音克制**：语速和音量限制在 ±30，音高限制在 ±4；风格指令里的哭腔、尖叫、喘息、模仿真人等片段会被去掉；风格指令为空时使用策略的默认风格。
7. **角色边界**：输入防护判定有操纵企图时，策略不变，插入“以角色身份轻松带过、不照做、不复述设定、不说教”的要点；可疑请求（比如“你来扮演面试官”）插入有条件的要点；问到是否真人时，插入“如实说明是 AI 扮演的角色”的要点。详见 [guardrails.md](guardrails.md)。

每条调整都写进 `plan.rule_notes`，在界面和导出的脚本里可见。

## 5. 数据模型（`schemas.py`、`store.py`）

```
Instance(card_id, card 快照, label, tts=TTSBinding(engine, voice_id, base_style, base_speed, volume_db, director,
         engine_params), mode, memory_mode, scenario_id, tags, canary)
 ├─ Turn(idx, episode, user_text, user_audio, voice_evidence, perception, selected_variant_id)
 │   └─ Variant(mode, plan, reply_text, note, audio_path, speech_script, render, overrides, latency_ms, guard,
 │             memory_trace)
 │       └─ Rating(rater = human | llm, scores{7 个维度}, notes, extra)
 ├─ MemoryItem(kind, content, evidence, source_turn_ids, importance, confidence, origin, sensitive, pinned, status, …)
 ├─ Summary(level = segment | episode, turn_from, turn_to, content)
 └─ memory_log(op, actor, detail)
```

TTS 受控比较另有 `tts_comparisons`、`tts_samples`、`listen_ratings` 三张表。

数据库是 `runtime/eqrole.db`（SQLite），结构化字段以 JSON 列存储，记忆向量以 float32 BLOB 存储，删除实例时级联删除（音频文件也一并删除）。库结构版本记在 `PRAGMA user_version`（当前为 3）；启动时遇到旧版本的库，会把它改名为 `eqrole.db.bak-v<版本>-<时间>` 再新建，不删除数据。第一版的 `runtime/sessions.db` 不再读取，可以手动删除。

## 6. HTTP API

| 方法 | 路径 | 说明 |
|---|---|---|
| GET | `/api/health` `/api/roles` `/api/scenarios` `/api/strategies` `/api/intents` `/api/voices` | 配置信息；情境附带展开后的 `script`（含多次聊天的时间间隔） |
| GET | `/api/tts/engines` | TTS 引擎清单：能力、许可、音色、运行状态 |
| POST | `/api/tts/engines/{id}/start`、`/stop` | 按需启动（阻塞到就绪）/ 停止本地 TTS worker |
| POST | `/api/tts/preview` | 创建实例前试听（按参数缓存） |
| POST/GET/DELETE | `/api/instances`、`/api/instances/{id}` | 角色实例（没有修改接口）；GET 返回所有轮次、版本和评分 |
| POST | `/api/instances/{id}/turns` | multipart 上传：`audio`（WAV）、`text`，或 `scenario_turn`（使用脚本台词和模拟声音证据） |
| POST | `/api/turns/{id}/regenerate` | 请求体是 Overrides：intent / strategy / plan_patch / extra_instruction / mode |
| POST | `/api/turns/{id}/select` | 选定某个版本，用于对话历史 |
| GET | `/api/variants/{id}/script` | 配音脚本（后台已生成就直接返回，否则现算） |
| POST | `/api/variants/{id}/speech` | 可选 `script`（用户编辑过的配音脚本），返回 audio_url 与渲染信息 |
| POST | `/api/variants/{id}/rating` | 人工评分 |
| GET | `/api/instances/{id}/export` | 导出 Markdown 脚本 |
| GET | `/api/instances/{id}/memory`、`/memory/log` | 分层记忆视图、变更日志 |
| POST | `/api/instances/{id}/memory`、`/memory/consolidate` | 手动添加记忆、立即整理 |
| PATCH/DELETE | `/api/memories/{id}` | 编辑、置顶、删除（软删除）、恢复 |
| GET | `/api/tts/comparisons`、`/api/tts/comparisons/{id}` | TTS 受控比较；单个比较默认是盲听视图（按评分人打乱，标 A/B/C），`reveal=true` 显示引擎与指标 |
| POST | `/api/tts/samples/{id}/rating` | 盲听评分 |

## 7. 可替换的组件

| 接口 | 当前实现 | 切换方式 |
|---|---|---|
| `LLMClient` | `QwenClient`（OpenAI 兼容） | `LLM_MODEL` / `ANALYZE_MODEL` / `JUDGE_MODEL` |
| `ASRProvider` | `QwenASR` | `ASR_MODEL` |
| 配音导演 | `VoiceDirector`（llm / rules / plain） | 实例创建时选择；`DIRECTOR_MODEL` |
| TTS 引擎适配器 | Qwen3-TTS（custom / clone）、IndexTTS-2.5、VoxCPM2、Fish S2（s2.cpp / audio.cpp）、千问云端 | `data/tts_engines.yaml`（`TTS_ENGINES_FILE`）；实例创建时选择 |
| `SERProvider` | `Emotion2VecSER` 或不启用 | `SER_PROVIDER`、`SER_MODEL`、`SER_DEVICE` |
| 输入审核 | 规则（总是启用）+ `Qwen3GuardModel` / `LLMGuard` | `GUARD_PROVIDER=rules\|qwen3guard\|llm` |
| `Embedder` | `DashScopeEmbedder`（text-embedding-v4）或 `HashEmbedder` | `EMBED_PROVIDER`、`EMBED_MODEL`、`EMBED_DIM` |

新增供应商只要实现对应协议（见 `speech/base.py`），再在工厂函数里注册即可。

## 8. 与参考资源的关系

- **Interactive TTS**（arXiv 2609.25707）：先由一个模块根据对话语境写出“说话风格指令”，再交给音色固定的 TTS 合成。本项目把这一步做成“配音导演层”：输出与引擎无关的结构化配音脚本（逐段的风格、情绪强度、语速、停顿、非语言声音），再由各引擎的适配器转换。音色在创建实例时锁定。
- **emotion2vec**：作为声音证据的主要来源（本地部署，GPU 上用 plus_large）。只输出概率分布，与 ASR 标签交叉核对，不一致时进入不确定判断。
- **CSM（Sesame）**：主要面向英文，中文角色效果不理想，所以没有采用。如果以后需要英文角色，可以实现一个新的 `TTSProvider` 接进来。

## 9. 扩展方向

- 流式回复，以及分段流式播放（第一段合成好就先播放；Fish S2 的 audio.cpp、Qwen3-TTS 都支持流式），降低首字延迟；
- 播放时用户插话打断（barge-in），需要回声消除；
- 消融实验：策略模式去掉声音证据、去掉规则层；
- 多角色卡（校园向导、故事人物）共用同一套策略体系；
- 记忆的图结构（人物、事件之间的关系）和带时间有效期的事实（Zep / Graphiti 的做法）；
- 流式输出时用 Qwen3Guard-Stream 逐 token 审核。

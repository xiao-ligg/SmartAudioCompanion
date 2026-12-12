# 语音合成：本地多引擎 + 配音导演层

## 1. 结构

```
这一轮的 1–3 条消息（通过输出防护；每条一个对话框，带各自的目的）+ 策略规划 + 感知 + 实例的 TTS 绑定
   │
   ▼ 配音导演 director/：llm（按句编号，模型只给句子分组和读法）| rules（每条消息一段）| plain（整段朗读）
SpeechScript（统一中间表示，与引擎无关；每个回复版本存一份；每段带 part = 第几条消息）
   │  确定性校验 director/validate.py：每条消息的文字不能改；强度 ≤ 0.6；语速 0.85–1.15；停顿有上限；
   │  非语言声音每条消息最多 1 个、整轮最多 2 个；风格描述过滤（哭腔、尖叫、模仿真人等）
   ▼ 配音输入转换 speech/prep/（导演模式为 llm 时，DIRECTOR_MODEL 按引擎特性生成，结果存进 script.cues）
   ▼ 引擎适配器 speech/engines/adapters.py：有可用的转换结果就用，否则按导演标注确定性映射
TTS（本地 worker 或云端），逐条消息合成：前端播放第 i 条时合成第 i+1 条
   │
   ▼ 后处理 speech/postprocess.py：每次合成的音频去首尾静音、重采样、按需变速和淡入淡出
     → 按积分响度（LUFS）统一音量（只有耳语、压低声音的组单独放轻）→ 插入保留的停顿 → 拼接 → 前瞻限幅
WAV（统一 24kHz，每条消息一个）+ RenderInfo（引擎、各段时长、推理耗时、RTF、被忽略的功能、是否用了输入转换）
```

参考资源 *Interactive TTS* 的思路是：由一个模块根据语境写出“说话方式”，再交给音色固定的 TTS 合成。这里把“说话方式”做成了与引擎无关的结构化中间表示，各引擎各写一个适配器。好处有两个：切换 TTS 时不用改 Agent 的核心逻辑；同一份脚本可以交给不同引擎渲染。

## 2. 中间表示 SpeechScript

```json
{
  "character_id": "study_buddy",
  "user_intent": "seek_support",
  "response_strategy": ["comfort", "listen"],
  "director": "llm",
  "segments": [
    {"text": "准备了这么久，却没有得到想要的结果，确实会很难受。", "style": "温柔、关切、克制",
     "emotion": "concerned", "emotion_intensity": 0.35, "speed": 0.92, "pause_after_ms": 400,
     "nonverbal": null, "emphasis": []},
    {"text": "你愿意和我说说，最让你在意的是哪一部分吗？", "style": "真诚、轻柔、带有询问感",
     "emotion": "warm", "emotion_intensity": 0.25, "speed": 0.97, "pause_after_ms": 0,
     "nonverbal": null, "emphasis": []}
  ],
  "notes": []
}
```

- `character_id`、`user_intent`、`response_strategy` 从感知和规划结果确定性地复制过来，不让 LLM 生成。
- `emotion` 取以下 10 种之一：neutral、warm、happy、concerned、sad、serious、encouraging、apologetic、playful、calm。
- `speed` 是相对于实例基础语速的倍率；`pause_after_ms` 是该段之后的停顿。
- `nonverbal` 是通用的非语言声音：light_laugh（轻笑）、sigh（轻叹）、breath（吸气）、hmm（沉吟）。适配器负责映射成各引擎的写法；引擎不支持时忽略，并记入 `RenderInfo.dropped`。
- 对话页右栏的“配音脚本”可以逐段修改后重新合成，这就是课题要求的“声音表达调整”。修改后的脚本同样要通过校验：文字不能改，各项上限不变；`director` 会标为 `user`。

## 3. 引擎能力与映射

| 引擎 id | 模型 | 音色 | 风格怎么传 | 语速 | 非语言声音 | 许可 |
|---|---|---|---|---|---|---|
| `qwen3_tts_custom` | Qwen3-TTS 1.7B CustomVoice | 9 个预设（Serena、Vivian、Uncle_Fu 等） | `instruct` = 风格 + “语气X” + 强度描述词 | 后处理 | 不支持 | Apache-2.0 |
| `qwen3_tts_clone` | Qwen3-TTS 1.7B Base | 音色库参考音频克隆 | 不支持，会被忽略 | 后处理 | 不支持 | Apache-2.0 |
| `indextts25` | IndexTTS-2.5 | 音色库参考音频克隆 | 8 维 `emo_vector`，按强度缩放（happy、angry、sad、afraid、disgusted、melancholic、surprised、calm） | **原生** `duration_factor = 1/语速` | 不支持 | bilibili 模型许可（商用需授权） |
| `voxcpm2` | VoxCPM2 | 音色库参考音频克隆 | 文本前加 `(风格，语气，强度)` 描述，使用 reference 模式 | 后处理 | 不支持 | Apache-2.0 |
| `fish_s2` | Fish Audio S2 Pro（GGUF） | 音色库参考音频克隆 | 行内英文标签：输入转换写的情绪、语气、停顿标签；没有时查固定表，如 `[soft caring tone]` | 后处理 | `[chuckling]` `[laughing]` `[sigh]` `[inhale]` `[exhale]` `[clear throat]`；强调词用 `[emphasis]` | Fish 研究许可（**仅限非商用**） |
| `qwen_cloud` | 千问云端 qwen3-tts-flash | 48 个预设：普通话、童声、外籍口音、方言 | 不支持（Instruct 版已于 2026-10 下线），按文字设置 `language_type` | 后处理 | 不支持 | 百炼按量计费（该模型计划 2027-03-01 下线） |
| `qwen_cloud_plus` | Qwen-Audio 3.1 TTS Plus | 本地音色库复刻、4 个官方音色，另可加方言提示（`language_hints`，粤语、四川话等） | 每组一条 `instruction` + 行内情绪标签（固定词表） | **原生** `rate` | `[giggles]` `[laughing]` `[sighing]` `[gasp]` `[clears throat]` `[cough]` `[snorts]` | 百炼按量计费 |
| `fake` | 测试用假音频 | — | — | — | — | — |

在新建实例时选择 Qwen-Audio 3.1 TTS Plus，即可选用本地音色库。首次合成会把该音色的参考录音发给百炼，注册到当前 Plus 模型。后续合成复用音色 ID。替换参考录音后，下次合成会按新的录音注册。系统音色可直接使用。

导演段标记台词的表达变化。渲染器按适配器的实际控制参数决定合成次数，一组连续合成不会跨两条消息。Fish S2 Pro 可以把温和的转折、强调和非语言声音放在同一请求的对应词句前；强烈的情绪反差仍会分开。CustomVoice、VoxCPM2 和 Qwen-Audio 比较整段风格指令，IndexTTS 比较情感向量，克隆和无指令模型按情绪与节奏划分。自动导演给出的短间歇交给标点，400 毫秒及以上保留为明确留白。手动指定的正停顿和语速变化均保留。合成信息中的每一段对应一次实际请求。

说明：
- **强度描述词**：强度低于 0.2 写“情绪很淡”，0.2–0.4 写“情绪克制”，更高写“情绪适中”。指令末尾统一加上“自然，不夸张”。
- **Fish 的语气标签**：有配音输入转换时用它写的标签（只允许下面词表里的标签）；没有时由情绪和强度查固定表得到，强度低时加 `slightly`。
- **不做静默回退**：实例绑定了哪个引擎就只用哪个。引擎不可用时直接报错，不偷偷换成别的引擎。

### 配音导演的分段

代码先把每条消息按句末标点切句并编号，导演模型只输出“哪几句一组、这一组怎么读”，不重抄台词。所以段的边界只会落在句子之间，一句之内情绪不变，台词也不会被改。每条消息至少单独成段，不同消息按各自的目的（安慰、建议、追问……）配语气，相邻两条的强度差不超过 0.3；同一条消息里只有明显转折才分成两组（最多两组）。规则导演每条消息一段，情绪按这条消息的目的查表。

### 响度

每条消息合成完后按 ITU-R BS.1770 积分响度（K 计权，带门限，句间停顿不影响结果）统一到 -19.5 LUFS，与原来的 RMS -20 dBFS 听感相当。逐条合成时每个对话框各自归一，所以前后几条一样大；一条消息里的多次合成用同一个增益，组间的轻重起伏原样保留。之后再加实例的音量增益，最后限幅到 -1 dBFS。限幅只压超限的瞬时峰（前后约 20 ms），不再整条等比缩小；原来的做法会让带爆破音、笑声峰值的消息比别的轻 2 dB 左右。

只有明确要求耳语或压低声音时才区别处理（`speech/levels.py`）。这类读法本来就比正常说话轻得多，归一后和正常一样响会很突兀。

- **判断依据**：信号来自导演段的 style、配音输入转换写的 instruction，以及标签版正文里的 `[whispering]` `[whispers]` `[low voice]` 标签，三者取最强的一个。标签按覆盖的字数算，超过一半才算这一段放轻；一次合成里放轻的文字要占 60% 以上，才整组放轻。
- **常态不算**：“轻声”“温柔”“soft tone”这类常见的柔和语气照常处理。实例基础风格本身是耳语的，耳语就是常态，只按超出常态的部分处理。
- **放轻多少**：耳语比正常轻 6 dB，压低声音轻 4 dB。引擎自己已经轻到目标附近（最多轻 3 dB、重 1 dB）时不再调整；没放轻或轻得听不清时，才单独补到这个范围。
- **记录**：每次合成的实际音量记在 `SegmentRender.level_db` 里，`RenderInfo.notes` 也会写明哪一组按耳语处理、轻了多少。

### 配音输入转换（speech/prep/）

导演脚本与引擎无关。导演模式为 llm 时，同一个后台任务里再调用一次 `DIRECTOR_MODEL`（默认 qwen3.8-flash，严格结构化输出），按实例引擎的特性生成具体输入，逐段校验后存进 `script.cues`：

| 类型 | 引擎 | 生成什么 | 校验 |
|---|---|---|---|
| `fish_tags` | Fish S2 Pro | 在原文里插英文方括号标签：17 种情绪（可加 slightly / very）、语气（soft tone、whispering、low voice、emphasis）、停顿、非语言声音 | 去掉标签后必须与原文一致；只能用词表里的标签；每句标签有上限 |
| `qwen_audio` | Qwen-Audio 3.1 Plus | 每组一条基础读法 `instruction`，在句中插入情绪控制和非语言声音标签 | 仅允许指定标签，保留原台词和空格，过滤不合时宜的声音 |
| `emo_vector` | IndexTTS-2.5 | 8 种情绪的权重，可以混合（如关切 = calm + melancholic） | 每维 0–1，愤怒、恐惧、反感压低；按官方 webui 的方式加权并把总和压到 0.8 |
| `instruct` | Qwen3-TTS CustomVoice、VoxCPM2 | 每段一条自然语言风格描述 | 过风格过滤 |

Plus 可以在同一条消息里连续合成不同语气，例如 `[serious]我以为钥匙丢了，[mischievously]结果它一直在口袋里。`。情绪标签作用到下一处控制标签，`[giggles]`、`[sighing]` 等非语言声音只在插入处发声。配音导演给出基础读法，输入转换负责标注分句转折和发声位置。消息边界、精确停顿、不同语速或响度需要分开合成。

在高级模式的“配音脚本”里，把光标放在“句中读法”的目标位置，选择“插入情绪”或“插入声音”，再点“按脚本重新合成”。手动标签通过校验后直接用于合成。可点“清除标签”恢复原台词。

非语言声音（轻笑、叹气、吸气等）由输入转换按语境决定位置，导演给的只是提示；每条消息最多 1 个、整轮最多 2 个，安全话题不加，难过、道歉、严肃时不用笑声。超出额度或不合时宜的声音直接去掉，其余部分照用。转换失败、或某段不合格时，该段按导演标注做确定性映射，`RenderInfo.notes` 会写明有几段用上了转换。用户在面板里改了脚本再合成时，会按新标注重新生成。qwen3-tts-flash 没有风格控制，不做转换。

## 4. 本地部署（RTX 5070 Ti 16GB）

部署机需要在本地运行的只有：TTS（同一时间一个）、Qwen3Guard（int4）、emotion2vec（CPU）。

### 4.1 显存规划

| 组件 | 显存 | 说明 |
|---|---|---|
| Qwen3Guard-Gen-4B int4 | 约 3GB | `GUARD_QUANT=4bit`，或者用 llama.cpp 加载 Q4_K_M GGUF（见 deployment.md） |
| emotion2vec+ large | 0 | 放在 CPU（9950X）上：`SER_DEVICE=cpu` |
| 当前 TTS（一个） | 5–8GB | Qwen3-TTS 约 5–6GB，IndexTTS-2.5 约 6GB，VoxCPM2 约 8GB，Fish S2 Q6 峰值约 7.7GB |

`TTS_MAX_RESIDENT=1`（默认）：要用另一个引擎时，会先停掉当前的 TTS worker。切换后的第一句需要加载模型，耗时十几秒到一分钟。试听和合成语音回复时会启动实例绑定的引擎。

### 4.2 Blackwell（sm_120）注意事项

- 所有引擎的 torch 都用 **cu128** 版本（torch ≥ 2.7），例如 `pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128`。
- flash-attn 在 sm_120 上编译风险高。Qwen3-TTS worker 默认使用 `--attn sdpa`。
- s2.cpp / audio.cpp 编译时要指定 CUDA 架构 120：`-DCMAKE_CUDA_ARCHITECTURES=120`，audio.cpp 用 `--cuda-arch 120`。CUDA Toolkit 需要 12.8 或更高。

### 4.3 安装各引擎（每个引擎一个独立环境，统一放在 `~/tts/` 下）

```bash
mkdir -p ~/tts && cd ~/tts

# Qwen3-TTS 1.7B（CustomVoice + Base + VoiceDesign）
python3.12 -m venv qwen3-tts/.venv
qwen3-tts/.venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
qwen3-tts/.venv/bin/pip install -U qwen-tts fastapi uvicorn
# 国内网络可以先用 modelscope 下载到本地，再给 worker 传 --model-root ~/tts/models
#   modelscope download --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --local_dir ~/tts/models/Qwen3-TTS-12Hz-1.7B-CustomVoice

# IndexTTS-2.5（官方要求用 uv）
git clone https://github.com/index-tts/index-tts.git && cd index-tts
uv sync --all-extras && uv pip install fastapi uvicorn
modelscope download --model IndexTeam/IndexTTS-2.5 --local_dir checkpoints   # 或 hf download
cd ..

# VoxCPM2
python3.12 -m venv voxcpm/.venv
voxcpm/.venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
voxcpm/.venv/bin/pip install voxcpm fastapi uvicorn

# Fish S2 Pro Q6（二选一）
# s2.cpp：
git clone https://github.com/rodrigomatta/s2.cpp && cd s2.cpp
cmake -B build -DCMAKE_BUILD_TYPE=Release -DS2_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=120 && cmake --build build -j
cd .. && mkdir -p models   # 下载 rodrigomt/s2-pro-gguf 中的 s2-pro-q6_k.gguf 与 tokenizer.json 到 ~/tts/models
# audio.cpp：按其文档用 scripts/build_linux.sh --backend cuda --cuda-arch 120 编译 audiocpp_server，
#   然后在 data/tts_engines.local.yaml 里把 fish worker 换成 audio.cpp 那一段，并把 options.backend 改成 audiocpp
```

然后：

```bash
cp data/tts_engines.yaml data/tts_engines.local.yaml     # 按实际路径修改 launch.cmd
echo "TTS_ENGINES_FILE=data/tts_engines.local.yaml" >> .env
.venv/bin/python scripts/make_voices.py --takes 3        # 用 VoiceDesign 生成音色库参考音频，挑满意的一版
.venv/bin/python scripts/tts_check.py --engine all --asr # 逐个检查：启动、合成、转写
```

使用 audio.cpp 时，还要运行 `scripts/make_voices.py --audiocpp-config runtime/audiocpp_server.json --fish-gguf <gguf 路径>`，把音色库生成成 audio.cpp 的音色预设。生成的字段请按 audio.cpp 文档核对。

### 4.4 worker 协议

项目自带的 worker（`tts_workers/`）对外只提供三个接口：
- `GET /health`：模型加载完成前返回 503；
- `POST /synthesize`：JSON 进，WAV 出，响应头带 `X-Sample-Rate` 和 `X-Infer-Ms`；
- `POST /design`：仅 Qwen3-TTS，用于生成音色库。

不同版本的引擎函数参数可能不一样，worker 会按函数签名过滤掉不认识的参数，并在日志里记一笔。Fish 直接对接 s2.cpp 的 `POST /generate` 或 audio.cpp 的 `POST /v1/audio/speech`。

## 5. 音色库与伦理

- 添加音色时，将参考录音保存为 PCM WAV 放进 `data/voices/refs/`，在 `data/voices/library.yaml` 的 `voices` 下填写唯一的 `id`、显示名 `name`、逐字稿 `ref_text` 和相对路径 `ref_audio`。保存后，在首页高级模式重新打开“创建角色实例”，选择克隆引擎即可选用和试听。千问云端和本地 CustomVoice 使用各自的内置预设。
- `data/voices/library.yaml` 里的参考音色默认由 **Qwen3-TTS VoiceDesign 按文字描述生成**（`scripts/make_voices.py`），完全是合成音色，不涉及任何真人的声音。所有克隆类引擎共用同一段参考音频。
- 也可以换成自己的录音，但必须本人同意，而且 `ref_text` 要与录音逐字一致。**不要克隆他人的声音。**
- 风格描述会过滤“模仿某明星/主播的声音”之类的要求，见 `guard/voice.py`。
- Fish S2 Pro 的权重只能非商用（研究许可）；IndexTTS-2.5 商用需要获得 bilibili 授权。课程项目属于非商用，但演示和发布作品时需要注明来源。

## 6. 常见问题

| 现象 | 处理 |
|---|---|
| “TTS 服务 X 的启动程序不存在” | 修改 `tts_engines.local.yaml` 里的 `launch.cmd` 路径 |
| 启动超时 | 查看 `runtime/logs/tts_<worker>.log`：模型下载慢可以先用 modelscope 下载到本地；第一次加载可以把 `startup_timeout_s` 调大 |
| “音色 X 还没有参考音频” | 运行 `scripts/make_voices.py`，或放入录音（需本人同意） |
| 显存不足 | 保持 `TTS_MAX_RESIDENT=1`；Qwen3Guard 用 int4；不要在外部另外手动启动 TTS 服务 |
| 合成结果里提示“该引擎不支持（已忽略）：…” | 这是正常的能力差异，例如 Qwen3-TTS 不支持非语言声音；需要这些效果时换用 Fish S2 |
| s2.cpp 返回 503 | s2.cpp 同一时间只处理一个请求。主程序已经按 worker 串行发送；如果还有别的程序在调用它，请停掉 |

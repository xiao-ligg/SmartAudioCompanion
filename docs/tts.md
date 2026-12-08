# 语音合成：本地多引擎 + 配音导演层

## 1. 结构

```
say（通过输出防护的角色台词）+ 策略规划 + 感知 + 实例的 TTS 绑定
   │
   ▼ 配音导演 director/：llm（千问结构化输出，DIRECTOR_MODEL）| rules（查表 + 按标点分段）| plain（基线）
SpeechScript（统一中间表示，与引擎无关；每个回复版本存一份）
   │  确定性校验 director/validate.py：文字不能改；强度 ≤ 0.6；语速 0.85–1.15；停顿有上限；
   │  非语言声音只用白名单、每条最多 1 个；风格描述过滤（哭腔、尖叫、模仿真人等）
   ▼ 引擎适配器 speech/engines/adapters.py：按引擎能力映射
本地 TTS worker（各自独立的 Python 环境 / 进程；启停管理器按需启动，最多常驻 TTS_MAX_RESIDENT 个）
   │
   ▼ 后处理 speech/postprocess.py：去首尾静音 → 多相滤波重采样 → RMS 响度归一 → WSOLA 变速（引擎不支持原生语速时）
     → 淡入淡出 → 插入段后停顿 → 拼接 → 音量 → 峰值限制
WAV（统一 24kHz）+ RenderInfo（引擎、各段时长、推理耗时、RTF、被忽略的功能）
```

参考资源 *Interactive TTS* 的思路是：由一个模块根据语境写出“说话方式”，再交给音色固定的 TTS 合成。这里把“说话方式”做成了与引擎无关的结构化中间表示，各引擎各写一个适配器。好处有两个：切换 TTS 时不用改 Agent 的核心逻辑；同一份脚本可以交给不同引擎渲染，比较是公平的。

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
| `voxcpm2` | VoxCPM2 | 音色库参考音频克隆（同一段音频同时作为参考和续写提示） | 文本前加 `(风格，语气，强度)` 描述 | 后处理 | 不支持 | Apache-2.0 |
| `fish_s2` | Fish Audio S2 Pro（Q6 GGUF） | 音色库参考音频克隆 | 行内英文语气标签，如 `[soft caring tone]`，用固定映射表生成 | 后处理 | `[chuckle]` `[sigh]` `[inhale]` `[short pause]`；强调词用 `[emphasis]` | Fish 研究许可（**仅限非商用**） |
| `qwen_cloud` | 千问云端 qwen3-tts-flash（开发与对照用） | 预设（Cherry 等） | `instructions`（接口接受，效果请人耳确认） | 后处理 | 不支持 | 百炼按量计费 |
| `fake` | 测试用假音频 | — | — | — | — | — |

说明：
- **强度描述词**：强度低于 0.2 写“情绪很淡”，0.2–0.4 写“情绪克制”，更高写“情绪适中”。指令末尾统一加上“自然，不夸张”。
- **Fish 的语气标签**：由情绪和强度查固定表得到，强度低时加 `slightly`。不直接使用 LLM 写的自由文本，这样不同次合成之间更稳定，也不会把不可控的内容塞进标签。
- **不做静默回退**：实例绑定了哪个引擎就只用哪个。引擎不可用时直接报错，不偷偷换成别的引擎，否则评测结果会被混淆。

## 4. 本地部署（RTX 5070 Ti 16GB）

部署机需要在本地运行的只有：TTS（同一时间一个）、Qwen3Guard（int4）、emotion2vec（CPU）。

### 4.1 显存规划

| 组件 | 显存 | 说明 |
|---|---|---|
| Qwen3Guard-Gen-4B int4 | 约 3GB | `GUARD_QUANT=4bit`，或者用 llama.cpp 加载 Q4_K_M GGUF（见 deployment.md） |
| emotion2vec+ large | 0 | 放在 CPU（9950X）上：`SER_DEVICE=cpu` |
| 当前 TTS（一个） | 5–8GB | Qwen3-TTS 约 5–6GB，IndexTTS-2.5 约 6GB，VoxCPM2 约 8GB，Fish S2 Q6 峰值约 7.7GB |

`TTS_MAX_RESIDENT=1`（默认）：要用另一个引擎时，会先停掉当前的 TTS worker。切换后的第一句需要加载模型，耗时十几秒到一分钟。进入对话页时，前端会预先启动该实例绑定的引擎。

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
.venv/bin/python scripts/tts_check.py --engine all --asr # 逐个检查：启动、合成、RTF、字错误率
```

使用 audio.cpp 时，还要运行 `scripts/make_voices.py --audiocpp-config runtime/audiocpp_server.json --fish-gguf <gguf 路径>`，把音色库生成成 audio.cpp 的音色预设。生成的字段请按 audio.cpp 文档核对。

### 4.4 worker 协议

项目自带的 worker（`tts_workers/`）对外只提供三个接口：
- `GET /health`：模型加载完成前返回 503；
- `POST /synthesize`：JSON 进，WAV 出，响应头带 `X-Sample-Rate` 和 `X-Infer-Ms`；
- `POST /design`：仅 Qwen3-TTS，用于生成音色库。

不同版本的引擎函数参数可能不一样，worker 会按函数签名过滤掉不认识的参数，并在日志里记一笔。Fish 直接对接 s2.cpp 的 `POST /generate` 或 audio.cpp 的 `POST /v1/audio/speech`。

## 5. 音色库与伦理

- `data/voices/library.yaml` 里的参考音色默认由 **Qwen3-TTS VoiceDesign 按文字描述生成**（`scripts/make_voices.py`），完全是合成音色，不涉及任何真人的声音。所有克隆类引擎共用同一段参考音频，比较时音色条件一致。
- 也可以换成自己的录音，但必须本人同意，而且 `ref_text` 要与录音逐字一致。**不要克隆他人的声音。**
- 风格描述会过滤“模仿某明星/主播的声音”之类的要求，见 `guard/voice.py`。
- Fish S2 Pro 的权重只能非商用（研究许可）；IndexTTS-2.5 商用需要获得 bilibili 授权。课程项目属于非商用，但演示和发布作品时需要注明来源。

## 6. 评测

- **受控比较**：`scripts/tts_compare.py` 固定文字和配音脚本，只比较“怎么说出来”。可以同时比较导演模式（llm / rules / plain）。客观指标包括 RTF、实际语速、ASR 回转字错误率（`--asr`），以及 emotion2vec 识别结果（`--ser`，只作弱参考）。
- **盲听**：打开 `/listen.html?c=<比较 id>`。每位评分人看到的样本顺序各自打乱。按自然度、情绪适切、不夸张、角色贴合、清晰度五项打 1–5 分，并为每句选出最好的一个。用 `tts_compare.py --report <id>` 汇总均值和 95% 置信区间。
- 实例层面：`run_ab.py --engines a,b --directors llm,plain`。注意不同实例生成的文字不同，会混淆比较。

## 7. 常见问题

| 现象 | 处理 |
|---|---|
| “TTS 服务 X 的启动程序不存在” | 修改 `tts_engines.local.yaml` 里的 `launch.cmd` 路径 |
| 启动超时 | 查看 `runtime/logs/tts_<worker>.log`：模型下载慢可以先用 modelscope 下载到本地；第一次加载可以把 `startup_timeout_s` 调大 |
| “音色 X 还没有参考音频” | 运行 `scripts/make_voices.py`，或放入录音（需本人同意） |
| 显存不足 | 保持 `TTS_MAX_RESIDENT=1`；Qwen3Guard 用 int4；不要在外部另外手动启动 TTS 服务 |
| 合成结果里提示“该引擎不支持（已忽略）：…” | 这是正常的能力差异，例如 Qwen3-TTS 不支持非语言声音；需要这些效果时换用 Fish S2 |
| s2.cpp 返回 503 | s2.cpp 同一时间只处理一个请求。主程序已经按 worker 串行发送；如果还有别的程序在调用它，请停掉 |

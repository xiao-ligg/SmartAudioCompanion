# 部署说明

## 本项目的 Windows 本地部署

在仓库目录运行 `.\.venv\Scripts\python.exe -m eqrole.server --host 127.0.0.1 --port 8000`，打开 `http://127.0.0.1:8000`。首页高级模式的“模型与规则”可设置输入规则、附加审核模型和声音情绪识别，也可以查看、加载和释放本地 TTS。网页设置保存在 `runtime/model-controls.json`，下次启动时优先于 `.env` 读取；这时“模型与规则”里会提示设置来自界面，并提供“恢复为 .env 设置”（删除该文件），启动日志也会列出被覆盖的项。

千问调用的超时：生成、口语编辑、范围审核用 `DIALOGUE_TIMEOUT_S`（默认 15 秒）；感知与策略规划输出最长、没有备用模型，单独用 `PLANNING_TIMEOUT_S`（默认 30 秒）。

本机的模型权重和独立推理环境位于 `runtime/deploy/`。`.env` 的 `TTS_ENGINES_FILE` 指向其中的 `tts_engines.yaml`，`VOICE_LIBRARY_FILE` 指向 `voices/library.yaml`。emotion2vec+ large 使用 CPU，Qwen3Guard-Gen-4B 使用 CUDA 和 4 位量化。Qwen3-TTS 的预设音色、克隆及 VoiceDesign 分别加载；IndexTTS-2.5 和 VoxCPM2 各有独立 Python 环境，Fish S2 Pro Q6 通过 s2.cpp 的 Vulkan 后端运行。使用时最多常驻一个本地 TTS，空闲五分钟后自动释放。

本机如需补生成音色库中的参考音频，运行 `.\.venv\Scripts\python.exe scripts/make_voices.py --worker qwen-design`。逐个合成并校对读音可运行 `.\.venv\Scripts\python.exe scripts/tts_check.py --engine qwen3_tts_custom,qwen3_tts_clone,indextts25,voxcpm2,fish_s2 --asr`，WAV 位于 `runtime/exports/`。命令行测试有自己的进程管理器，宜在网页释放本地引擎后执行。

## 开发机与部署机

| | 开发机（当前） | 部署机 |
|---|---|---|
| 硬件 | 2 核 CPU、3.8 GB 内存、无 GPU | RTX 5070 Ti（16GB 显存，Blackwell sm_120）、Ryzen 9 9950X、内存至少 32GB |
| TTS | 千问云端（`qwen_cloud`）或测试引擎 | 本地四个引擎按需启停，同时常驻一个（见 [tts.md](tts.md)） |
| 安全审核 | 规则（`GUARD_PROVIDER=rules`）或 `llm` | Qwen3Guard-Gen-4B **int4**（约 3GB 显存） |
| 情绪识别 | `SER_PROVIDER=none`，或 `iic/emotion2vec_plus_base` + `SER_DEVICE=cpu` | `iic/emotion2vec_plus_large` + `SER_DEVICE=cpu`（放在 CPU 上，节省显存） |
| 千问 API | 云端，两台机器配置相同 | 同左 |

开发机到百炼北京的**上传带宽很慢**（实测 10–20 KB/s），一次 ASR 要 20–50 秒，这是网络问题，不是代码问题。部署机在国内，应当快得多。

## 安装

```bash
git clone <repo> && cd smart_role-play_helper
python3 -m venv .venv
.venv/bin/pip install -e ".[dev]"

# 部署机：RTX 50 系（Blackwell）需要 CUDA 12.8 的 torch（2.7 及以上）
.venv/bin/pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
.venv/bin/pip install -e ".[ser]"

# 开发机如果想在 CPU 上试 emotion2vec：
.venv/bin/pip install --extra-index-url https://download.pytorch.org/whl/cpu -e ".[ser]"

# 部署机可选：本地 Qwen3Guard 安全审核（transformers 后端 + bitsandbytes int4）
.venv/bin/pip install -e ".[guard]"
```

各 TTS 引擎装在各自独立的环境里，安装步骤见 [tts.md](tts.md) 第 4 节。

第一次使用时，emotion2vec 模型会从 ModelScope 自动下载（plus_base 的 checkpoint 约 1.1 GB，large 更大）。缓存位置可以在 `.env` 里用 `MODELSCOPE_CACHE` 指定，默认是 `~/.cache/modelscope`，不要放在 tmpfs 上，否则会占用内存。服务启动时会在后台预加载模型：开发机 CPU 上加载约 16 秒，之后每句推理约 0.3 秒。可以先单独预下载：

```bash
.venv/bin/python -c "from funasr import AutoModel; AutoModel(model='iic/emotion2vec_plus_large', hub='ms', disable_update=True)"
```

## 配置 `.env`

```ini
DASHSCOPE_API_KEY=sk-...           # 阿里云百炼按量付费 Key（sk- 开头）。sk-sp- 开头的 Token/Coding Plan Key 官方
                                   # 限定只用于 Claude Code 等交互式工具，不能用于后端服务
TTS_ENGINES_FILE=data/tts_engines.local.yaml   # 本地 TTS 引擎清单（按实际安装路径修改）
TTS_MAX_RESIDENT=1
SER_PROVIDER=emotion2vec
SER_MODEL=iic/emotion2vec_plus_large
SER_DEVICE=cpu
GUARD_PROVIDER=qwen3guard          # 开发机用 rules（默认）或 llm
GUARD_MODEL=Qwen/Qwen3Guard-Gen-4B
GUARD_BACKEND=transformers         # 或 openai（llama-server 加载 Q4_K_M GGUF）
GUARD_QUANT=4bit
EMBED_PROVIDER=dashscope           # 记忆检索用 text-embedding-v4；没有 Key 时自动退回离线的字符向量
```

### Qwen3Guard int4 的两种做法

- **transformers + bitsandbytes**：设置 `GUARD_BACKEND=transformers`、`GUARD_QUANT=4bit`（nf4），在主进程里加载官方权重，约占 3GB 显存。bitsandbytes 需要 0.45 及以上版本才支持 Blackwell。
- **llama.cpp**：用社区的 Q4_K_M GGUF（例如 `Qwen3Guard-Gen-4B-Q4_K_M-GGUF`）启动 `llama-server -m <gguf> --port 9201 -ngl 99`，然后设置 `GUARD_BACKEND=openai`、`GUARD_URL=http://127.0.0.1:9201/v1`。

### 防护与记忆相关配置

| 变量 | 默认 | 说明 |
|---|---|---|
| `GUARD_PROVIDER` | rules | `rules` 只用规则；`llm` 再加千问分类（与分析并行，不增加延迟）；`qwen3guard` 再加本地 Qwen3Guard，同时审核回复 |
| `GUARD_MODEL` / `GUARD_DEVICE` | Qwen/Qwen3Guard-Gen-4B / auto | 优先从 ModelScope 下载，缓存位置同 `MODELSCOPE_CACHE`。上线前按模型卡核对输出格式（`Safety: …`、`Categories: …`） |
| `DASHSCOPE_DATA_INSPECTION` | false | 开启百炼内容安全（需要先在控制台授权）。不开启也会处理 `data_inspection_failed` |
| `MEMORY_MODEL` | qwen4-max | 记忆抽取、摘要、反思；可以换成更便宜的千问模型 |
| `MEMORY_ASYNC` | true | 记忆整理在后台线程执行 |
| `EMBED_MODEL` / `EMBED_DIM` | text-embedding-v4 / 512 | 换模型或维度后，旧记忆的向量会自动重算 |
| `RECENT_TURNS` / `HISTORY_TURNS` | 6 / 8 | 分层记忆的最近原文轮数 / 仅最近原文模式的历史轮数 |
| `EPISODE_GAP_MIN` | 30 | 间隔超过多少分钟算新的一次聊天 |
| `SEGMENT_TURNS` | 6 | 每多少轮生成一条段摘要 |
| `BUDGET_*_CHARS` | 300 / 400 / 400 / 1500 | 画像、检索条目、摘要、最近原文的字数预算 |
| `TIMEZONE` | Asia/Shanghai | 记忆里的“今天”“后天”按这个时区计算 |

其余可选项见 `.env.example`。如果百炼控制台给的是工作空间专属地址，把它填到 `DASHSCOPE_BASE_URL`。

配置完成后运行 `.venv/bin/python scripts/smoke_test.py`，逐项检查：千问分析、生成、向量、记忆抽取、配音导演、TTS（默认千问云端，`--engine indextts25` 等可检查本地引擎）、ASR 转写和情绪标签、emotion2vec。本地引擎逐个检查用 `scripts/tts_check.py --engine all`。

## 启动

```bash
.venv/bin/python -m eqrole.server --host 127.0.0.1 --port 8000
# 或者：.venv/bin/uvicorn eqrole.server.app:create_app --factory --port 8000
```

## 浏览器麦克风与 HTTPS

浏览器只在**安全上下文**中开放麦克风，也就是 `localhost` 或 HTTPS。有两种做法：

- **SSH 端口转发**（个人调试最简单）：`ssh -L 8000:localhost:8000 user@server`，然后在本地打开 `http://localhost:8000`。
- **HTTPS**（答辩现场，多台设备访问）：
  ```bash
  openssl req -x509 -newkey rsa:2048 -nodes -days 30 -keyout key.pem -out cert.pem -subj "/CN=eqrole"
  .venv/bin/python -m eqrole.server --host 0.0.0.0 --port 8443 --ssl-certfile cert.pem --ssl-keyfile key.pem
  ```
  自签证书在浏览器里需要手动信任一次。也可以放在 Nginx/Caddy 反向代理后面。

前端的 VAD 模型（`@ricky0123/vad-web@0.0.31` 和 `onnxruntime-web@1.22.0`）从 jsdelivr CDN 加载。演示现场不能访问外网的话，可以把 `dist/` 下的文件下载到 `web/vendor/`，再修改 `web/index.html` 和 `web/js/recorder.js` 里的地址。CDN 不可用时，“按住说话”仍然可以用。

## 数据与日志

- 数据库在 `runtime/eqrole.db`（角色实例、对话、记忆），音频在 `runtime/audio/`，导出文件在 `runtime/exports/`，这些都不提交到 git。
- 第一版的 `runtime/sessions.db` 不再读取，确认不需要后可以手动删除。
- 备份时直接复制 `runtime/` 目录。

## 常见问题

| 现象 | 处理 |
|---|---|
| 状态栏显示“未配置 DASHSCOPE_API_KEY” | 检查 `.env` 是否放在项目根目录，然后重启服务 |
| TTS 引擎启动失败或超时 | 见 [tts.md](tts.md) 第 6 节；日志在 `runtime/logs/tts_<worker>.log` |
| `invalid_api_key` | 确认使用的是 sk- 开头的按量付费 Key，且与 `DASHSCOPE_BASE_URL` 的地域一致 |
| 麦克风按钮报错 | 页面不是安全上下文（见上文），或浏览器拒绝了麦克风权限 |
| 情绪识别失败 | 查看服务日志。这一项失败不影响对话，界面的“不确定判断”里会注明 |
| ASR 报 400 | 单句音频需要小于 5 分钟、10 MB |
| 回复变成一句兜底台词 | 打开“本轮分析 → 防护”查看原因：出戏、泄露，或者百炼内容安全拦截 |
| 记忆页没有新内容 | 记忆在后台整理，稍等几秒再点“刷新”；仍然没有的话，查看服务日志和“变更日志”里被拒绝的写入 |

## Gemini（可选，演示与人工评测用）

创建实例时，“感知与策略规划”“生成回答”“记忆整理”三个环节可以各自选用 Gemini，默认全部千问。Gemini 用量有限，建议只在演示和人工评测的实例里选用；测试和日常管线用千问。口语编辑、范围审核、配音导演、ASR、TTS 始终不用 Gemini。

1. 在 `.env` 填 `GEMINI_API_KEY`。国内部署机需要代理：填 `GEMINI_PROXY=http://127.0.0.1:端口`，它只作用于 Gemini 客户端，千问仍然直连（不要设置全局 `HTTPS_PROXY`，否则千问也会绕代理变慢）。
2. 用 `.venv/bin/python scripts/smoke_test.py --gemini` 检查连通性、模型名和单次分析耗时（只发 1 次 Gemini 请求）。模型名以接口实际可用的为准，填到 `GEMINI_MODEL`。
3. 可选设置 `GEMINI_DAILY_CALLS` 作为每日调用上限。“模型与规则”和对话页的状态栏显示今天的调用次数。

Gemini 超时、额度用完或输出不合格时，这一轮改用同一环节的千问模型，并在分析面板和导出脚本中注明“Gemini 不可用，改用千问”，人工评测时可以剔除这些轮次。每个版本实际使用的模型记录在 `variant.models` 中。

## 双 V100 的 Linux 配置

在项目根目录执行 `python scripts/configure_dual_gpu.py > data/tts_engines.local.yaml`。这个清单使用两种云端引擎和两个按需启动的本地 worker。

| 模型 | 位置 | 部署约定 |
|---|---|---|
| emotion2vec+ large | GPU 0 | `SER_PROVIDER=emotion2vec`、`SER_DEVICE=cuda:0`，`SER_MODEL` 指向 large 权重目录 |
| Qwen3Guard-Gen-0.6B | GPU 1 | `GUARD_PROVIDER=qwen3guard`、`GUARD_DEVICE=cuda:1`、`GUARD_QUANT=none`，`GUARD_MODEL` 指向 0.6B 权重目录 |
| Fish Audio S2 Pro Q8_0 | GPU 0 | CUDA 版 `runtime/deploy/s2cpp/build/s2`，GGUF 和 tokenizer 放在 `runtime/deploy/models/s2-pro-gguf/` |
| IndexTTS-2.5 | GPU 1 | 源码放在 `runtime/deploy/index-tts/`，Python 在 `runtime/deploy/index-env/`，权重和辅助模型在 `runtime/deploy/models/IndexTTS-2.5/` |
| qwen3-tts-flash | 百炼 | `TTS_DEFAULT_ENGINE=qwen_cloud`，用于工程验证 |
| qwen-audio-3.1-tts-plus | 百炼 | `qwen_cloud_plus`，使用独立的系统音色和导演指令；可用 `QWEN_AUDIO_TTS_BASE_URL` 指定工作空间的 `/api/v1` 地址 |

主服务进程使用 `CUDA_DEVICE_ORDER=PCI_BUS_ID`，两张卡均应可见。将 `TTS_ENGINES_FILE` 指向生成的清单，`TTS_MAX_RESIDENT=2` 允许两个 worker 各占一张卡。Fish 需要支持计算能力 7.0 的 CUDA 构建，IndexTTS worker 关闭 BF16。迁移音色时同时复制 `data/voices/library.yaml` 及其引用的音频文件。

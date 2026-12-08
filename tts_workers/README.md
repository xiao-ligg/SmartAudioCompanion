# 本地 TTS worker

每个 worker 在**对应引擎自己的 Python 环境**里运行（依赖互相冲突，不要装进主程序的 .venv），
对主程序暴露统一的极简协议：

- `GET /health`：模型加载完成后返回 200 `{"engine": ..., "ready": true}`；加载中返回 503。
- `POST /synthesize`：JSON 请求，返回 `audio/wav`，响应头带 `X-Sample-Rate`、`X-Infer-Ms`。一次只处理一个请求。

| 文件 | 引擎 | 运行环境需要 |
|---|---|---|
| `qwen3_tts_worker.py` | Qwen3-TTS 1.7B（CustomVoice / Base / VoiceDesign） | `qwen-tts`、`fastapi`、`uvicorn` |
| `indextts_worker.py` | IndexTTS-2.5 | index-tts 仓库的 uv 环境 + `fastapi`、`uvicorn` |
| `voxcpm_worker.py` | VoxCPM2 | `voxcpm`、`fastapi`、`uvicorn` |
| `fake_worker.py` | 测试用假音频 | 主程序的 .venv |

Fish S2 Pro 不需要 worker：主程序直接对接 s2.cpp（`POST /generate`）或 audio.cpp（`POST /v1/audio/speech`）。

安装与启动见 `docs/tts.md`。主程序会按 `data/tts_engines.yaml` 里的 `launch.cmd` 按需启停这些 worker。

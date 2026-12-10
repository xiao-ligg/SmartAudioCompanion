"""全局配置：从环境变量 / .env 读取。所有模型名与供应商都可配置。"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]


class ModelControls(BaseModel):
    model_config = ConfigDict(extra="forbid", from_attributes=True)
    ser_provider: Literal["none", "emotion2vec"]
    guard_provider: Literal["rules", "llm", "qwen3guard"]
    input_rules: bool


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # ---- 千问（DashScope）----
    dashscope_api_key: str = ""
    dashscope_base_url: str = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    dashscope_http_api_url: str = "https://dashscope.aliyuncs.com/api/v1"
    qwen_audio_tts_base_url: str = ""  # Qwen-Audio 专属工作空间的 /api/v1 地址
    llm_model: str = "qwen4-max"
    analyze_model: str = "qwen3.8-flash"  # 感知与策略规划
    asr_model: str = "qwen3-asr-flash"
    director_model: str = "qwen3.8-flash"  # 配音导演：要快
    llm_timeout_s: float = 60.0
    dialogue_timeout_s: float = Field(default=15.0, gt=0)  # 交互中生成、口语编辑、范围审核每次调用的超时
    planning_timeout_s: float = Field(default=30.0, gt=0)  # 感知与策略规划：输出最长且没有备用模型，单独放宽
    # 千问3 系列在非流式调用时需关闭思考模式
    llm_enable_thinking: bool = False

    # ---- Gemini（可选）：只在创建实例时选用，用于演示与人工评测；测试和日常管线用千问 ----
    gemini_api_key: str = ""
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"  # OpenAI 兼容接口
    gemini_proxy: str = ""  # 只给 Gemini 客户端用，例如 http://127.0.0.1:7890；千问保持直连
    gemini_model: str = "gemini-4-hydrogen"
    gemini_reasoning_effort: str = "low"  # 传给 reasoning_effort；留空则用模型默认
    gemini_timeout_s: float = Field(default=45.0, gt=0)  # 经代理 + 思考，比千问慢
    gemini_daily_calls: int = Field(default=0, ge=0)  # 每日调用上限，0 表示不限；超出后改用千问并标注

    # ---- TTS：本地多引擎（创建角色实例时选择，之后不可修改），见 docs/tts.md ----
    tts_engines_file: Path = PROJECT_ROOT / "data" / "tts_engines.yaml"  # 部署机可复制为 *.local.yaml 再修改
    voice_library_file: Path = PROJECT_ROOT / "data" / "voices" / "library.yaml"
    tts_max_resident: int = 1  # 同时常驻的本地 TTS worker 数（16GB 显存建议 1）
    tts_idle_min: int = 0  # >0 时，受管 worker 空闲这么多分钟后自动停止
    tts_request_timeout_s: float = 180.0
    tts_output_sr: int = 24000  # 后处理后统一输出的采样率
    tts_show_dev_engines: bool = False  # 是否在界面上显示测试引擎（假音频）
    tts_default_engine: str = "qwen_cloud"  # 创建实例时没指定引擎就用它（开发机没有 GPU 也能用）
    director_async: bool = True  # 回复生成后在后台预先算好配音脚本
    qwen_tts_model: str = "qwen3-tts-flash"  # 千问云端 TTS

    # ---- 语音情绪识别 ----
    ser_provider: Literal["emotion2vec", "none"] = "none"
    ser_model: str = "iic/emotion2vec_plus_large"
    ser_device: str = "auto"
    modelscope_cache: str = ""  # 非空时作为 MODELSCOPE_CACHE（模型下载缓存目录）

    # ---- 防护（提示词注入 / 输出检查）----
    input_rules: bool = True
    guard_provider: Literal["rules", "qwen3guard", "llm"] = "rules"  # rules 表示不附加模型审核
    guard_model: str = "Qwen/Qwen3Guard-Gen-4B"  # 本地 Qwen3Guard（部署机 GPU）
    guard_device: str = "auto"
    guard_backend: Literal["transformers", "openai"] = "transformers"  # openai = llama.cpp / vLLM 兼容服务
    guard_quant: Literal["none", "4bit", "8bit"] = "none"  # transformers 后端的 bitsandbytes 量化
    guard_url: str = "http://127.0.0.1:9201/v1"  # openai 后端的地址
    guard_served_model: str = "qwen3guard"  # openai 后端的模型名
    guard_llm_model: str = "qwen4-max"  # guard_provider=llm 时用于分类的千问模型
    dashscope_data_inspection: bool = False  # 开启百炼内容安全（需先在控制台授权）

    # ---- 记忆 ----
    memory_model: str = "qwen4-max"  # 记忆抽取 / 摘要 / 反思
    memory_async: bool = True  # 记忆整理在后台线程执行（同步测试设为 False）
    embed_provider: Literal["dashscope", "none"] = "dashscope"  # none 或未配置 Key 时退回字符二元组向量
    embed_model: str = "text-embedding-v4"
    embed_dim: int = 512
    recent_turns: int = 6  # 分层记忆：最近原文轮数（L4）
    episode_gap_min: int = 30  # 与上一轮间隔超过该分钟数，视为新的一次对话
    segment_turns: int = 6  # 滑出最近窗口的轮次每满这么多轮生成一条段摘要
    budget_profile_chars: int = 300  # L1 用户画像
    budget_items_chars: int = 400  # L2 长期条目
    budget_items_max: int = 6
    budget_summary_chars: int = 400  # L3 摘要
    budget_recent_chars: int = 1500  # L4 最近原文

    # ---- 路径 ----
    runtime_dir: Path = Path("runtime")
    data_dir: Path = PROJECT_ROOT / "data"
    web_dir: Path = PROJECT_ROOT / "web"

    # ---- 对话 ----
    history_turns: int = 8  # window 记忆模式送入 LLM 的历史轮数
    timezone: str = "Asia/Shanghai"  # 记忆里的“今天”“距今 N 天”按这个时区计算

    def _abs(self, p: Path) -> Path:
        return p if p.is_absolute() else PROJECT_ROOT / p

    @property
    def runtime_path(self) -> Path:
        path = self._abs(self.runtime_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def audio_dir(self) -> Path:
        path = self.runtime_path / "audio"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def exports_dir(self) -> Path:
        path = self.runtime_path / "exports"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def db_path(self) -> Path:
        return self.runtime_path / "eqrole.db"

    @property
    def data_path(self) -> Path:
        return self._abs(self.data_dir)

    @property
    def web_path(self) -> Path:
        return self._abs(self.web_dir)


@lru_cache
def get_settings() -> Settings:
    return Settings()

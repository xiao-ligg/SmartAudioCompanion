"""引擎清单（data/tts_engines.yaml）与音色库（data/voices/library.yaml）。

占位符：{project} 项目根目录、{python} 当前解释器、{home} 用户主目录；也支持 $ENV 形式的环境变量。
部署机建议复制为 data/tts_engines.local.yaml 修改路径，并在 .env 里设置 TTS_ENGINES_FILE。
"""

from __future__ import annotations

import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

import yaml

from ...config import PROJECT_ROOT
from ..base import TTSError
from .base import VoiceRef


def expand(value: Any) -> Any:
    if isinstance(value, str):
        v = value.replace("{project}", str(PROJECT_ROOT)).replace("{python}", sys.executable)
        v = v.replace("{home}", str(Path.home()))
        return os.path.expandvars(v)
    if isinstance(value, list):
        return [expand(x) for x in value]
    if isinstance(value, dict):
        return {k: expand(x) for k, x in value.items()}
    return value


@dataclass
class WorkerConfig:
    key: str
    url: str
    health: Optional[str] = "/health"  # None：只检查端口是否在监听
    vram_gb: float = 0.0
    cmd: Optional[list[str]] = None  # 有启动命令才由启停管理器管理
    cwd: Optional[str] = None
    env: dict[str, str] = field(default_factory=dict)
    startup_timeout_s: float = 300.0

    @property
    def managed(self) -> bool:
        return bool(self.cmd)


@dataclass
class EngineConfig:
    id: str
    name: str
    adapter: str
    worker: Optional[str]
    license: str = ""
    description: str = ""
    dev: bool = False
    options: dict[str, Any] = field(default_factory=dict)
    presets: list[dict] = field(default_factory=list)  # [{id, name, description, preset?, params?}]
    library: bool = False  # 使用音色库（参考音频克隆）
    user_voice: Optional[str] = None  # 有声短剧里用户台词用的音色


class VoiceLibrary:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.base = self.path.parent
        try:
            data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
            self.voices: dict[str, dict] = {v["id"]: v for v in data.get("voices", [])}
        except FileNotFoundError:
            self.voices = {}
        except (OSError, UnicodeError, yaml.YAMLError, KeyError, TypeError, AttributeError) as exc:
            raise TTSError(f"无法读取音色库 {self.path.name}，请检查文件和 voices 条目。") from exc

    def ref_path(self, voice: dict) -> Optional[Path]:
        ref = voice.get("ref_audio")
        if not ref:
            return None
        p = Path(expand(ref))
        return p if p.is_absolute() else self.base / p

    def available(self, voice_id: str) -> bool:
        v = self.voices.get(voice_id)
        p = self.ref_path(v) if v else None
        return bool(p and p.is_file())

    def info(self) -> list[dict]:
        return [{"id": v["id"], "name": v.get("name", v["id"]), "description": v.get("description", ""),
                 "ref_text": v.get("ref_text", ""), "source": v.get("source", ""), "available": self.available(k)}
                for k, v in self.voices.items()]


class EngineRegistry:
    def __init__(self, engines_file: Path, library_file: Path):
        self.path = Path(engines_file)
        if not self.path.exists():
            raise TTSError(f"找不到 TTS 引擎清单：{self.path}")
        data = yaml.safe_load(self.path.read_text(encoding="utf-8")) or {}
        self.workers: dict[str, WorkerConfig] = {}
        for key, w in (data.get("workers") or {}).items():
            w = expand(w)
            launch = w.get("launch") or {}
            self.workers[key] = WorkerConfig(key=key, url=w["url"].rstrip("/"), health=w.get("health", "/health"),
                                             vram_gb=float(w.get("vram_gb", 0)), cmd=launch.get("cmd"),
                                             cwd=launch.get("cwd"), env={k: str(v) for k, v in
                                                                         (launch.get("env") or {}).items()},
                                             startup_timeout_s=float(launch.get("startup_timeout_s", 300)))
        self.engines: dict[str, EngineConfig] = {}
        for eid, e in (data.get("engines") or {}).items():
            e = expand(e)
            voices = e.get("voices") or {}
            presets = [p if isinstance(p, dict) else {"id": p, "name": p} for p in voices.get("presets", [])]
            worker = e.get("worker")
            if worker and worker not in self.workers:
                raise TTSError(f"引擎 {eid} 引用了不存在的 worker：{worker}")
            self.engines[eid] = EngineConfig(id=eid, name=e.get("name", eid), adapter=e["adapter"], worker=worker,
                                             license=e.get("license", ""), description=e.get("description", ""),
                                             dev=bool(e.get("dev", False)), options=e.get("options") or {},
                                             presets=presets, library=bool(voices.get("library", False)),
                                             user_voice=e.get("user_voice"))
        self.library_file = Path(library_file)

    @property
    def library(self) -> VoiceLibrary:
        # 音色库可在运行期间编辑，每次列出或选择音色时读取当前文件。
        return VoiceLibrary(self.library_file)

    def engine(self, engine_id: str) -> EngineConfig:
        try:
            return self.engines[engine_id]
        except KeyError:
            raise TTSError(f"未知 TTS 引擎：{engine_id}") from None

    def voice_options(self, engine_id: str) -> list[dict]:
        e = self.engine(engine_id)
        out = [{"id": p["id"], "name": p.get("name", p["id"]), "kind": "preset", "group": p.get("group", ""),
                "description": p.get("description", ""), "available": True} for p in e.presets]
        if e.library:
            out += [{**v, "kind": "library", "group": "本地音色库"} for v in self.library.info()]
        return out

    def resolve_voice(self, engine_id: str, voice_id: str, *, require_ref: bool = True) -> VoiceRef:
        e = self.engine(engine_id)
        for p in e.presets:
            if p["id"] == voice_id:
                return VoiceRef(id=voice_id, name=p.get("name", voice_id), kind="preset",
                                preset=p.get("preset", voice_id), description=p.get("description", ""),
                                params=dict(p.get("params") or {}))
        library = self.library if e.library else None
        if library and voice_id in library.voices:
            v = library.voices[voice_id]
            ref = library.ref_path(v)
            if require_ref and not (ref and ref.is_file()):
                raise TTSError(f"音色 {voice_id} 还没有参考音频（{ref}），请先运行 scripts/make_voices.py 或放入录音")
            return VoiceRef(id=voice_id, name=v.get("name", voice_id), kind="library", ref_audio=ref,
                            ref_text=v.get("ref_text", ""), description=v.get("description", ""))
        raise TTSError(f"引擎 {engine_id} 没有音色 {voice_id}")

"""本地 TTS worker 的按需启停。

16GB 显存放不下多个 TTS 同时常驻：需要某个引擎时，先停掉最久没用的受管 worker（只计算占显存的），
再启动目标 worker，轮询健康检查直到就绪。没有配置启动命令的 worker 视为外部服务，只做健康检查。
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import threading
import time
from typing import Optional
from urllib.parse import urlparse

import httpx

from ..config import Settings
from .base import TTSError
from .engines.registry import EngineRegistry, WorkerConfig

log = logging.getLogger(__name__)


class Supervisor:
    def __init__(self, registry: EngineRegistry, settings: Settings, http: httpx.Client):
        self.registry, self.settings, self.http = registry, settings, http
        self.procs: dict[str, subprocess.Popen] = {}
        self.last_used: dict[str, float] = {}
        self.starting: set[str] = set()
        # 本地渲染、按需加载与释放共享同一把锁，避免切换引擎时终止正在合成的进程。
        self.lifecycle = threading.RLock()
        self._reaper: Optional[threading.Thread] = None

    # ------------------------------------------------------------ 状态
    def worker(self, key: str) -> WorkerConfig:
        try:
            return self.registry.workers[key]
        except KeyError:
            raise TTSError(f"未知 TTS worker：{key}") from None

    def healthy(self, key: str, timeout: float = 2.0) -> bool:
        w = self.worker(key)
        if w.health is None:
            u = urlparse(w.url)
            try:
                with socket.create_connection((u.hostname, u.port or 80), timeout=timeout):
                    return True
            except OSError:
                return False
        try:
            return self.http.get(f"{w.url}{w.health}", timeout=timeout).status_code < 400
        except httpx.HTTPError:
            return False

    def alive(self, key: str) -> bool:
        p = self.procs.get(key)
        return p is not None and p.poll() is None

    def status(self, key: str) -> str:
        if key in self.starting:
            return "starting"
        if self.healthy(key, timeout=0.8):
            return "running"
        return "stopped" if self.worker(key).managed else "unavailable"

    def touch(self, key: str) -> None:
        self.last_used[key] = time.time()

    # ------------------------------------------------------------ 启停
    def ensure(self, key: str) -> None:
        """确保 worker 可用（必要时启动，并按 TTS_MAX_RESIDENT 停掉其他占显存的 worker）。"""
        w = self.worker(key)
        with self.lifecycle:
            if self.healthy(key):
                self.touch(key)
                return
            if not w.managed:
                raise TTSError(f"TTS 服务“{key}”没有运行（{w.url}），而且没有配置启动命令。请先手动启动它，"
                               f"或在引擎清单里配置 launch.cmd。")
            if w.vram_gb > 0:
                self._evict(except_key=key)
            self._start(w)
            self.touch(key)

    def _evict(self, except_key: str) -> None:
        with self.lifecycle:
            resident = [k for k in self.procs if k != except_key and self.alive(k)
                        and self.registry.workers[k].vram_gb > 0]
            limit = max(1, int(self.settings.tts_max_resident))
            resident.sort(key=lambda k: self.last_used.get(k, 0))
            while len(resident) >= limit:
                victim = resident.pop(0)
                log.info("为启动 %s 先停止 %s（同时常驻上限 %d）", except_key, victim, limit)
                self.stop(victim)

    def _start(self, w: WorkerConfig) -> None:
        exe = w.cmd[0]
        logs = self.settings.runtime_path / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        log_path = logs / f"tts_{w.key}.log"
        self.starting.add(w.key)
        try:
            with open(log_path, "ab") as fh:
                fh.write(f"\n===== {time.strftime('%F %T')} 启动：{' '.join(w.cmd)}\n".encode())
                fh.flush()
                try:
                    proc = subprocess.Popen(w.cmd, cwd=w.cwd or None, env={**os.environ, **w.env}, stdout=fh,
                                            stderr=subprocess.STDOUT, start_new_session=os.name != "nt")
                except FileNotFoundError as e:
                    raise TTSError(f"TTS 服务“{w.key}”的启动程序不存在或工作目录无效：{exe}。"
                                   "请按 docs/tts.md 安装，并检查引擎清单里的路径。") from e
            self.procs[w.key] = proc
            deadline = time.time() + w.startup_timeout_s
            while time.time() < deadline:
                if proc.poll() is not None:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-800:]
                    raise TTSError(f"TTS 服务“{w.key}”启动后退出（代码 {proc.returncode}），日志：{log_path}\n{tail}")
                if self.healthy(w.key, timeout=1.0):
                    log.info("TTS 服务 %s 已就绪（%.0fs）", w.key, w.startup_timeout_s - (deadline - time.time()))
                    return
                time.sleep(0.5)
            self.stop(w.key)
            raise TTSError(f"TTS 服务“{w.key}”在 {w.startup_timeout_s:.0f} 秒内没有就绪，日志：{log_path}")
        finally:
            self.starting.discard(w.key)

    def stop(self, key: str, timeout: float = 15.0) -> bool:
        with self.lifecycle:
            return self._stop(key, timeout)

    def _stop(self, key: str, timeout: float) -> bool:
        proc = self.procs.get(key)
        if proc is None or proc.poll() is not None:
            return False
        try:
            if os.name == "nt":
                # Windows 虚拟环境启动器会派生实际工作进程，需要一起停止。
                result = subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                                        capture_output=True, timeout=timeout)
                if result.returncode and proc.poll() is None:
                    raise TTSError(f"无法停止 TTS 服务“{key}”（taskkill 返回 {result.returncode}）")
            else:
                os.killpg(proc.pid, signal.SIGTERM)
            proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            if os.name == "nt":
                raise TTSError(f"停止 TTS 服务“{key}”超时")
            os.killpg(proc.pid, signal.SIGKILL)
            proc.wait(timeout=5)
        except ProcessLookupError:
            pass
        self.procs.pop(key, None)
        log.info("TTS 服务 %s 已停止", key)
        return True

    def stop_all(self) -> None:
        for key in list(self.procs):
            self.stop(key)

    # ------------------------------------------------------------ 空闲回收
    def start_reaper(self) -> None:
        if self.settings.tts_idle_min <= 0 or self._reaper is not None:
            return

        def loop():
            while True:
                time.sleep(30)
                limit = self.settings.tts_idle_min * 60
                for key in list(self.procs):
                    if self.alive(key) and time.time() - self.last_used.get(key, 0) > limit:
                        with self.lifecycle:
                            if time.time() - self.last_used.get(key, time.time()) > limit and self.alive(key):
                                log.info("TTS 服务 %s 空闲超过 %d 分钟，自动停止", key, self.settings.tts_idle_min)
                                self.stop(key)

        self._reaper = threading.Thread(target=loop, name="tts-reaper", daemon=True)
        self._reaper.start()

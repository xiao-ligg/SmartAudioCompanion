"""Gemini 用量计数：按本地日期记录调用次数和 token 数，可设每日调用上限。

数据存在 runtime/gemini-usage.json（只保留当天），重启后继续累计。
"""

from __future__ import annotations

import json
import logging
import threading
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

from .client import LLMUnavailable

log = logging.getLogger(__name__)


class QuotaExceeded(LLMUnavailable):
    """今日调用次数已达上限。按“暂不可用”处理：本轮改用千问并标注。"""


class UsageMeter:
    def __init__(self, path: Path, timezone: str, daily_limit: int = 0):
        self.path, self.tz, self.daily_limit = Path(path), ZoneInfo(timezone), daily_limit
        self._lock = threading.Lock()

    def _today(self) -> str:
        return datetime.now(self.tz).date().isoformat()

    def _load(self) -> dict[str, Any]:
        empty = {"date": self._today(), "calls": 0, "prompt_tokens": 0, "completion_tokens": 0}
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return empty
        return data if isinstance(data, dict) and data.get("date") == empty["date"] else empty

    def _save(self, data: dict) -> None:
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(data), encoding="utf-8")
        except OSError as e:  # 计数失败不影响对话
            log.warning("Gemini 用量写入失败：%s", e)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return {**self._load(), "daily_limit": self.daily_limit}

    def before_call(self) -> None:
        """发出请求前计数；达到上限时抛出 QuotaExceeded，不发请求。"""
        with self._lock:
            data = self._load()
            if self.daily_limit and data["calls"] >= self.daily_limit:
                raise QuotaExceeded(f"今日 Gemini 调用已达上限（{self.daily_limit} 次）")
            data["calls"] += 1
            self._save(data)

    def record(self, usage: Any) -> None:
        if usage is None:
            return
        with self._lock:
            data = self._load()
            data["prompt_tokens"] += int(getattr(usage, "prompt_tokens", 0) or 0)
            data["completion_tokens"] += int(getattr(usage, "completion_tokens", 0) or 0)
            self._save(data)

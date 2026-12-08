"""本地语音情绪识别：emotion2vec+（funasr）。

部署机（GPU）：iic/emotion2vec_plus_large；开发机（CPU）：iic/emotion2vec_plus_base。
输出 9 类：angry / disgusted / fearful / happy / neutral / other / sad / surprised / unknown。
结果只作为“声学线索”，不代表对方的真实内心。
"""

from __future__ import annotations

import os
import threading
from pathlib import Path

from ..schemas import EmotionScore
from .base import SERError, SERResult


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch

        return "cuda:0" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def normalize_label(label: str) -> str:
    """'难过/sad' → 'sad'；'<unk>' → 'unknown'。"""
    label = label.strip()
    if "/" in label:
        label = label.split("/")[-1]
    label = label.strip().lower()
    return "unknown" if label in {"<unk>", "unk", ""} else label


class Emotion2VecSER:
    name = "emotion2vec"

    def __init__(self, model_id: str, device: str = "auto", cache_dir: str | None = None):
        self.model_id = model_id
        self.device = device
        self.cache_dir = cache_dir
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    if self.cache_dir:
                        os.environ.setdefault("MODELSCOPE_CACHE", self.cache_dir)
                    try:
                        from funasr import AutoModel
                    except ImportError as e:
                        raise SERError('未安装 funasr，请执行 pip install -e ".[ser]"，或设置 SER_PROVIDER=none') from e
                    self._model = AutoModel(model=self.model_id, hub="ms", device=resolve_device(self.device),
                                            disable_update=True)
        return self._model

    def warmup(self) -> None:
        """预加载模型（首次加载在 CPU 上约十几秒），服务启动时在后台线程调用。"""
        self._load()

    def predict_file(self, wav_path: Path) -> SERResult:
        model = self._load()
        try:
            res = model.generate(str(wav_path), granularity="utterance", extract_embedding=False)
        except Exception as e:  # noqa: BLE001
            raise SERError(f"emotion2vec 推理失败：{e}") from e
        item = res[0] if isinstance(res, list) else res
        scores = [EmotionScore(label=normalize_label(lb), prob=float(p))
                  for lb, p in zip(item["labels"], item["scores"])]
        scores.sort(key=lambda s: s.prob, reverse=True)
        return SERResult(scores=scores, model=self.model_id)

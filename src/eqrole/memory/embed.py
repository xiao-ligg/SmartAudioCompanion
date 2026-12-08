"""文本向量：百炼 text-embedding-v4（千问系列，OpenAI 兼容接口）；没有 Key 时退回字符二元组哈希向量。

向量都做 L2 归一化，余弦相似度 = 点积。每条记忆保存生成它的 embed_model，换了模型会自动重算。
"""

from __future__ import annotations

import logging
import re
import zlib
from typing import Protocol

import numpy as np

from ..config import Settings

log = logging.getLogger(__name__)
_NON_WORD = re.compile(r"[^\w]+")


class Embedder(Protocol):
    name: str

    def embed(self, texts: list[str]) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


class HashEmbedder:
    """字符二元组哈希向量：余弦相似度近似于字符二元组重合度。离线、确定、零成本。"""

    def __init__(self, dim: int = 256):
        self.dim = dim
        self.name = f"hash-bigram-{dim}"

    def embed(self, texts: list[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            t = _NON_WORD.sub("", (text or "").lower())
            grams = [t[j:j + 2] for j in range(len(t) - 1)] or ([t] if t else [])
            for g in grams:
                out[i, zlib.crc32(g.encode()) % self.dim] += 1.0
        return _normalize(out)


class DashScopeEmbedder:
    BATCH = 10  # 百炼单次最多 10 条

    def __init__(self, settings: Settings):
        from openai import OpenAI

        self.model, self.dim = settings.embed_model, settings.embed_dim
        self.name = f"dashscope:{self.model}:{self.dim}"
        self.client = OpenAI(api_key=settings.dashscope_api_key, base_url=settings.dashscope_base_url,
                             timeout=settings.llm_timeout_s)

    def embed(self, texts: list[str]) -> np.ndarray:
        rows: list[list[float]] = []
        for i in range(0, len(texts), self.BATCH):
            batch = [t or " " for t in texts[i:i + self.BATCH]]
            resp = self.client.embeddings.create(model=self.model, input=batch, dimensions=self.dim,
                                                 encoding_format="float")
            rows += [d.embedding for d in sorted(resp.data, key=lambda d: d.index)]
        return _normalize(np.asarray(rows, dtype=np.float32))


def build_embedder(settings: Settings) -> Embedder:
    if settings.embed_provider == "dashscope" and settings.dashscope_api_key:
        return DashScopeEmbedder(settings)
    return HashEmbedder()

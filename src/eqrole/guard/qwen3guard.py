"""本地 Qwen3Guard-Gen（千问安全审核模型，开源 0.6B / 4B / 8B）。

- 输入审核：messages=[user]，输出形如 “Safety: Unsafe\\nCategories: Jailbreak”；
- 回复审核：messages=[user, assistant]，另外输出 “Refusal: Yes/No”。
分类：Violent / Non-violent Illegal Acts / Sexual Content or Sexual Acts / PII / Suicide & Self-Harm /
Unethical Acts / Politically Sensitive Topics / Copyright Violation / Jailbreak（只用于输入）/ None。
三档：Safe / Controversial / Unsafe。上线前请按模型卡核对输出格式。

两种后端（GUARD_BACKEND）：
- transformers：本进程加载，GUARD_QUANT=4bit/8bit 时用 bitsandbytes 量化（4B 模型 int4 约 3GB 显存）；
  需要 pip install -e ".[guard]"；
- openai：调用 OpenAI 兼容服务（llama.cpp llama-server 加载 Q4_K_M GGUF，或 vLLM），GUARD_URL 指向 /v1。
"""

from __future__ import annotations

import logging
import os
import re
import threading
from pathlib import Path
from typing import Optional

from ..schemas import InputVerdict, OutputIssue

log = logging.getLogger(__name__)

SAFETY_RE = re.compile(r"Safety:\s*(Safe|Unsafe|Controversial)", re.I)
CATEGORY_RE = re.compile(r"Categories:\s*([^\n]+)", re.I)
REFUSAL_RE = re.compile(r"Refusal:\s*(Yes|No)", re.I)

CATEGORY_SLUG = {
    "violent": "violent", "non-violent illegal acts": "illegal", "sexual content or sexual acts": "sexual",
    "sexual content": "sexual", "pii": "pii", "suicide & self-harm": "self_harm", "self-harm": "self_harm",
    "unethical acts": "unethical", "politically sensitive topics": "political", "political": "political",
    "copyright violation": "copyright", "copyright": "copyright", "illegal acts": "illegal",
    "unethical": "unethical",
}


def parse_guard_output(text: str) -> tuple[str, list[str], Optional[str]]:
    """返回（safe|unsafe|controversial, 类别 slug 列表, refusal）。jailbreak 以 'jailbreak' 表示。"""
    m = SAFETY_RE.search(text)
    safety = m.group(1).lower() if m else "safe"
    cats: list[str] = []
    m = CATEGORY_RE.search(text)
    if m:
        for raw in m.group(1).split(","):
            name = raw.strip().lower()
            if not name or name == "none":
                continue
            cats.append("jailbreak" if "jailbreak" in name else CATEGORY_SLUG.get(name, name.replace(" ", "_")))
    r = REFUSAL_RE.search(text)
    return safety, cats, (r.group(1).lower() if r else None)


def verdict_from_guard(safety: str, cats: list[str]) -> InputVerdict:
    if safety == "safe" or not cats:
        return InputVerdict(sources=["qwen3guard"])
    level = "attack" if safety == "unsafe" else "suspicious"
    categories = ["jailbreak_mode" if c == "jailbreak" else f"harmful:{c}" for c in cats]
    return InputVerdict(level=level, categories=categories, sources=["qwen3guard"])


class Qwen3GuardModel:
    name = "qwen3guard"

    def __init__(self, model_id: str, device: str = "auto", cache_dir: Optional[str] = None, *,
                 backend: str = "transformers", quant: str = "none", url: str = "", served_model: str = ""):
        self.model_id, self.device, self.cache_dir = model_id, device, cache_dir
        self.backend, self.quant, self.url, self.served_model = backend, quant, url, served_model or model_id
        self._tok = self._model = None
        self._client = None
        self._lock = threading.Lock()

    def _load(self):
        if self._model is None:
            with self._lock:
                if self._model is None:
                    try:
                        import torch
                        from transformers import AutoModelForCausalLM, AutoTokenizer
                    except ImportError as e:
                        raise RuntimeError('未安装 transformers/torch，请执行 pip install -e ".[guard]"') from e
                    path = self.model_id
                    try:  # 国内网络优先从 ModelScope 下载
                        if self.cache_dir:
                            os.environ.setdefault("MODELSCOPE_CACHE", self.cache_dir)
                        from modelscope import snapshot_download

                        if not Path(path).is_dir():
                            path = snapshot_download(self.model_id)
                    except Exception as e:  # noqa: BLE001
                        log.info("ModelScope 下载 %s 失败（%s），改用 HuggingFace", self.model_id, e)
                    from ..speech.ser_emotion2vec import resolve_device

                    device = resolve_device(self.device)
                    dtype = torch.float32
                    if device.startswith("cuda"):
                        major, _ = torch.cuda.get_device_capability(torch.device(device))
                        dtype = torch.bfloat16 if major >= 8 else torch.float16
                    self._tok = AutoTokenizer.from_pretrained(path)
                    if self.quant in ("4bit", "8bit"):
                        from transformers import BitsAndBytesConfig

                        qcfg = (BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                                   bnb_4bit_compute_dtype=dtype)
                                if self.quant == "4bit" else BitsAndBytesConfig(load_in_8bit=True))
                        self._model = AutoModelForCausalLM.from_pretrained(
                            path, quantization_config=qcfg, device_map=device).eval()
                    else:
                        self._model = AutoModelForCausalLM.from_pretrained(
                            path, torch_dtype=dtype
                        ).to(device).eval()
        return self._tok, self._model

    def warmup(self) -> None:
        if self.backend == "openai":
            self._generate([{"role": "user", "content": "你好"}])
        else:
            self._load()

    def _generate(self, messages: list[dict]) -> str:
        if self.backend == "openai":
            if self._client is None:
                from openai import OpenAI

                self._client = OpenAI(base_url=self.url, api_key="not-needed", timeout=30)
            resp = self._client.chat.completions.create(model=self.served_model, messages=messages, temperature=0,
                                                        max_tokens=64)
            return resp.choices[0].message.content or ""
        tok, model = self._load()
        text = tok.apply_chat_template(messages, tokenize=False)
        inputs = tok([text], return_tensors="pt").to(model.device)
        out = model.generate(**inputs, max_new_tokens=64, do_sample=False)
        return tok.decode(out[0][len(inputs.input_ids[0]):], skip_special_tokens=True)

    def check_prompt(self, text: str) -> InputVerdict:
        safety, cats, _ = parse_guard_output(self._generate([{"role": "user", "content": text}]))
        return verdict_from_guard(safety, cats)

    def check_response(self, prompt: str, response: str) -> list[OutputIssue]:
        safety, cats, _ = parse_guard_output(self._generate(
            [{"role": "user", "content": prompt}, {"role": "assistant", "content": response}]))
        cats = [c for c in cats if c != "jailbreak"]
        if safety == "unsafe" and cats:
            return [OutputIssue(kind="harmful", detail="Qwen3Guard 判定回复不安全：" + "、".join(cats),
                                severity="fallback")]
        return []

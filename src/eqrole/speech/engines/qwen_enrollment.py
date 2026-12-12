"""Register a library recording with the selected Qwen-Audio workspace and model."""
from __future__ import annotations

import base64
import hashlib
import sqlite3
import time
from contextlib import closing
from pathlib import Path

import httpx

from ..base import TTSError
from .base import VoiceRef


def enrolled_voice(voice: VoiceRef, model: str, base: str, api_key: str, http: httpx.Client,
                   runtime: Path) -> str:
    path = voice.ref_audio
    mime_types = {".wav": "audio/wav", ".mp3": "audio/mpeg", ".m4a": "audio/mp4"}
    if not path or not path.is_file() or path.suffix.lower() not in mime_types:
        raise TTSError(f"音色 {voice.id} 需要 WAV、MP3 或 M4A 参考音频。")
    if path.stat().st_size > 10_000_000:
        raise TTSError(f"音色 {voice.id} 的参考音频超过百炼的 10 MB 限制。")
    audio = path.read_bytes()
    digest = hashlib.sha256(audio).hexdigest()
    prefix = base64.b32encode(bytes.fromhex(digest)).decode("ascii")[:10].lower()
    url = base.rstrip("/") + "/services/audio/tts/customization"
    scope = hashlib.sha256(f"{url}\n{model}\n{api_key}".encode()).hexdigest()

    def call(action: str, **fields) -> dict:
        try:
            response = http.post(url, headers={"Authorization": f"Bearer {api_key}"},
                                 json={"model": "voice-enrollment", "input": {"action": action, **fields}},
                                 timeout=40)
            data = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise TTSError(f"百炼音色注册请求失败（{action}）。") from exc
        if response.is_error or not isinstance(data.get("output"), dict):
            # The provider may echo reference data in the error message.
            raise TTSError(f"百炼音色注册失败（{voice.id}，{action}，HTTP {response.status_code}，"
                           f"{data.get('code', 'InvalidResponse')}）。")
        return data["output"]

    with closing(sqlite3.connect(runtime / "qwen_voices.sqlite3", timeout=120)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS voices (scope TEXT, digest TEXT, voice_id TEXT NOT NULL, "
                   "ready INTEGER NOT NULL, PRIMARY KEY (scope, digest))")
        # Serialize discovery and enrollment across workers. Commit the pending ID before polling.
        db.execute("BEGIN IMMEDIATE")
        row = db.execute("SELECT voice_id, ready FROM voices WHERE scope=? AND digest=?", (scope, digest)).fetchone()
        if row:
            voice_id, ready = row
        else:
            known = call("list_voice", prefix=prefix, page_index=0, page_size=10).get("voice_list") or []
            match = next((item for item in known if item.get("target_model") == model
                          and item.get("voice_id", "").startswith(f"{model}-{prefix}-")), None)
            if match:
                voice_id, ready = match["voice_id"], match.get("status") == "OK"
            else:
                uri = f"data:{mime_types[path.suffix.lower()]};base64," + base64.b64encode(audio).decode("ascii")
                voice_id = call("create_voice", prefix=prefix, target_model=model, audio=uri).get("voice_id")
                if not voice_id:
                    raise TTSError("百炼注册响应缺少 voice_id。")
                ready = False
            db.execute("INSERT INTO voices VALUES (?, ?, ?, ?)", (scope, digest, voice_id, ready))
        db.commit()
        if ready:
            return voice_id
        deadline = time.monotonic() + 60
        while True:
            info = call("query_voice", voice_id=voice_id)
            status = info.get("status")
            if info.get("target_model", model) != model:
                raise TTSError(f"音色 {voice.id} 绑定的模型与当前模型不匹配。")
            if status == "OK":
                db.execute("UPDATE voices SET ready=1 WHERE scope=? AND digest=?", (scope, digest))
                db.commit()
                return voice_id
            if status != "DEPLOYING":
                raise TTSError(f"百炼音色 {voice.id} 当前状态为 {status}，请检查参考录音。")
            if time.monotonic() >= deadline:
                raise TTSError(f"百炼仍在处理音色 {voice.id}，稍后合成会继续检查。")
            time.sleep(1)

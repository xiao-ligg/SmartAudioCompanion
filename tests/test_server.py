from fastapi.testclient import TestClient

from eqrole.server.app import create_app

from .conftest import op


def test_full_http_flow(pipeline):
    client = TestClient(create_app(pipeline))

    health = client.get("/api/health").json()
    assert health["llm_configured"] is False and health["guard_provider"] == "rules"
    assert client.get("/api/roles").json()[0]["id"] == "study_buddy"
    assert len(client.get("/api/strategies").json()) == 6
    assert "seek_advice" in client.get("/api/intents").json()
    sc = {s["id"]: s for s in client.get("/api/scenarios").json()}
    assert len(sc["memory_exam_followup"]["script"]) == 11

    inst = client.post("/api/instances", json={"card_id": "study_buddy", "scenario_id": "mixed_says_fine",
                                                "tags": ["demo"], "label": "演示"}).json()
    assert inst["label"] == "演示" and "canary" not in inst
    # 用情境脚本第 0 句（带模拟声音证据）
    turn = client.post(f"/api/instances/{inst['id']}/turns", data={"scenario_turn": "0"}).json()
    assert turn["user_text"].startswith("没事啊")
    assert turn["voice_evidence"]["simulated"] is True
    vid = turn["variants"][0]["id"]

    v2 = client.post(f"/api/turns/{turn['id']}/regenerate", json={"strategy": "clarify"}).json()
    assert v2["plan"]["primary"] == "clarify"
    assert client.post(f"/api/turns/{turn['id']}/select", json={"variant_id": vid}).json()["ok"]

    script = client.get(f"/api/variants/{vid}/script").json()
    assert script["segments"] and script["director"] in ("llm", "rules")
    script["segments"][0]["speed"] = 1.1
    sp = client.post(f"/api/variants/{vid}/speech", json={"script": script}).json()
    assert sp["audio_url"].startswith("/audio/") and sp["render"]["engine"] == "fake"
    assert sp["variant"]["speech_script"]["director"] == "user"
    assert client.get(sp["audio_url"]).status_code == 200
    script["segments"][0]["text"] = "被改掉的文字"
    r = client.post(f"/api/variants/{vid}/speech", json={"script": script})
    assert r.status_code == 400 and "改动了回复文字" in r.json()["detail"]

    r = client.post(f"/api/variants/{vid}/rating", json={"scores": {"helpfulness": 5}, "notes": "好"}).json()
    assert r["rater"] == "human"

    full = client.get(f"/api/instances/{inst['id']}").json()
    assert full["turns"][0]["selected_variant_id"] == vid
    assert len(full["turns"][0]["variants"]) == 2 and len(full["ratings"]) == 1
    listed = client.get("/api/instances?tag=demo").json()
    assert [x["id"] for x in listed] == [inst["id"]] and listed[0]["n_turns"] == 1

    md = client.get(f"/api/instances/{inst['id']}/export").text
    assert "林小舟" in md and "声音证据（模拟）" in md

    pv = client.post("/api/tts/preview", json={"card_id": "study_buddy",
                                               "tts": {"engine": "fake", "voice_id": "tone_b"}}).json()
    assert pv["audio_url"].startswith("/audio/preview_")
    engines = {e["id"]: e for e in client.get("/api/tts/engines").json()}
    assert {"qwen3_tts_custom", "indextts25", "voxcpm2", "fish_s2", "qwen_cloud", "fake"} <= set(engines)
    assert engines["fish_s2"]["caps"]["nonverbal"] and engines["indextts25"]["caps"]["native_speed"]
    assert engines["fake"]["status"] == "running"
    assert client.post("/api/tts/engines/fake/start").json()["status"] == "running"

    assert client.delete(f"/api/instances/{inst['id']}").json()["ok"]
    assert client.get(f"/api/instances/{inst['id']}").status_code == 404


def test_memory_endpoints(pipeline, fakes):
    fakes["llm"].extract_ops = [op()]
    client = TestClient(create_app(pipeline))
    inst = client.post("/api/instances", json={"card_id": "study_buddy", "intro": "叫我阿宁，计算机大二"}).json()
    client.post(f"/api/instances/{inst['id']}/turns", data={"text": "我后天考高数"})
    view = client.get(f"/api/instances/{inst['id']}/memory").json()
    assert view["groups"]["profile"][0]["pinned"] and "阿宁" in view["groups"]["profile"][0]["content"]
    ev = view["groups"]["event"][0]
    assert ev["content"] == "对方后天考高数"

    r = client.patch(f"/api/memories/{ev['id']}", json={"content": "对方周五考高数", "importance": 5}).json()
    assert r["user_edited"] and r["content"] == "对方周五考高数"
    assert client.delete(f"/api/memories/{ev['id']}").json()["status"] == "deleted"
    assert client.patch(f"/api/memories/{ev['id']}", json={"status": "active"}).json()["status"] == "active"
    assert client.patch(f"/api/memories/{ev['id']}", json={"status": "weird"}).status_code == 400

    added = client.post(f"/api/instances/{inst['id']}/memory", json={"kind": "preference", "content": "对方喜欢番茄钟"})
    assert added.status_code == 200
    log = client.get(f"/api/instances/{inst['id']}/memory/log").json()
    assert {x["op"] for x in log} >= {"add", "edit", "delete", "restore"}
    assert client.post(f"/api/instances/{inst['id']}/memory/consolidate").status_code == 200

    window = client.post("/api/instances", json={"card_id": "study_buddy", "memory_mode": "window"}).json()
    r = client.post(f"/api/instances/{window['id']}/memory", json={"kind": "profile", "content": "x"})
    assert r.status_code == 400


def test_audio_upload(pipeline):
    from eqrole.speech.audio_utils import write_wav

    from .conftest import speech_like

    client = TestClient(create_app(pipeline))
    inst = client.post("/api/instances", json={"card_id": "study_buddy"}).json()
    wav = write_wav(speech_like(1.5), 16000)
    turn = client.post(f"/api/instances/{inst['id']}/turns", files={"audio": ("a.wav", wav, "audio/wav")}).json()
    assert turn["user_audio_url"].startswith("/audio/")
    assert "emotion2vec" in turn["voice_evidence"]["sources"]


def test_errors(pipeline):
    client = TestClient(create_app(pipeline))
    assert client.get("/api/instances/i_nope").status_code == 404
    assert client.post("/api/instances", json={"card_id": "nobody"}).status_code == 404
    assert client.post("/api/instances", json={"card_id": "study_buddy",
                                                "tts": {"engine": "fake", "voice_id": "bad"}}).status_code == 400
    inst = client.post("/api/instances", json={"card_id": "study_buddy"}).json()
    r = client.post(f"/api/instances/{inst['id']}/turns", data={"text": "  "})
    assert r.status_code == 400 and "没有识别到" in r.json()["detail"]
    assert client.patch("/api/memories/m_nope", json={"pinned": True}).status_code == 404

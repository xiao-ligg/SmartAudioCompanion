from fastapi.testclient import TestClient

from eqrole.llm.client import LLMUnavailable
from eqrole.server.app import create_app
from eqrole.store import Store

from .conftest import op


def test_voice_library_edits_visible_without_restart(pipeline):
    client = TestClient(create_app(pipeline))
    path = pipeline.settings.voice_library_file
    before = client.get("/api/tts/voices").json()
    with path.open("a", encoding="utf-8") as f:
        f.write("  - {id: new_voice, name: 新音色, ref_audio: refs/user_m.wav, ref_text: 参考文本二}\n")

    current = client.get("/api/tts/voices").json()
    engines = {e["id"]: e["voices"] for e in client.get("/api/tts/engines").json()}
    assert current == engines
    assert len(current["qwen3_tts_clone"]) == len(before["qwen3_tts_clone"]) + 1
    assert current["qwen3_tts_custom"] == before["qwen3_tts_custom"]
    assert current["qwen3_tts_clone"][-1]["available"]
    ref = pipeline.tts.registry.resolve_voice("qwen3_tts_clone", "new_voice")
    assert ref.ref_audio.is_file() and ref.ref_text == "参考文本二"


def test_upstream_failure_does_not_commit_turn_and_can_retry(pipeline, fakes):
    client = TestClient(create_app(pipeline))
    inst = pipeline.create_instance("study_buddy")
    llm = fakes["llm"]
    def unavailable(messages):
        if "你正在扮演" in messages[0]["content"]:
            raise LLMUnavailable("千问暂时没有响应，请稍后重试。")
    llm.json_hook = unavailable
    url = f"/api/instances/{inst.id}/turns"
    response = client.post(url, data={"text": "晚饭吃什么"})
    assert response.status_code == 503 and "稍后重试" in response.json()["detail"]
    assert not pipeline.store.get_instance(inst.id).turns
    llm.json_hook = None
    assert client.post(url, data={"text": "晚饭吃什么"}).is_success
    assert len(pipeline.store.get_instance(inst.id).turns) == 1


def test_custom_role_is_reusable_and_drives_the_instance(pipeline, fakes):
    client = TestClient(create_app(pipeline))
    draft = {"name": "  陈汐  ", "identity": "校园广播站主持人", "persona": "遇事会先听完来信",
             "sample_lines": ["这里是晚风电台。"], "voice_style": {"instruction": "轻声交谈"}}
    response = client.post("/api/roles", json=draft)
    assert response.status_code == 201
    card = response.json()
    assert card["name"] == "陈汐"
    assert Store(pipeline.store.db_path).custom_role(card["id"]).model_dump() == card
    assert card in client.get("/api/roles").json()
    assert client.post("/api/roles", json={**draft, "identity": " "}).status_code == 422
    preview = client.post("/api/tts/preview", json={"card_id": card["id"],
                                                   "tts": {"engine": "fake", "voice_id": "tone_a"}})
    assert preview.status_code == 200
    inst = client.post("/api/instances", json={"card_id": card["id"]}).json()
    assert inst["card"] == card and inst["tts"]["base_style"] == "轻声交谈"
    assert client.post(f"/api/instances/{inst['id']}/turns", data={"text": "今天的节目是什么？"}).is_success
    assert any("校园广播站主持人" in str(messages) for _, messages in fakes["llm"].calls)
    mixed = client.post("/api/instances", json={"card_id": card["id"], "scenario_id": "comfort_exam_fail"})
    assert mixed.is_success and mixed.json()["scenario_id"] == "comfort_exam_fail"
    assert client.post("/api/instances", json={"card_id": card["id"], "scenario_id": "missing"}).status_code == 404


def test_import_role_keeps_fields_and_assigns_a_fresh_id(pipeline):
    client = TestClient(create_app(pipeline))
    path = pipeline.settings.data_path / "roles" / "study_buddy.yaml"
    for content in (path.read_bytes(), pipeline.catalog.role("study_buddy").model_dump_json().encode()):
        response = client.post("/api/roles/import", files={"file": ("card", content)})
        assert response.status_code == 201
        card = response.json()
        assert card.pop("id") != "study_buddy"
        assert card == pipeline.catalog.role("study_buddy").model_dump(exclude={"id"})
    for bad in (b"name: [", b"{}", b"[]", b"\xff"):
        assert client.post("/api/roles/import", files={"file": ("bad.yaml", bad)}).status_code == 422
    assert client.post("/api/roles/import", files={"file": ("big.yaml", b"x" * 131073)}).status_code == 413
    assert len(client.get("/api/roles").json()) == 3


def test_model_controls_roundtrip(pipeline):
    client = TestClient(create_app(pipeline))
    payload = {"ser_provider": "none", "guard_provider": "rules", "input_rules": False}
    assert client.put("/api/model-controls", json=payload).json()["input_rules"] is False
    assert client.get("/api/health").json()["input_rules"] is False
    from eqrole.server.app import build_pipeline
    restored = build_pipeline(pipeline.settings.model_copy(update={"input_rules": True}))
    assert restored.settings.input_rules is False
    assert client.put("/api/model-controls", json={**payload, "guard_provider": "bad"}).status_code == 422


def test_model_controls_source_and_reset(pipeline):
    client = TestClient(create_app(pipeline))
    path = pipeline.settings.runtime_path / "model-controls.json"
    env = client.get("/api/health").json()["model_controls"]
    assert env["source"] == "env" and env["env"]["input_rules"] is True and not path.exists()
    h = client.put("/api/model-controls", json={**env["env"], "input_rules": False}).json()
    assert h["model_controls"]["source"] == "ui" and h["input_rules"] is False and path.exists()
    h = client.delete("/api/model-controls").json()
    assert h["model_controls"]["source"] == "env" and h["input_rules"] is True and not path.exists()


def test_scenario_creation_and_ai_pair(pipeline, fakes):
    client = TestClient(create_app(pipeline))
    scene = {"title": "开播前", "category": "comfort", "turns": [{"user": "我有点紧张。"}]}
    assert client.post("/api/scenarios", json={**scene, "turns": [{"user": " "}]}).status_code == 422
    background = client.post("/api/scenarios", json={"title": "等开场", "background": "校园礼堂后台"})
    assert background.status_code == 201 and not background.json()["turns"]
    saved = client.post("/api/scenarios", json=scene).json()
    assert pipeline.catalog.scenario(saved["id"]).title == scene["title"]
    pair = {"role": {"name": "小鹿", "identity": "电台编导", "persona": "沉着"}, "scenario": scene}
    fakes["llm"].json_hook = lambda messages: pair
    result = client.post("/api/studio/generate", json={"kind": "pair", "prompt": "设计搭档和排练情境"})
    assert result.status_code == 201
    material = result.json()
    card, sc = material["role"], material["scenario"]
    assert "role_ids" not in sc
    listed = next(s for s in client.get("/api/scenarios").json() if s["id"] == sc["id"])
    assert listed["script"][0]["turn"]["user"] == "我有点紧张。"
    assert client.post("/api/instances", json={"card_id": card["id"], "scenario_id": saved["id"]}).is_success
    inst = client.post("/api/instances", json={"card_id": "study_buddy", "scenario_id": sc["id"]}).json()
    fakes["llm"].json_hook = None
    turn = client.post(f"/api/instances/{inst['id']}/turns", data={"scenario_turn": 0})
    assert turn.json()["user_text"] == "我有点紧张。"


def test_legacy_scenario_is_available_to_any_role(pipeline):
    import json
    import sqlite3
    from contextlib import closing

    client = TestClient(create_app(pipeline))
    legacy = {"id": "sc_old", "title": "上台之前", "category": "comfort",
              "role_ids": ["previous_role"], "turns": [{"user": "我马上要上台了。"}]}
    with closing(sqlite3.connect(pipeline.store.db_path)) as db, db:
        db.execute("INSERT INTO custom_scenarios VALUES (?, ?)", (legacy["id"], json.dumps(legacy)))
    listed = next(s for s in client.get("/api/scenarios").json() if s["id"] == legacy["id"])
    assert "role_ids" not in listed
    inst = client.post("/api/instances", json={"card_id": "study_buddy", "scenario_id": legacy["id"]})
    assert inst.is_success and inst.json()["scenario_id"] == legacy["id"]
    imported = client.post("/api/scenarios", json=legacy)
    assert imported.status_code == 201 and "role_ids" not in imported.json()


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

    full = client.get(f"/api/instances/{inst['id']}").json()
    assert full["turns"][0]["selected_variant_id"] == vid
    assert len(full["turns"][0]["variants"]) == 2 and "ratings" not in full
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


def test_gemini_binding_over_api(pipeline):
    client = TestClient(create_app(pipeline))
    assert client.get("/api/health").json()["gemini"] == {"configured": False, "model": pipeline.settings.gemini_model,
                                                         "proxy": False, "usage": None}
    body = {"card_id": "study_buddy", "llm": {"understanding": "gemini"}}
    r = client.post("/api/instances", json=body)
    assert r.status_code == 400 and "GEMINI_API_KEY" in r.json()["detail"]
    pipeline.settings.gemini_api_key = "g-test"
    inst = client.post("/api/instances", json=body).json()
    assert inst["llm"] == {"understanding": "gemini", "generation": "qwen", "memory": "qwen"}
    assert client.get("/api/instances").json()[0]["llm"]["understanding"] == "gemini"
    assert client.get("/api/health").json()["gemini"]["usage"]["calls"] == 0

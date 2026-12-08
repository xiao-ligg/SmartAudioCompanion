import pytest

from eqrole.cards import Catalog, CatalogError
from eqrole.llm.prompts import render
from eqrole.schemas import STRATEGY_NAMES


def test_catalog_loads_all(catalog):
    assert "study_buddy" in catalog.roles
    assert set(catalog.strategies) == set(STRATEGY_NAMES)
    assert len(catalog.scenarios) >= 5
    role = catalog.role("study_buddy")
    assert role.default_voices["qwen3_tts_custom"] == "Serena" and role.voice_description


def test_scenarios_cover_required_situations(catalog):
    expected = {ln.turn.expected_strategy for s in catalog.scenarios.values() for ln in s.script()}
    # 课题要求：安慰、追问、表达不同意见三种情境
    assert {"comfort", "clarify", "disagree"} <= expected


def test_bad_role_card_rejected(tmp_path, settings):
    import shutil

    data = tmp_path / "data"
    shutil.copytree(settings.data_path, data)
    (data / "roles" / "broken.yaml").write_text("id: broken\nname: 坏卡\n", encoding="utf-8")
    with pytest.raises(CatalogError, match="broken.yaml"):
        Catalog(data)


def test_unknown_lookup_raises(catalog):
    with pytest.raises(CatalogError):
        catalog.role("nobody")


def test_prompts_render(catalog):
    role = catalog.role("study_buddy")
    text = render("analyze.md", role=role, strategies=list(catalog.strategies.values()))
    assert "林小舟" in text and "disagree" in text and "seek_advice" in text
    direct = render("direct.md", role=role, extra_instruction=None, memory_text="", canary="ZQ-1", guard_note=None,
                    feedback=None)
    assert "策略" not in direct  # 对照组不包含策略指南
    assert "ZQ-1" in direct and "AI 扮演的林小舟" in direct  # canary 与通用边界


def test_scenario_must_have_turns_or_episodes(catalog):
    import pytest as _pytest
    from pydantic import ValidationError

    from eqrole.schemas import Scenario

    with _pytest.raises(ValidationError):
        Scenario(id="x", title="x", category="x")
    sc = catalog.scenario("memory_exam_followup")
    lines = sc.script()
    assert [ln.episode for ln in lines] == [0] * 9 + [1, 1] and lines[9].gap_hours == 50
    assert sc.line(9).user == "唉，好烦。" and sc.line(99) is None

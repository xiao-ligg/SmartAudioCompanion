"""A/B 实验运行器：同一组情境脚本，分别用不同的回应模式 / 记忆模式各跑一遍。

- 用户台词固定（来自情境脚本），角色回复由各配置自己生成，历史也是各自的；
- 情境里的 voice_hint 会作为模拟声音证据注入，保证每次实验输入一致；
- 多次对话情境（episodes）用注入的时钟模拟时间间隔（例如“两天后”），并在每轮之后等待后台记忆整理完成，
  保证实验可复现；
- 每个实例打上 exp:<id>、mode:<mode>、mem:<memory_mode>、tts:<engine>、dir:<director> 标签，便于回放页筛选和报告汇总；
- 不合成语音、也没指定导演模式时，导演用 plain（不调用 LLM 导演，省钱）。比较“怎么说”请用 tts_compare.py。
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Callable, Iterable, Optional

from ..agent.pipeline import Pipeline
from ..schemas import MemoryMode, Mode, Scenario

TURN_GAP = timedelta(minutes=1)


def run_scenario(pipeline: Pipeline, scenario: Scenario, *, card_id: str, mode: Mode, exp_id: str,
                 memory_mode: MemoryMode = "layered", synthesize: bool = False,
                 start: Optional[datetime] = None, engine: Optional[str] = None,
                 director: Optional[str] = None) -> str:
    binding = pipeline.default_binding(pipeline.catalog.role(card_id), mode, engine=engine)
    binding.director = director or (binding.director if synthesize else "plain")
    inst = pipeline.create_instance(card_id, label=f"[{exp_id}] {scenario.title} · {mode} · {memory_mode}",
                                    tts=binding, mode=mode, memory_mode=memory_mode, scenario_id=scenario.id,
                                    tags=[f"exp:{exp_id}", f"mode:{mode}", f"mem:{memory_mode}",
                                          f"tts:{binding.engine}", f"dir:{binding.director}"])
    lines = scenario.script()
    span = timedelta(hours=sum(x.gap_hours for x in lines)) + TURN_GAP * len(lines)
    t = start or (datetime.now(timezone.utc).replace(microsecond=0) - span - timedelta(hours=1))
    for i, line in enumerate(lines):
        if i:
            t += timedelta(hours=line.gap_hours) if line.gap_hours else TURN_GAP
        turn = pipeline.run_turn(inst.id, text=line.turn.user, voice_hint=line.turn.voice_hint, mode=mode, at=t)
        pipeline.memory.flush()
        if synthesize and turn.selected_variant_id:
            pipeline.synthesize(turn.selected_variant_id)
    return inst.id


def run_experiment(pipeline: Pipeline, *, scenario_ids: Optional[Iterable[str]] = None,
                   modes: Iterable[Mode] = ("direct", "strategy"), memory_modes: Iterable[MemoryMode] = ("layered",),
                   card_id: Optional[str] = None, exp_id: Optional[str] = None, limit: Optional[int] = None,
                   synthesize: bool = False, engines: Optional[Iterable[str]] = None,
                   directors: Optional[Iterable[str]] = None, log: Callable[[str], None] = print) -> dict:
    exp_id = exp_id or datetime.now().strftime("%Y%m%d-%H%M%S")
    catalog = pipeline.catalog
    scenarios = [catalog.scenario(i) for i in scenario_ids] if scenario_ids else list(catalog.scenarios.values())
    if limit:
        scenarios = scenarios[:limit]
    runs = []
    for sc in scenarios:
        cid = card_id or (sc.role_ids[0] if sc.role_ids else next(iter(catalog.roles)))
        for memory_mode in memory_modes:
            for mode in modes:
                for engine in list(engines or [None]):
                    for director in list(directors or [None]):
                        log(f"[{exp_id}] {sc.id} · {mode} · {memory_mode} · {engine or '默认引擎'} · "
                            f"{director or '默认导演'} ……")
                        iid = run_scenario(pipeline, sc, card_id=cid, mode=mode, memory_mode=memory_mode,
                                           exp_id=exp_id, synthesize=synthesize, engine=engine, director=director)
                        inst = pipeline.store.get_instance(iid, with_turns=False)
                        runs.append({"scenario_id": sc.id, "mode": mode, "memory_mode": memory_mode, "card_id": cid,
                                     "engine": inst.tts.engine, "director": inst.tts.director, "instance_id": iid})
    return {"exp_id": exp_id, "runs": runs}

"""TTS 受控比较：同一批文字、同一份配音脚本（与引擎无关），按顺序切换引擎渲染，算客观指标，供盲听评分。

不同引擎的实例各自生成的文字不同，直接比较会混淆“说什么”和“怎么说”；这里先固定文字和配音脚本，
只比较“怎么说出来”。导演模式（llm / rules / plain）也可以一起比较（消融）。
"""

from __future__ import annotations

import logging
import uuid
from dataclasses import dataclass
from typing import Callable, Iterable, Optional

import yaml

from ..agent.pipeline import Pipeline
from ..schemas import Perception, SpeechScript, StrategyPlan, TTSBinding, VoiceStyle
from ..speech.audio_utils import read_wav, resample, write_wav
from .metrics import cer, chars_per_second

log = logging.getLogger(__name__)


@dataclass
class Item:
    key: str
    text: str
    plan: Optional[StrategyPlan] = None
    perception: Optional[Perception] = None


def items_from_yaml(path) -> tuple[str, list[Item]]:
    data = yaml.safe_load(open(path, encoding="utf-8"))
    items = []
    for it in data["items"]:
        plan = StrategyPlan(primary=it.get("strategy", "listen"), tone=it.get("tone", ""),
                            voice_style=VoiceStyle(instruction=it.get("voice", "")))
        perception = Perception(affect_hypothesis=it.get("affect", "")) if it.get("affect") else None
        items.append(Item(key=it["key"], text=it["text"], plan=plan, perception=perception))
    return data.get("card_id", "study_buddy"), items


def items_from_instances(pipeline: Pipeline, instance_ids: Iterable[str], limit: Optional[int] = None) -> list[Item]:
    out = []
    for iid in instance_ids:
        inst = pipeline.store.get_instance(iid)
        for t in inst.turns:
            v = t.selected_variant()
            if v and v.reply_text:
                out.append(Item(key=f"{iid}:{t.idx}", text=v.reply_text, plan=v.plan, perception=t.perception))
    return out[:limit] if limit else out


def run_comparison(pipeline: Pipeline, *, name: str, card_id: str, items: list[Item], engines: list[str],
                   directors: list[str], voices: Optional[dict[str, str]] = None, asr: bool = False,
                   ser: bool = False, log_fn: Callable[[str], None] = print) -> str:
    card = pipeline.catalog.role(card_id)
    voices = voices or {}
    bindings = {}
    for e in engines:
        voice = voices.get(e) or card.default_voices.get(e) or pipeline.tts.registry.voice_options(e)[0]["id"]
        bindings[e] = pipeline.tts.validate_binding(TTSBinding(engine=e, voice_id=voice,
                                                               base_style=card.voice_style.instruction))
    cid = pipeline.store.create_comparison(name, {"card_id": card_id, "engines": engines, "directors": directors,
                                                  "voices": {e: b.voice_id for e, b in bindings.items()},
                                                  "items": [i.key for i in items]})
    # 1) 每条、每种导演模式生成一次配音脚本：所有引擎共用（导演只看引擎无关的信息）
    scripts: dict[tuple[int, str], SpeechScript] = {}
    for idx, it in enumerate(items):
        for d in directors:
            any_binding = next(iter(bindings.values())).model_copy(update={"director": d})
            scripts[(idx, d)] = pipeline.director.make(it.text, plan=it.plan, perception=it.perception, card=card,
                                                       binding=any_binding)
        log_fn(f"[脚本] {idx + 1}/{len(items)} {it.key}")
    # 2) 按引擎依次渲染（启停管理器按需切换 worker，最多常驻 TTS_MAX_RESIDENT 个）
    asr_client = pipeline.asr if asr else None
    ser_model = pipeline.ser if ser else None
    for e in engines:
        log_fn(f"[引擎] {e}：启动中……")
        try:
            pipeline.tts.ensure_engine(e)
        except Exception as ex:  # noqa: BLE001
            log_fn(f"[引擎] {e} 启动失败，跳过：{ex}")
            for idx, it in enumerate(items):
                for d in directors:
                    pipeline.store.add_tts_sample(cid, item_idx=idx, item_key=it.key, text=it.text, engine=e,
                                                  voice_id=bindings[e].voice_id, director=d,
                                                  script=scripts[(idx, d)], audio_path=None, render=None,
                                                  error=str(ex)[:500])
            continue
        for idx, it in enumerate(items):
            for d in directors:
                script = scripts[(idx, d)]
                try:
                    wav, info = pipeline.tts.render(script, bindings[e])
                except Exception as ex:  # noqa: BLE001
                    log_fn(f"  {it.key}/{d} 渲染失败：{ex}")
                    pipeline.store.add_tts_sample(cid, item_idx=idx, item_key=it.key, text=it.text, engine=e,
                                                  voice_id=bindings[e].voice_id, director=d, script=script,
                                                  audio_path=None, render=None, error=str(ex)[:500])
                    continue
                fname = f"tts_{cid}_{uuid.uuid4().hex[:8]}.wav"
                (pipeline.settings.audio_dir / fname).write_bytes(wav)
                metrics = {"duration_s": info.duration_s, "rtf": info.rtf, "infer_ms": info.infer_ms,
                           "cps": chars_per_second(it.text, info.duration_s), "dropped": info.dropped}
                x, sr = read_wav(wav)
                if asr_client is not None:
                    try:
                        res = asr_client.transcribe(write_wav(resample(x, sr, 16000), 16000))
                        metrics.update(asr_text=res.text, cer=cer(it.text, res.text), asr_emotion=res.emotion)
                    except Exception as ex:  # noqa: BLE001
                        metrics["asr_error"] = str(ex)[:200]
                if ser_model is not None:
                    try:
                        path = pipeline.settings.audio_dir / fname
                        top = ser_model.predict_file(path).scores[0]
                        metrics.update(ser_label=top.label, ser_prob=round(top.prob, 3))
                    except Exception as ex:  # noqa: BLE001
                        metrics["ser_error"] = str(ex)[:200]
                pipeline.store.add_tts_sample(cid, item_idx=idx, item_key=it.key, text=it.text, engine=e,
                                              voice_id=bindings[e].voice_id, director=d, script=script,
                                              audio_path=fname, render=info, metrics=metrics)
            log_fn(f"  {e} {idx + 1}/{len(items)} 完成")
    return cid


def summarize_comparison(pipeline: Pipeline, comparison_id: str) -> tuple[list[dict], str]:
    """客观指标 + 盲听评分的汇总（按 引擎 × 导演模式）。"""
    from collections import defaultdict
    from statistics import mean, stdev

    data = pipeline.store.get_comparison(comparison_id)
    ratings = pipeline.store.listen_ratings(comparison_id)
    by_sample = defaultdict(list)
    for r in ratings:
        by_sample[r["sample_id"]].append(r)
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    rows = []
    for smp in data["samples"]:
        row = {"comparison_id": comparison_id, "item_key": smp["item_key"], "engine": smp["engine"],
               "director": smp["director"], "voice_id": smp["voice_id"], "error": smp["error"] or "",
               **{k: v for k, v in smp["metrics"].items() if not isinstance(v, (list, dict))}}
        rs = by_sample.get(smp["id"], [])
        dims = sorted({k for r in rs for k in r["scores"]})
        for d in dims:
            vals = [r["scores"][d] for r in rs if d in r["scores"]]
            row[f"mos_{d}"] = round(mean(vals), 2)
        row["n_ratings"] = len(rs)
        row["best_votes"] = sum(r["best"] for r in rs)
        rows.append(row)
        groups[(smp["engine"], smp["director"])].append({"sample": smp, "ratings": rs})

    def ci(vals):
        if len(vals) < 2:
            return f"{mean(vals):.2f}" if vals else "—"
        return f"{mean(vals):.2f}±{1.96 * stdev(vals) / len(vals) ** 0.5:.2f}"

    dims = sorted({k for r in ratings for k in r["scores"]})
    names = {"naturalness": "自然度", "appropriateness": "情绪适切", "restraint": "不夸张", "character_fit": "角色贴合",
             "clarity": "清晰度"}
    head = ["引擎", "导演", "样本", "失败", "RTF", "字错误率", "语速（字/秒）"] + [names.get(d, d) for d in dims] + ["选为最佳"]
    lines = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    for (engine, director), group in sorted(groups.items()):
        ok = [g for g in group if not g["sample"]["error"]]
        m = [g["sample"]["metrics"] for g in ok]
        rtf = [x["rtf"] for x in m if "rtf" in x]
        cers = [x["cer"] for x in m if "cer" in x]
        cps = [x["cps"] for x in m if "cps" in x]
        cells = [engine, director, str(len(group)), str(len(group) - len(ok)),
                 f"{mean(rtf):.2f}" if rtf else "—", f"{mean(cers):.1%}" if cers else "—",
                 f"{mean(cps):.1f}" if cps else "—"]
        for d in dims:
            cells.append(ci([r["scores"][d] for g in ok for r in g["ratings"] if d in r["scores"]]))
        n_rated = sum(len(g["ratings"]) for g in ok)
        best = sum(r["best"] for g in ok for r in g["ratings"])
        cells.append(f"{best}/{n_rated}" if n_rated else "—")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "注：RTF = 推理耗时 / 音频时长（不含引擎启动）；字错误率用千问 ASR 转写回来与原文比较；",
              "盲听分数为 1–5 分的均值 ± 95% 置信区间。"]
    return rows, "\n".join(lines)

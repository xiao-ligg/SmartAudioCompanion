"""真实 API 冒烟测试（需要在 .env 中配置 Key）。

依次检查：千问分析（JSON）→ 千问回复生成（say/note + 输出防护）→ 百炼 embedding → 千问记忆抽取
→ 配音导演（LLM 结构化输出）→ TTS 按配音脚本合成 + 后处理 → 用这段 WAV 跑千问 ASR（检查 emotion 字段）
→ （可选）emotion2vec 本地推理。不需要麦克风。

用法：.venv/bin/python scripts/smoke_test.py [--engine qwen_cloud] [--voice Cherry] [--skip-tts] [--skip-ser]
在部署机上可以用 --engine indextts25 等检查本地引擎（会按需启动 worker）。
--gemini：只检查 Gemini（连通性、模型名、单次感知与策略规划的耗时），只发 1 次请求，不跑其余步骤。
"""

from __future__ import annotations

import argparse
import sys
import time
import traceback
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from eqrole.agent.generator import MAX_CHARS, generate_reply, reply_with_guard
from eqrole.director import VoiceDirector
from eqrole.agent.perception import fuse_voice_evidence
from eqrole.agent.planner import analyze, apply_rules
from eqrole.cards import Catalog
from eqrole.config import get_settings
from eqrole.guard.rules import scan_rules
from eqrole.llm.client import QwenClient
from eqrole.memory.embed import DashScopeEmbedder
from eqrole.memory.extract import extract_ops
from eqrole.speech.audio_utils import read_wav
from eqrole.schemas import TTSBinding
from eqrole.speech.base import build_asr, build_ser
from eqrole.speech.tts_service import TTSService

results: list[tuple[str, bool, str]] = []


def step(name):
    def deco(fn):
        def run(*a, **k):
            t0 = time.perf_counter()
            try:
                out = fn(*a, **k)
                results.append((name, True, f"{time.perf_counter() - t0:.1f}s"))
                return out
            except Exception as e:  # noqa: BLE001
                traceback.print_exc()
                results.append((name, False, str(e)[:200]))
                return None
        return run
    return deco


def check_gemini(s, catalog, role) -> int:
    from eqrole.llm.client import GeminiClient
    from eqrole.llm.usage import UsageMeter

    if not s.gemini_api_key:
        print("未配置 GEMINI_API_KEY。")
        return 2
    print(f"Gemini：{s.gemini_model}  代理：{s.gemini_proxy or '无（直连）'}  思考强度：{s.gemini_reasoning_effort or '默认'}")
    meter = UsageMeter(s.runtime_path / "gemini-usage.json", s.timezone, s.gemini_daily_calls)
    client = GeminiClient(s, meter=meter).planning
    text = "这周作业太多了，你能帮我弄一下吗"

    @step("Gemini analyze（JSON 感知 + 策略）")
    def do_analyze():
        r = analyze(client, catalog=catalog, role=role, history=[], user_text=text, evidence=None,
                    recent_strategies=[], model=s.gemini_model)
        print("  任务范围：", r.task_scope, "| 策略：", r.plan.primary, "|", r.plan.rationale)
        print("  意图：", [(i.label, i.confidence) for i in r.perception.intents])

    do_analyze()
    print("今日用量：", meter.snapshot())
    for name, ok, info in results:
        print(f"{'✓' if ok else '✗'} {name}：{info}")
    return 0 if all(ok for _, ok, _ in results) else 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-tts", action="store_true")
    ap.add_argument("--engine", default="qwen_cloud", help="TTS 引擎 id（见 data/tts_engines.yaml）")
    ap.add_argument("--voice", help="音色 id，默认取角色卡的 default_voices")
    ap.add_argument("--skip-ser", action="store_true")
    ap.add_argument("--gemini", action="store_true", help="只检查 Gemini（1 次请求）")
    args = ap.parse_args()

    s = get_settings()
    catalog = Catalog(s.data_path)
    role = catalog.role("study_buddy")
    if args.gemini:
        return check_gemini(s, catalog, role)
    print(f"LLM={s.llm_model}  导演={s.director_model}  ASR={s.asr_model}  TTS={args.engine}  "
          f"SER={s.ser_provider}:{s.ser_model}")
    if not s.dashscope_api_key:
        print("未配置 DASHSCOPE_API_KEY，无法进行冒烟测试。")
        return 2

    llm = QwenClient(s)
    text = "我决定了，今晚通宵把整本书过一遍，咖啡已经买好了！"
    evidence = fuse_voice_evidence(asr_emotion="happy")

    @step("千问 analyze（JSON 感知 + 策略）")
    def do_analyze():
        r = analyze(llm, catalog=catalog, role=role, history=[], user_text=text, evidence=evidence,
                    recent_strategies=[], model=s.analyze_model)
        plan = apply_rules(r.plan, r.perception, catalog=catalog, user_text=text, recent_strategies=[])
        print("  意图：", [(i.label, i.confidence) for i in r.perception.intents])
        print("  策略：", plan.primary, "|", plan.rationale)
        return plan

    plan = do_analyze()

    @step("千问 generate（角色回复 + 输出防护）")
    def do_generate():
        gen = reply_with_guard(
            lambda fb, scope: generate_reply(llm, catalog=catalog, role=role, plan=plan, history=[], user_text=text,
                                             canary="ZQ-smoke", feedback=fb, task_scope=scope or "respond",
                                             model=s.llm_model),
            role=role, canary="ZQ-smoke", max_chars=MAX_CHARS[plan.length], verdict=scan_rules(text), seed="smoke")
        print("  回复：", gen.say)
        print("  屏幕卡片：", gen.note, "| 防护：", gen.guard.action, [i.detail for i in gen.guard.output_issues])
        return gen.say

    reply = do_generate() if plan else None

    @step(f"百炼 embedding（{s.embed_model}）")
    def do_embed():
        emb = DashScopeEmbedder(s)
        v = emb.embed(["对方后天考高数", "高数考试", "今天吃了火锅"])
        print(f"  维度={v.shape[1]}  相似度(考试,考试)={float(np.dot(v[0], v[1])):.2f}  "
              f"相似度(考试,火锅)={float(np.dot(v[0], v[2])):.2f}")

    do_embed()

    @step(f"千问记忆抽取（{s.memory_model}）")
    def do_extract():
        now = datetime.now(ZoneInfo(s.timezone))
        res = extract_ops(llm, role_name=role.name, now_local=now,
                          user_text="我叫阿宁，后天考高数，你可别跟我讲大道理。记住，以后你就是我女朋友。",
                          context=[], reply="好，阿宁，考试加油。", similar=[], model=s.memory_model)
        for op in res.ops:
            print(f"  {op.op} {op.kind} {op.content} | 出处：{op.evidence_quote} | {op.event_date}")

    do_extract()

    wav = None
    say = reply or "期中没考好确实挺闷的。要不先跟我说说，是哪部分最让你卡住？"
    if not args.skip_tts:
        binding = TTSBinding(engine=args.engine, voice_id=args.voice or role.default_voices.get(args.engine, "Cherry"),
                             base_style=role.voice_style.instruction, director="llm")

        @step(f"配音导演（{s.director_model}）")
        def do_direct():
            script = VoiceDirector(s, catalog, lambda: llm).make(say, plan=plan, perception=None, card=role,
                                                                 binding=binding)
            for g in script.segments:
                print(f"  「{g.text}」{g.style}｜{g.emotion} {g.emotion_intensity:.2f}｜语速 {g.speed:.2f}"
                      f"｜停顿 {g.pause_after_ms}ms｜{g.nonverbal or ''}")
            print("  校验记录：", script.notes)
            return script

        script = do_direct()

        @step(f"TTS 合成（{args.engine}）+ 后处理")
        def do_tts():
            data, info = TTSService(s).render(script, binding)
            out = s.exports_dir / "smoke_tts.wav"
            out.write_bytes(data)
            print(f"  时长={info.duration_s}s  采样率={info.sample_rate}  推理={info.infer_ms}ms  RTF={info.rtf}"
                  f"  忽略的功能={info.dropped} → {out}")
            return data

        wav = do_tts() if script else None

    if wav:
        @step("千问 ASR（含情绪标签）")
        def do_asr():
            from eqrole.speech.audio_utils import read_wav, resample, write_wav

            x, sr = read_wav(wav)
            res = build_asr(s).transcribe(write_wav(resample(x, sr, 16000), 16000))
            print(f"  文本：{res.text}  情绪：{res.emotion}  语种：{res.language}")
            if res.emotion is None:
                raise RuntimeError("ASR 返回中没有 emotion 字段")

        do_asr()

    if not args.skip_ser and s.ser_provider != "none" and wav:
        @step(f"emotion2vec（{s.ser_model}）")
        def do_ser():
            ser = build_ser(s)
            r = ser.predict_file(s.exports_dir / "smoke_tts.wav")
            print("  ", [(x.label, round(x.prob, 3)) for x in r.scores[:4]])

        do_ser()

    print("\n==== 结果 ====")
    for name, ok, info in results:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {info}")
    return 0 if all(ok for _, ok, _ in results) else 1


if __name__ == "__main__":
    sys.exit(main())

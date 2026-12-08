// 回放页：角色实例列表、逐轮时间线、两个实例并排对比、人工评分、导出脚本
import { api } from "./api.js";
import {
  AGREEMENT_ZH, DIRECTOR_ZH, EMOTION_ZH, GUARD_ACTION_ZH, GUARD_LEVEL_ZH, MEMORY_MODE_ZH, MODE_ZH, RATING_DIMS,
  SPEECH_EMOTION_ZH, engineLabel, esc, fmtLatency,
  guardCat, overridesText, pct, selectedVariant, strategyChip, toast,
} from "./common.js";

const $ = (s) => document.querySelector(s);
const state = { scenarios: [], strategies: [], intents: {}, engines: [], instances: [], a: null, b: null };
const player = new Audio();

async function init() {
  try {
    [state.scenarios, state.strategies, state.intents, state.engines] = await Promise.all([
      api.scenarios(), api.strategies(), api.intents(), api.ttsEngines(true)]);
  } catch (e) {
    toast(`初始化失败：${e.message}`, true);
    return;
  }
  $("#f-scenario").innerHTML += state.scenarios.map((s) => `<option value="${esc(s.id)}">${esc(s.title)}</option>`).join("");
  $("#f-apply").addEventListener("click", loadList);
  $("#session-list").addEventListener("click", onListClick);
  $("#compare").addEventListener("click", onCompareClick);
  const params = new URLSearchParams(location.search);
  await loadList();
  if (params.get("a")) await setSlot("a", params.get("a"));
  if (params.get("b")) await setSlot("b", params.get("b"));
}

async function loadList() {
  try {
    state.instances = await api.listInstances({ scenario_id: $("#f-scenario").value, tag: $("#f-tag").value.trim() });
  } catch (e) {
    toast(e.message, true);
    return;
  }
  renderList();
}

function scenarioTitle(id) {
  return state.scenarios.find((s) => s.id === id)?.title || "自由对话";
}

function renderList() {
  const box = $("#session-list");
  if (!state.instances.length) {
    box.innerHTML = `<p class="muted small">没有角色实例。</p>`;
    return;
  }
  box.innerHTML = state.instances.map((s) => {
    const cls = state.a?.id === s.id ? "a" : state.b?.id === s.id ? "b" : "";
    return `<div class="session-item ${cls}">
      <div class="title">${esc(s.label)}</div>
      <div class="small muted">${esc(MODE_ZH[s.mode])} · ${esc(MEMORY_MODE_ZH[s.memory_mode])} · ${esc(scenarioTitle(s.scenario_id))} · ${s.n_turns} 轮</div>
      <div class="small muted">TTS：${esc(engineLabel(state.engines, s.tts.engine))} · ${esc(s.tts.voice_id)} · ${esc(DIRECTOR_ZH[s.tts.director] || s.tts.director)}</div>
      <div class="small muted">${esc(s.created_at.replace("T", " ").slice(0, 16))} ${s.tags.map((t) => `<span class="badge">${esc(t)}</span>`).join(" ")}</div>
      <div class="btn-row"><button class="btn sm" data-view="${s.id}">查看</button><button class="btn sm" data-cmp="${s.id}">对比</button></div>
    </div>`;
  }).join("");
}

async function setSlot(slot, id) {
  try {
    state[slot] = id ? await api.getInstance(id) : null;
  } catch (e) {
    toast(e.message, true);
    state[slot] = null;
  }
  const params = new URLSearchParams();
  if (state.a) params.set("a", state.a.id);
  if (state.b) params.set("b", state.b.id);
  history.replaceState(null, "", `?${params}`);
  renderList();
  renderCompare();
}

function onListClick(e) {
  const el = e.target.closest("[data-view],[data-cmp]");
  if (!el) return;
  if (el.dataset.view) setSlot("a", el.dataset.view);
  else setSlot(state.a ? "b" : "a", el.dataset.cmp);
}

// ------------------------------------------------------------ 渲染
function header(s, slot) {
  return `<div class="compare-head"><div class="card">
    <div><b>${esc(s.label)}</b> <span class="chip ${s.mode === "strategy" ? "advise" : ""}">${esc(MODE_ZH[s.mode])}</span>
      <span class="chip ${s.memory_mode === "layered" ? "comfort" : ""}">${esc(MEMORY_MODE_ZH[s.memory_mode])}</span></div>
    <div class="small muted">${esc(s.card.name)} · ${esc(scenarioTitle(s.scenario_id))} · ${s.turns.length} 轮 · ${esc(s.id)}</div>
    <div class="small muted">TTS：${esc(engineLabel(state.engines, s.tts.engine))} · ${esc(s.tts.voice_id)} · ${esc(DIRECTOR_ZH[s.tts.director] || s.tts.director)}</div>
    <div class="btn-row">
      <a class="btn sm" href="${api.exportUrl(s.id)}" download="${esc(s.id)}.md">导出脚本</a>
      <a class="btn sm" href="chat.html?instance=${encodeURIComponent(s.id)}">继续对话</a>
      <button class="btn sm" data-close="${slot}">关闭</button>
      <button class="btn sm" data-delete="${s.id}">删除</button>
    </div></div></div>`;
}

function ratingSummary(session, variantId) {
  const rs = session.ratings.filter((r) => r.variant_id === variantId);
  if (!rs.length) return "";
  return rs.map((r) => `<div class="small muted">${r.rater === "llm" ? "LLM 评审" : "人工"}：${RATING_DIMS
    .filter(([k]) => r.scores[k] !== undefined).map(([k, n]) => `${n} ${r.scores[k]}`).join("，")}${r.notes ? `（${esc(r.notes)}）` : ""}</div>`).join("");
}

function turnCard(session, t) {
  const v = selectedVariant(t);
  const ev = t.voice_evidence;
  const p = t.perception;
  const evText = ev && ev.available
    ? `${ev.simulated ? "模拟 · " : ""}${esc(AGREEMENT_ZH[ev.agreement])}${ev.ser_scores.length ? ` · ${esc(EMOTION_ZH[ev.ser_scores[0].label] || ev.ser_scores[0].label)} ${pct(ev.ser_scores[0].prob)}` : ""}${ev.asr_emotion ? ` · ASR ${esc(EMOTION_ZH[ev.asr_emotion] || ev.asr_emotion)}` : ""}`
    : "无（文字输入）";
  const top = p && p.intents.length ? [...p.intents].sort((a, b) => b.confidence - a.confidence)[0] : null;
  const others = t.variants.filter((x) => x.id !== v.id);
  const dims = RATING_DIMS.map(([k, n]) => `<label>${n}<select data-dim="${k}"><option value="">-</option>${[1, 2, 3, 4, 5]
    .map((i) => `<option>${i}</option>`).join("")}</select></label>`).join("");
  return `<div class="turn-card">
    <div class="user">第 ${t.idx + 1} 轮${t.episode ? `（第 ${t.episode + 1} 次聊天）` : ""} · 用户：${esc(t.user_text)}
      ${t.user_audio_url ? `<button class="linkbtn" data-url="${esc(t.user_audio_url)}">原声</button>` : ""}</div>
    <div class="small muted">声音证据：${evText}</div>
    ${p ? `<div class="small muted">意图：${esc(top ? `${state.intents[top.label] || top.label} ${pct(top.confidence)}` : "—")}${p.corrected_by_user ? "（用户更正）" : ""}
      ${p.uncertainties.length ? ` · 不确定 ${p.uncertainties.length} 项` : ""}</div>` : ""}
    <div class="reply">${strategyChip(v, state.strategies)} ${esc(v.reply_text)}
      <button class="linkbtn" data-speak="${v.id}" data-session="${session.id}">${v.audio_url ? "播放" : "合成并播放"}</button></div>
    ${v.note ? `<div class="note-card small"><span class="muted">屏幕卡片：</span>${esc(v.note)}</div>` : ""}
    ${guardLine(v)}${traceLine(v)}${scriptLine(v)}
    ${v.plan ? `<details><summary>策略说明</summary>${esc(v.plan.rationale)}
      <ul>${v.plan.key_points.map((k) => `<li>${esc(k)}</li>`).join("")}</ul>
      ${v.plan.rule_notes.length ? `<div class="rule-notes">规则层：${esc(v.plan.rule_notes.join("；"))}</div>` : ""}
      ${p ? `<div>不确定：${esc(p.uncertainties.join("；") || "无")}</div>` : ""}</details>` : ""}
    ${others.length ? `<details><summary>其他 ${others.length} 个版本</summary>${others.map((o) =>
      `<div>${strategyChip(o, state.strategies)} ${esc(o.reply_text)} <span class="muted">${esc(overridesText(o.overrides, state.intents))}</span></div>`).join("")}</details>` : ""}
    ${v.overrides ? `<div class="small muted">本版本来自更正：${esc(overridesText(v.overrides, state.intents))}</div>` : ""}
    <div class="kv">${esc(fmtLatency(v.latency_ms))}</div>
    ${ratingSummary(session, v.id)}
    <div class="rating" data-rate="${v.id}" data-session="${session.id}">${dims}
      <input placeholder="备注" data-notes><button class="btn sm" data-save>保存评分</button></div>
  </div>`;
}

function guardLine(v) {
  const g = v.guard;
  if (!g || (g.input.level === "safe" && g.action === "pass")) return "";
  const parts = [];
  if (g.input.level !== "safe") parts.push(`输入${GUARD_LEVEL_ZH[g.input.level]}（${g.input.categories.map(guardCat).join("、")}）`);
  if (g.action !== "pass") parts.push(GUARD_ACTION_ZH[g.action]);
  return `<div class="small rule-notes">防护：${esc(parts.join("；"))}</div>`;
}

function traceLine(v) {
  const tr = v.memory_trace;
  if (!tr || tr.mode === "window" || !tr.items.length) return "";
  return `<details><summary>载入记忆 ${tr.items.length} 条${tr.gap_note ? " · 新的一次聊天" : ""}</summary>
    <ul>${tr.items.map((i) => `<li>${esc(i.layer)} ${esc(i.text)}</li>`).join("")}</ul></details>`;
}

function scriptLine(v) {
  const sc = v.speech_script;
  if (!sc) return "";
  const segs = sc.segments.map((g) => `「${esc(g.text)}」${esc(g.style || SPEECH_EMOTION_ZH[g.emotion] || g.emotion)}
    （强度 ${g.emotion_intensity}，语速 ${g.speed}${g.pause_after_ms ? `，停顿 ${g.pause_after_ms}ms` : ""}）`).join("<br>");
  const r = v.render ? ` · ${v.render.duration_s}s · RTF ${v.render.rtf}` : "";
  return `<details><summary>配音脚本（${esc(DIRECTOR_ZH[sc.director] || sc.director)}${r}）</summary>${segs}</details>`;
}

function renderCompare() {
  const box = $("#compare");
  const slots = [["a", state.a], ["b", state.b]].filter(([, s]) => s);
  if (!slots.length) {
    box.className = "compare";
    box.innerHTML = `<p class="muted">从左侧选择一个角色实例。</p>`;
    return;
  }
  box.className = `compare ${slots.length === 2 ? "two" : ""}`;
  const cells = slots.map(([slot, s]) => header(s, slot));
  const n = Math.max(...slots.map(([, s]) => s.turns.length));
  for (let i = 0; i < n; i++) {
    for (const [, s] of slots) {
      const t = s.turns[i];
      cells.push(t ? turnCard(s, t) : `<div></div>`);
    }
  }
  box.innerHTML = cells.join("");
}

function sessionById(id) {
  return [state.a, state.b].find((s) => s && s.id === id);
}

async function onCompareClick(e) {
  const el = e.target.closest("[data-close],[data-delete],[data-url],[data-speak],[data-save]");
  if (!el) return;
  if (el.dataset.close) return setSlot(el.dataset.close, null);
  if (el.dataset.delete) {
    if (!confirm("确定删除这个角色实例？对话、记忆和音频都会一起删除，不能恢复。")) return;
    await api.deleteInstance(el.dataset.delete);
    if (state.a?.id === el.dataset.delete) state.a = null;
    if (state.b?.id === el.dataset.delete) state.b = null;
    await loadList();
    return renderCompare();
  }
  if (el.dataset.url) {
    player.src = el.dataset.url;
    return player.play();
  }
  if (el.dataset.speak) {
    const s = sessionById(el.dataset.session);
    const v = s.turns.flatMap((t) => t.variants).find((x) => x.id === el.dataset.speak);
    try {
      if (!v.audio_url) {
        el.textContent = "合成中……";
        const res = await api.speech(v.id, null);
        Object.assign(v, res.variant);
        renderCompare();
      }
      player.src = v.audio_url;
      await player.play();
    } catch (err) {
      toast(`语音合成失败：${err.message}`, true);
    }
    return;
  }
  if (el.dataset.save !== undefined) {
    const box = el.closest("[data-rate]");
    const scores = {};
    box.querySelectorAll("[data-dim]").forEach((sel) => { if (sel.value) scores[sel.dataset.dim] = Number(sel.value); });
    if (!Object.keys(scores).length) return toast("请至少选择一个维度的分数");
    try {
      await api.rate(box.dataset.rate, scores, box.querySelector("[data-notes]").value.trim());
      const slot = state.a?.id === box.dataset.session ? "a" : "b";
      await setSlot(slot, box.dataset.session);
      toast("评分已保存");
    } catch (err) {
      toast(err.message, true);
    }
  }
}

init();

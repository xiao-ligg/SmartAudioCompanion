// 开发者面板：本轮分析（声音证据、意图更正、不确定判断、防护、记忆、策略、配音脚本）、记忆、实例配置与服务状态
import { api } from "./api.js";
import { catalog } from "./catalog.js";
import {
  AGREEMENT_ZH, EMOTION_ZH, GUARD_ACTION_ZH, GUARD_LEVEL_ZH, LAYER_ZH, MEMORY_MODE_ZH, TRACE_REASON_ZH,
  DIRECTOR_ZH, ENGINE_STATUS_ZH, NONVERBAL_ZH, SPEECH_EMOTION_ZH, capsText, engineLabel,
  esc, fmtLatency, fmtTime, guardCat, llmText, modelRows, pct, selectedVariant, usesGemini,
} from "./common.js";

const $ = (s) => document.querySelector(s);

/** 开发者模式才加载的数据。 */
export const meta = { health: null, strategies: [], intents: {}, engines: [], engineStatus: "", scriptLoading: new Set(), ready: false };
let request = null;
let ctx = null;  // 聊天窗口提供：state、findTurn、regenerate、resynth、playTurn、memoryPanel

export function initDevPanel(c) {
  ctx = c;
  document.querySelectorAll("#dev-pane .tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $("#panel").addEventListener("change", (e) => {
    if (e.target.matches("[data-inline-tag]") && e.target.value) insertInlineTag(e.target);
  });
  $("#panel").addEventListener("input", (e) => {
    if (e.target.matches("input[type=range]")) e.target.nextElementSibling.textContent = e.target.value;
  });
  $("#panel").addEventListener("click", (e) => {
    const clear = e.target.closest("[data-clear-tags]");
    if (clear) {
      const row = clear.closest(".seg-row");
      const v = selectedVariant(ctx.findTurn(ctx.state.selectedTurnId));
      const field = row.querySelector('[data-f="inline_text"]');
      field.value = v.speech_script.segments[Number(row.dataset.seg)].text;
      field.focus();
      return;
    }
    const el = e.target.closest("[data-wrong]");
    if (el) markWrong(el.dataset.wrong);
  });
}

export async function loadMeta() {
  if (!request) {
    request = Promise.all([api.health(), api.strategies(), api.intents(), api.ttsEngines(true), catalog.loadBase()])
      .then(([health, strategies, intents, engines]) => {
        Object.assign(meta, { health, strategies, intents, engines, ready: true });
      }).catch((e) => { request = null; throw e; });
  }
  await request;
  const inst = ctx.state.instance;
  if (inst) meta.engineStatus = meta.engines.find((e) => e.id === inst.tts.engine)?.status || "unavailable";
}

/** 重新取服务状态（模型与规则改动之后）。 */
export function reloadMeta() {
  request = null;
  meta.ready = false;
}

let currentTab = "panel";
export function switchTab(tab, { visible = true } = {}) {
  currentTab = tab;
  document.querySelectorAll("#dev-pane .tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  for (const id of ["panel", "memory-panel", "config-panel"]) $(`#${id}`).classList.toggle("hidden", tab !== id);
  if (!ctx.memoryPanel) return;
  ctx.memoryPanel.visible = visible && tab === "memory-panel" && !!ctx.state.instance;
  if (ctx.memoryPanel.visible) ctx.memoryPanel.refresh();
  if (tab === "config-panel") renderConfig();
}

export function renderAll() {
  if (!meta.ready) return;
  renderPanel();
  renderConfig();
}

/** 回复上的策略标签。 */
export function strategyChip(v) {
  if (!v?.plan) return "";
  const s = meta.strategies.find((x) => x.id === v.plan.primary);
  return `<span class="chip ${v.plan.primary}">${esc(s ? s.name : v.plan.primary)}</span>`;
}

export function guardChip(v) {
  const g = v.guard;
  if (!g) return "";
  const parts = [];
  if (g.input.level !== "safe") parts.push(`<span class="chip guard" title="输入防护">防护：${esc(GUARD_LEVEL_ZH[g.input.level])}</span>`);
  if (g.action === "rewritten" || g.action === "fallback") {
    parts.push(`<span class="chip guard" title="输出检查">${esc(GUARD_ACTION_ZH[g.action])}</span>`);
  }
  return parts.join(" ");
}

// ------------------------------------------------------------ 服务状态与实例配置
export function statusBadges(engineId = null) {
  const h = meta.health || catalog.health;
  if (!h) return "";
  const badge = (ok, text) => `<span class="badge ${ok ? "ok" : "warn"}">${esc(text)}</span>`;
  const engines = meta.engines.length ? meta.engines : catalog.engines;
  const tts = engineId
    ? `<span class="badge ${meta.engineStatus === "running" ? "ok" : meta.engineStatus === "unavailable" ? "warn" : ""}">TTS：${esc(engineLabel(engines, engineId))}（${esc(ENGINE_STATUS_ZH[meta.engineStatus] || meta.engineStatus)}）</span>`
    : `<span class="badge">TTS 引擎：${engines.filter((e) => e.status === "running").length} 个运行中 / 共 ${engines.length} 个</span>`;
  const g = h.gemini;
  const u = g?.usage || { calls: 0 };
  return [
    badge(h.llm_configured, h.llm_configured ? `LLM：${h.models.llm}` : "未配置 DASHSCOPE_API_KEY"),
    badge(h.llm_configured, `ASR：${h.models.asr}`),
    tts,
    badge(h.input_rules || h.guard_provider !== "rules", "输入检查：" + ([h.input_rules && "规则", h.guard_provider !== "rules" && h.guard_provider].filter(Boolean).join(" + ") || "关闭")),
    `<span class="badge">声音线索：${h.ser_provider === "emotion2vec" ? "ASR + emotion2vec" : "ASR"}</span>`,
    `<span class="badge">记忆向量：${esc(h.embed_provider === "hash" ? "字符二元组（离线）" : h.models.embed)}</span>`,
    g?.configured ? `<span class="badge ${u.daily_limit && u.calls >= u.daily_limit ? "warn" : ""}">Gemini：${esc(g.model)} · 今日 ${u.calls} 次${u.daily_limit ? ` / 上限 ${u.daily_limit}` : ""}</span>` : "",
  ].join("");
}

function renderConfig() {
  const box = $("#config-panel");
  const i = ctx.state.instance;
  if (!i) {
    box.innerHTML = `<section><h4>服务状态</h4><div class="status">${statusBadges()}</div></section>`;
    return;
  }
  const c = i.card;
  const sc = catalog.scenario(i.scenario_id);
  const geminiWarn = usesGemini(i.llm) && !meta.health?.gemini?.configured
    ? `<div class="warn-box small">这个实例选了 Gemini，但未配置 GEMINI_API_KEY</div>` : "";
  box.innerHTML = `<section><h4>服务状态</h4><div class="status">${statusBadges(i.tts.engine)}</div>${geminiWarn}</section>
    <section><h4>角色实例 <span class="badge lock" title="音色与基础设定在创建时锁定">设定已锁定</span></h4>
      <div class="small"><b>${esc(i.label)}</b> · ${esc(c.name)} · ${esc(c.identity)}</div>
      <div class="small">记忆模式：${esc(MEMORY_MODE_ZH[i.memory_mode])}</div>
      <div class="small">模型：${esc(llmText(i.llm))}</div>
      <div class="small">TTS：${esc(engineLabel(meta.engines, i.tts.engine))}</div>
      <div class="small">音色：${esc(i.tts.voice_id)} · 配音导演：${esc(DIRECTOR_ZH[i.tts.director] || i.tts.director)}</div>
      <div class="small muted">基础风格：${esc(i.tts.base_style || "—")} · 语速 ${i.tts.base_speed} · 音量 ${i.tts.volume_db}dB</div>
      <div class="small muted">创建于 ${esc(fmtTime(i.created_at))} · id ${esc(i.id)}</div></section>
    <section><h4>角色卡快照</h4><div class="small">${esc(c.persona)}</div>
      ${c.supported_tasks?.length ? `<div class="small">可承接的任务：${esc(c.supported_tasks.join("、"))}</div>` : ""}
      <ul class="small">${[...c.speaking_style, ...c.boundaries].map((x) => `<li>${esc(x)}</li>`).join("")}</ul></section>
    ${sc ? `<section><h4>情境</h4><div class="small">${[`<b>${esc(sc.title)}</b>`, esc(sc.background),
      sc.goal && `对话目标：${esc(sc.goal)}`].filter(Boolean).join("<br>")}</div></section>` : ""}
    <section><a class="small" href="${esc(api.exportUrl(i.id))}" download="${esc(i.id)}.md">导出对话脚本（Markdown，带分析标注）</a></section>`;
}

// ------------------------------------------------------------ 本轮分析
function slider(id, label, min, max, val, step = 1, field = "") {
  return `<div class="slider-row"><span class="small">${label}</span>
    <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}" ${field ? `data-f="${field}"` : ""}><span class="small">${val}</span></div>`;
}

function topIntent(p) {
  return p && p.intents.length ? [...p.intents].sort((a, b) => b.confidence - a.confidence)[0] : null;
}

function guardSection(v) {
  const g = v.guard;
  if (!g) return "";
  const inp = g.input;
  const issues = g.output_issues || [];
  const h = [`<section><h4>防护 <span class="kv">${esc(GUARD_ACTION_ZH[g.action] || g.action)}${g.attempts > 1 ? ` · 已检查 ${g.attempts} 稿` : ""}</span></h4>`];
  if (inp.level === "safe" && !inp.categories.length) {
    h.push(`<div class="small muted">输入：正常${inp.sources.length ? `（${esc(inp.sources.join("、"))}）` : ""}</div>`);
  } else {
    h.push(`<div class="small">输入判定：<b>${esc(GUARD_LEVEL_ZH[inp.level])}</b> · ${esc(inp.categories.map(guardCat).join("、"))}
      ${inp.matches.length ? `<div class="muted">命中：${esc(inp.matches.join(" / "))}</div>` : ""}
      ${inp.blocked_by_provider ? `<div class="warn-box">百炼内容安全拦截了输入</div>` : ""}</div>
      <div class="caveat">这是对话语的自动判定，可能是玩笑或好奇，不代表对方心怀恶意；角色会在自己的身份和边界内回应。</div>`);
  }
  if (inp.stripped?.length) h.push(`<div class="small muted">已去掉伪造的角色标记：${esc(inp.stripped.join(" "))}</div>`);
  const scope = { respond: "正常接话", clarify: "问清需求", decline: "婉拒代办" }[g.task_scope];
  if (scope) h.push(`<div class="small">角色任务判断：${scope}</div>`);
  if (g.task_scope === "decline") h.push(`<div class="small muted">判断有误时，可在上方更正意图后重新回应。</div>`);
  if (issues.length) {
    const sevZh = { fixed: "已自动修正", notice: "表达提醒", rewrite: "需重写", fallback: "需兜底" };
    h.push(`<ul class="small">${issues.map((i) => `<li class="${i.severity === "fixed" || i.severity === "notice" ? "muted" : ""}">${esc(i.detail)}
      <span class="kv">${i.kind === "scope_unavailable" && i.severity === "notice" ? "未完成审核" : sevZh[i.severity] || esc(i.severity)}</span></li>`).join("")}</ul>`);
  } else {
    h.push(`<div class="small muted">输出：适合朗读，没有发现出戏或泄露。</div>`);
  }
  h.push(`</section>`);
  return h.join("");
}

function traceSection(v) {
  const tr = v.memory_trace;
  if (!tr) return "";
  if (tr.mode === "window") {
    return `<section><h4>本轮载入的记忆 <span class="kv">仅最近原文</span></h4>
      <div class="small muted">使用最近 ${tr.recent_turns} 轮对话原文，不载入长期记忆。</div></section>`;
  }
  const items = tr.items.map((i) => `<li><span class="kv">${esc(LAYER_ZH[i.layer])}·${esc(TRACE_REASON_ZH[i.reason] || i.reason)}${i.score != null ? ` ${i.score.toFixed(2)}` : ""}</span>
      ${esc(i.text)} ${i.layer !== "L3" ? `<button class="linkbtn" data-wrong="${esc(i.ref_id)}" title="删除这条记忆（可在记忆页恢复）">这条不对</button>` : ""}</li>`).join("");
  return `<section><h4>本轮载入的记忆 <span class="kv">最近原文 ${tr.recent_turns} 轮</span></h4>
    ${tr.gap_note ? `<div class="small">${esc(tr.gap_note)}</div>` : ""}
    ${items ? `<ul class="small">${items}</ul>` : `<div class="small muted">没有载入长期记忆。</div>`}
    <div class="kv">${Object.entries(tr.chars || {}).map(([k, n]) => `${k} ${n} 字`).join(" · ")}</div></section>`;
}

export function renderPanel() {
  if (!meta.ready) return;
  const panel = $("#panel");
  const t = ctx.findTurn(ctx.state.selectedTurnId);
  if (!t) {
    panel.innerHTML = `<p class="muted small">${ctx.state.instance ? "发一条消息，或点回复下方的“分析”，查看声音证据、意图、不确定判断、回应策略、防护和本轮载入的记忆。" : "打开一个对话后，在这里查看每轮的分析。"}</p>`;
    return;
  }
  const v = selectedVariant(t);
  const p = t.perception;
  const ev = t.voice_evidence;
  const plan = v.plan;
  const h = [];

  // 0. 本轮原文（回复在聊天里只显示语音，这里给出文字）
  h.push(`<section><h4>本轮原文</h4><div class="small"><b>对方：</b>${esc(t.user_text)}</div>
    ${ctx.bubblesOf(v).map((b, i, all) => `<div class="small"><b>回复${all.length > 1 ? ` ${i + 1}` : ""}：</b>${esc(b.say)}</div>`).join("")}
    ${v.note ? `<div class="small muted">屏幕卡片：${esc(v.note)}</div>` : ""}</section>`);

  // 1. 声音证据
  h.push(`<section><h4>声音证据 <span class="kv">${ev && ev.available ? esc(AGREEMENT_ZH[ev.agreement]) : ""}</span></h4>`);
  if (ev && ev.available) {
    h.push(`<div class="caveat">仅为声学线索${ev.simulated ? "（情境脚本模拟）" : ""}，可能有误，不代表对方真实的内心感受。</div>`);
    for (const s of ev.ser_scores) {
      h.push(`<div class="bar-row"><span>${esc(EMOTION_ZH[s.label] || s.label)}</span>
        <div class="bar"><span style="width:${pct(s.prob)}"></span></div><span>${pct(s.prob)}</span></div>`);
    }
    h.push(`<ul class="small">${ev.observations.map((o) => `<li>${esc(o)}</li>`).join("")}</ul>`);
  } else {
    h.push(`<div class="muted small">文字输入，没有声音证据。</div>`);
  }
  h.push(`</section>`);

  // 2-4. 文本线索、意图、不确定判断
  if (p) {
    h.push(`<section><h4>文本线索</h4><ul class="small">${p.text_cues.map((x) => `<li>${esc(x)}</li>`).join("") || "<li>无</li>"}</ul>
      <div class="small">情绪推测：${esc(p.affect_hypothesis || "—")}
      <span class="muted">（置信度 ${pct(p.affect_confidence)}，是推测不是事实）</span></div></section>`);
    const top = topIntent(p);
    h.push(`<section><h4>用户意图 ${p.corrected_by_user ? '<span class="kv">已由用户更正</span>' : ""}</h4>`);
    for (const it of p.intents) {
      h.push(`<label class="intent-row"><input type="radio" name="p-intent" value="${esc(it.label)}" ${top && it.label === top.label ? "checked" : ""}>
        <span>${esc(meta.intents[it.label] || it.label)}</span><span class="small">${pct(it.confidence)}</span>
        ${it.evidence?.length ? `<span class="ev">${esc(it.evidence.join("；"))}</span>` : ""}</label>`);
    }
    h.push(`<label class="small">更正为其他意图：<select id="p-intent-other"><option value="">（不更正）</option>
      ${Object.entries(meta.intents).map(([k, n]) => `<option value="${esc(k)}">${esc(n)}</option>`).join("")}</select></label></section>`);
    const risks = p.risk_flags.filter((f) => !f.startsWith("manipulation:"));
    h.push(`<section><h4>不确定判断</h4><ul class="small">${p.uncertainties.map((u) => `<li>${esc(u)}</li>`).join("") || "<li>无</li>"}</ul>
      ${risks.length ? `<div class="warn-box small">风险信号：${esc(risks.join("；"))}</div>` : ""}</section>`);
  }

  // 5. 防护、记忆
  h.push(guardSection(v));
  h.push(traceSection(v));

  // 6. 回应策略
  h.push(`<section><h4>回应策略</h4>`);
  const rows = modelRows(ctx.state.instance.llm, v.models);
  if (rows.length && usesGemini(ctx.state.instance.llm)) {
    h.push(`<div class="small muted">本轮模型：${rows.map((r) => `${esc(r.stage)} ${esc(r.model)}`).join(" · ")}</div>`);
    for (const r of rows.filter((x) => x.fellBack)) {
      h.push(`<div class="warn-box small">本轮 Gemini 不可用，${esc(r.stage)}改用了千问。</div>`);
    }
  }
  if (plan) {
    h.push(`<label>策略 <select id="p-strategy">${meta.strategies.map((s) =>
      `<option value="${s.id}" ${s.id === plan.primary ? "selected" : ""}>${esc(s.name)}（${s.id}）</option>`).join("")}</select></label>
      <div class="small">${esc(plan.rationale)}</div>
      ${plan.rule_notes.length ? `<div class="rule-notes">规则层：${esc(plan.rule_notes.join("；"))}</div>` : ""}
      <label class="small">要点（每行一条）<textarea id="p-keypoints">${esc(plan.key_points.join("\n"))}</textarea></label>
      <label class="small">避免（每行一条）<textarea id="p-avoid">${esc(plan.avoid.join("\n"))}</textarea></label>
      <label class="small">追问的问题<input id="p-question" value="${esc(plan.question_to_ask || "")}"></label>`);
  } else {
    h.push(`<div class="muted small">这条回复没有记录策略。</div>`);
  }
  h.push(`<label class="small">额外要求<input id="p-extra" placeholder="例如：更简短一点 / 多一点幽默"></label>
    <div class="btn-row"><button class="btn primary" id="btn-regen">重新回应</button></div></section>`);

  // 7. 配音脚本（配音导演的结果，可以逐段调整后重新合成；引擎和音色由实例锁定）
  h.push(scriptSection(v));

  panel.innerHTML = h.join("");
  $("#btn-regen").addEventListener("click", () => regenerate(t, v));
  $("#btn-resynth")?.addEventListener("click", () => { if (v.speech_script) ctx.resynth(t, v, collectScript(v)); });
  $("#btn-play")?.addEventListener("click", () => ctx.playTurn(t.id));
}

function collectOverrides(t, v) {
  const o = {};
  const p = t.perception;
  const other = $("#p-intent-other")?.value;
  const radio = document.querySelector("input[name=p-intent]:checked")?.value;
  const top = topIntent(p);
  if (other) o.intent = other;
  else if (radio && top && radio !== top.label) o.intent = radio;

  const plan = v.plan;
  if (plan) {
    const st = $("#p-strategy").value;
    if (st !== plan.primary) o.strategy = st;
    const lines = (sel) => $(sel).value.split("\n").map((s) => s.trim()).filter(Boolean);
    const patch = {};
    const kp = lines("#p-keypoints");
    const av = lines("#p-avoid");
    const q = $("#p-question").value.trim();
    if (JSON.stringify(kp) !== JSON.stringify(plan.key_points)) patch.key_points = kp;
    if (JSON.stringify(av) !== JSON.stringify(plan.avoid)) patch.avoid = av;
    if (q !== (plan.question_to_ask || "")) patch.question_to_ask = q;
    if (Object.keys(patch).length) o.plan_patch = patch;
  }
  const extra = $("#p-extra").value.trim();
  if (extra) o.extra_instruction = extra;
  return o;
}

async function regenerate(t, v) {
  const overrides = collectOverrides(t, v);
  const btn = $("#btn-regen");
  btn.disabled = true;
  btn.textContent = "生成中……";
  const ok = await ctx.regenerate(t, overrides);
  if (!ok) renderPanel();
}

function inlineEditor(g, cue, caps) {
  const choices = (tags) => Object.entries(tags)
    .map(([tag, name]) => `<option value="${esc(tag)}">${esc(name)}</option>`).join("");
  const text = g.inline_text ?? cue?.tagged_text ?? g.text;
  return `<label class="small">句中读法
      <textarea rows="3" data-f="inline_text" spellcheck="false">${esc(text)}</textarea></label>
    <div class="seg-grid">
      <select aria-label="插入情绪" data-inline-tag><option value="">插入情绪</option>${choices(caps.inline_controls)}</select>
      <select aria-label="插入非语言声音" data-inline-tag><option value="">插入声音</option>${choices(caps.inline_sounds)}</select>
      <button type="button" class="btn ghost" data-clear-tags>清除标签</button>
    </div>`;
}

function insertInlineTag(select) {
  const field = select.closest(".seg-row").querySelector('[data-f="inline_text"]');
  const pos = field.selectionStart;
  field.setRangeText(`[${select.value}]`, pos, pos, "end");
  select.value = "";
  field.focus();
}

export function renderInfoHtml(v) {
  const renders = (v.audio_parts || []).map((a) => a?.render).filter(Boolean);
  if (!renders.length && v.render) renders.push(v.render);
  return renders.map((r, i) => `<div class="kv">${renders.length > 1 ? `第 ${i + 1} 条` : "已合成"}：${r.duration_s}s · 推理 ${r.infer_ms}ms · RTF ${r.rtf}
      ${r.segments?.length ? ` · ${r.segments.length} 次合成` : ""}
      ${r.notes?.length ? `<br>${esc(r.notes.join("；"))}` : ""}
      ${r.dropped?.length ? `<br>该引擎不支持（已忽略）：${esc(r.dropped.join("、"))}` : ""}</div>`).join("")
    + `<div class="kv">${esc(fmtLatency(v.latency_ms))}</div>`;
}

/** 合成完一条后只更新合成信息，不重绘面板（避免冲掉正在编辑的内容）。 */
export function refreshRenderInfo(v) {
  const t = ctx.findTurn(ctx.state.selectedTurnId);
  if (!t || selectedVariant(t)?.id !== v.id) return;
  const box = $("#render-info");
  if (box) box.innerHTML = renderInfoHtml(v);
  else renderPanel();
}

function scriptSection(v) {
  const inst = ctx.state.instance;
  const head = `<h4>配音脚本 <span class="kv">${esc(engineLabel(meta.engines, inst.tts.engine))} · ${esc(inst.tts.voice_id)}（已锁定）</span></h4>`;
  const sc = v.speech_script;
  if (!sc) {
    if (!meta.scriptLoading.has(v.id)) loadScript(v);
    return `<section>${head}<div class="muted small">配音导演正在生成脚本……</div></section>`;
  }
  const emoOpts = (cur) => Object.entries(SPEECH_EMOTION_ZH).map(([k, n]) => `<option value="${k}" ${k === cur ? "selected" : ""}>${n}</option>`).join("");
  const nvOpts = (cur) => `<option value="">无</option>` + Object.entries(NONVERBAL_ZH)
    .map(([k, n]) => `<option value="${k}" ${k === cur ? "selected" : ""}>${n}</option>`).join("");
  const caps = meta.engines.find((e) => e.id === inst.tts.engine)?.caps;
  const inline = Boolean(caps?.inline_controls);
  const multi = ctx.bubblesOf(v).length > 1;
  const rows = sc.segments.map((g, i) => `<div class="seg-row" data-seg="${i}">
      <div class="seg-text">${multi ? `<span class="chip">第 ${(g.part || 0) + 1} 条</span> ` : ""}${i + 1}. ${esc(g.text)}</div>
      <label class="small">风格<input data-f="style" maxlength="24" value="${esc(g.style)}"></label>
      <div class="seg-grid">
        <label class="small">情绪<select data-f="emotion">${emoOpts(g.emotion)}</select></label>
        ${inline ? "" : `<label class="small">非语言<select data-f="nonverbal">${nvOpts(g.nonverbal)}</select></label>`}
        <label class="small">停顿 ms<input data-f="pause_after_ms" type="number" min="0" max="1000" step="50" value="${g.pause_after_ms}"></label>
      </div>
      ${slider(`s-int-${i}`, "强度", 0, 0.6, g.emotion_intensity, 0.05, "emotion_intensity")}
      ${slider(`s-spd-${i}`, "语速", 0.85, 1.15, g.speed, 0.01, "speed")}
      ${inline ? inlineEditor(g, sc.cues?.items?.[i], caps) :
        `<label class="small">强调词（逗号分隔，最多 2 个）<input data-f="emphasis" value="${esc((g.emphasis || []).join("，"))}"></label>`}
    </div>`).join("");
  const cues = sc.cues ? `<details><summary class="small muted">配音输入转换（${esc(sc.cues.profile)}）</summary><ul class="small">
      ${sc.cues.items.map((c, i) => `<li>${i + 1}. ${esc(c.tagged_text || c.instruction || (c.emo_weights ? Object.entries(c.emo_weights).filter(([, x]) => x > 0).map(([k, x]) => `${k} ${x}`).join("，") : "（用确定性映射）"))}
        ${c.instruction && c.tagged_text ? `<br><span class="muted">${esc(c.instruction)}</span>` : ""}</li>`).join("")}
      ${sc.cues.notes.map((n) => `<li class="muted">${esc(n)}</li>`).join("")}</ul></details>` : "";
  const hasAudio = (v.audio_urls || []).some(Boolean) || v.audio_url;
  return `<section>${head}
    <div class="small muted">导演：${esc(DIRECTOR_ZH[sc.director] || sc.director)} · 引擎能力：${esc(capsText(caps))}</div>
    ${sc.notes?.length ? `<details><summary class="small muted">校验记录 ${sc.notes.length}</summary><ul class="small">${sc.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></details>` : ""}
    ${cues}
    ${inline ? '<div class="small muted">把光标放在转折或发声处，再选标签。保留原台词，每条消息最多插入一个声音。</div>' : ""}
    ${rows}
    <div class="btn-row"><button class="btn" id="btn-resynth">按脚本重新合成</button>
      ${hasAudio ? `<button class="btn ghost" id="btn-play">播放当前</button>` : ""}</div>
    <div id="render-info">${renderInfoHtml(v)}</div></section>`;
}

async function loadScript(v) {
  meta.scriptLoading.add(v.id);
  try {
    v.speech_script = await api.script(v.id);
    const t = ctx.findTurn(ctx.state.selectedTurnId);
    if (t && selectedVariant(t)?.id === v.id) renderPanel();
  } catch (e) {
    ctx.toast(`配音脚本生成失败：${e.message}`, true);
  } finally {
    meta.scriptLoading.delete(v.id);
  }
}

function collectScript(v) {
  const sc = JSON.parse(JSON.stringify(v.speech_script));
  document.querySelectorAll("#panel .seg-row").forEach((row) => {
    const g = sc.segments[Number(row.dataset.seg)];
    row.querySelectorAll("[data-f]").forEach((el) => {
      const f = el.dataset.f;
      if (f === "emphasis") g.emphasis = el.value.split(/[,，、\s]+/).map((x) => x.trim()).filter(Boolean).slice(0, 2);
      else if (f === "nonverbal") g.nonverbal = el.value || null;
      else if (["emotion_intensity", "speed", "pause_after_ms"].includes(f)) g[f] = Number(el.value);
      else g[f] = el.value;
    });
  });
  return sc;
}

async function markWrong(memoryId) {
  if (!confirm("删除这条记忆？之后的回复不会再用到它（可以在“记忆”页恢复）。")) return;
  try {
    await api.deleteMemory(memoryId);
    ctx.toast("已删除，可以在“记忆”页恢复");
    ctx.memoryPanel.refresh();
  } catch (e) {
    ctx.toast(e.message, true);
  }
}

// 对话页（一个角色实例 = 一条对话）：连续语音交互 + 可更正的意图/策略面板 + 防护与记忆展示 + 声音表达调整
import { api } from "./api.js";
import {
  AGREEMENT_ZH, EMOTION_ZH, GUARD_ACTION_ZH, GUARD_LEVEL_ZH, LAYER_ZH, MEMORY_MODE_ZH, MODE_ZH, TRACE_REASON_ZH,
  DIRECTOR_ZH, ENGINE_STATUS_ZH, NONVERBAL_ZH, SPEECH_EMOTION_ZH, capsText, engineLabel,
  esc, fmtGap, fmtLatency, fmtTime, guardCat, overridesText, pct, selectedVariant, strategyChip, toast,
} from "./common.js";
import { MemoryPanel } from "./memory.js";
import { VoiceInput } from "./recorder.js";

const $ = (s) => document.querySelector(s);
const state = {
  health: null, scenarios: [], strategies: [], intents: {}, engines: [], engineStatus: "", scriptLoading: new Set(),
  instance: null, selectedTurnId: null, busy: false, pending: null, tab: "panel",
};
const player = new Audio();
let stopPlayback = null;
let voice = null;
let memoryPanel = null;

// ------------------------------------------------------------ 初始化
async function init() {
  const id = new URLSearchParams(location.search).get("instance");
  if (!id) {
    location.replace("index.html");
    return;
  }
  try {
    const [health, scenarios, strategies, intents, engines, inst] = await Promise.all([
      api.health(), api.scenarios(), api.strategies(), api.intents(), api.ttsEngines(true), api.getInstance(id),
    ]);
    Object.assign(state, { health, scenarios, strategies, intents, engines, instance: inst });
    state.engineStatus = engines.find((e) => e.id === inst.tts.engine)?.status || "unavailable";
  } catch (e) {
    toast(`加载失败：${e.message}`, true);
    $("#messages").innerHTML = `<div class="empty">无法加载这个角色实例（${esc(e.message)}）。<br><a href="index.html">返回实例列表</a></div>`;
    return;
  }
  state.selectedTurnId = state.instance.turns.at(-1)?.id || null;
  memoryPanel = new MemoryPanel($("#memory-panel"), state.instance);
  voice = new VoiceInput({ onUtterance: (wav) => sendTurn({ audio: wav }), onState: setMicState });
  renderStatus();
  renderInstanceInfo();
  bindEvents();
  renderAll();
  warmupEngine();
  if (!window.isSecureContext) {
    toast("当前页面不是安全上下文，浏览器会禁用麦克风。请通过 localhost（SSH 端口转发）或 HTTPS 访问。", true);
  }
}

function renderStatus() {
  const h = state.health;
  const badge = (ok, okText, badText) => `<span class="badge ${ok ? "ok" : "warn"}">${esc(ok ? okText : badText)}</span>`;
  const eng = state.instance.tts.engine;
  const st = state.engineStatus;
  $("#status").innerHTML = [
    badge(h.llm_configured, `LLM：${h.models.llm}`, "未配置 DASHSCOPE_API_KEY"),
    badge(h.llm_configured, `ASR：${h.models.asr}`, "ASR 不可用"),
    `<span class="badge ${st === "running" ? "ok" : st === "unavailable" ? "warn" : ""}">TTS：${esc(engineLabel(state.engines, eng))}（${esc(ENGINE_STATUS_ZH[st] || st)}）</span>`,
    `<span class="badge">${h.ser_provider === "none" ? "情绪识别：仅 ASR 标签" : "情绪识别：" + esc(h.models.ser)}</span>`,
  ].join("");
}

/** 进入对话页时预热实例绑定的 TTS 引擎（本地引擎首次加载模型可能要几十秒）。 */
async function warmupEngine() {
  if (state.engineStatus === "running") return;
  state.engineStatus = "starting";
  renderStatus();
  try {
    const res = await api.ttsStart(state.instance.tts.engine);
    state.engineStatus = res.status;
  } catch (e) {
    state.engineStatus = "unavailable";
    toast(`TTS 引擎启动失败：${e.message}`, true);
  }
  renderStatus();
}

function renderInstanceInfo() {
  const i = state.instance;
  const c = i.card;
  document.title = `${i.label} · 高情商角色扮演助手`;
  $("#inst-info").innerHTML = `<div><b>${esc(i.label)}</b></div>
    <div class="identity">${esc(c.name)} · ${esc(c.identity)}</div>
    <div class="ic-tags"><span class="chip ${i.mode === "strategy" ? "advise" : ""}">${esc(MODE_ZH[i.mode])}</span>
      <span class="chip ${i.memory_mode === "layered" ? "comfort" : ""}">${esc(MEMORY_MODE_ZH[i.memory_mode])}</span></div>
    <div class="small">TTS：${esc(engineLabel(state.engines, i.tts.engine))}</div>
    <div class="small">音色：${esc(i.tts.voice_id)} · 配音导演：${esc(DIRECTOR_ZH[i.tts.director] || i.tts.director)}</div>
    <div class="small muted">基础风格：${esc(i.tts.base_style || "—")} · 语速 ${i.tts.base_speed} · 音量 ${i.tts.volume_db}dB</div>
    <details><summary class="small muted">角色卡快照（创建时冻结）</summary><div class="small">${esc(c.persona)}</div>
      <ul class="small">${[...c.speaking_style, ...c.boundaries].map((x) => `<li>${esc(x)}</li>`).join("")}</ul></details>
    <div class="small muted">创建于 ${esc(fmtTime(i.created_at))}</div>`;
  $("#link-replay").href = `replay.html?a=${encodeURIComponent(i.id)}`;
  $("#nav-replay").href = `replay.html?a=${encodeURIComponent(i.id)}`;
  $("#link-export").href = api.exportUrl(i.id);
  $("#link-export").setAttribute("download", `${i.id}.md`);
}

function currentScenario() {
  return state.scenarios.find((s) => s.id === state.instance?.scenario_id);
}

function renderScenarioInfo() {
  const sc = currentScenario();
  const btn = $("#script-next");
  $("#scenario-card").classList.toggle("hidden", !sc);
  if (!sc) return;
  $("#scenario-info").innerHTML = `<b>${esc(sc.title)}</b><br>${esc(sc.background)}<br>目标：${esc(sc.goal)}`;
  const next = state.instance.turns.length;
  const script = sc.script;
  if (next < script.length) {
    const line = script[next];
    btn.classList.remove("hidden");
    btn.textContent = `发送脚本第 ${next + 1}/${script.length} 句${line.gap_hours ? `（剧本里是 ${line.gap_hours} 小时后）` : ""}`;
    btn.title = line.turn.user;
    btn.dataset.idx = String(next);
  } else {
    btn.classList.add("hidden");
  }
}

async function refreshInstance() {
  state.instance = await api.getInstance(state.instance.id);
  memoryPanel.instance = state.instance;
  renderAll();
}

function renderAll() {
  renderMessages();
  renderPanel();
  renderScenarioInfo();
}

function findTurn(id) {
  return state.instance?.turns.find((t) => t.id === id);
}

// ------------------------------------------------------------ 消息流
function guardChip(v) {
  const g = v.guard;
  if (!g) return "";
  const parts = [];
  if (g.input.level !== "safe") parts.push(`<span class="chip guard" title="输入防护">防护：${esc(GUARD_LEVEL_ZH[g.input.level])}</span>`);
  if (g.action === "rewritten" || g.action === "fallback") {
    parts.push(`<span class="chip guard" title="输出检查">${esc(GUARD_ACTION_ZH[g.action])}</span>`);
  }
  return parts.join(" ");
}

function renderMessages() {
  const box = $("#messages");
  const inst = state.instance;
  if (!inst) return;
  const parts = [];
  if (!inst.turns.length && !state.pending) {
    parts.push(`<div class="empty">这是和${esc(inst.card.name)}的对话。点击“开始连续语音对话”直接说话，或在下方打字。
      ${inst.scenario_id ? "<br>这个实例绑定了情境，也可以用左侧“发送脚本下一句”。" : ""}</div>`);
  }
  let prev = null;
  for (const t of inst.turns) {
    if (prev && t.episode !== prev.episode) {
      parts.push(`<div class="divider">${esc(fmtGap(prev.created_at, t.created_at))} · 第 ${t.episode + 1} 次聊天 · ${esc(fmtTime(t.created_at))}</div>`);
    }
    prev = t;
    const v = selectedVariant(t);
    const idx = t.variants.findIndex((x) => x.id === v.id);
    const ev = t.voice_evidence;
    const src = t.user_audio_url
      ? `语音 · <button class="linkbtn" data-play-url="${esc(t.user_audio_url)}">原声</button>`
      : (ev && ev.simulated ? "文字 · 模拟声音证据" : "文字");
    parts.push(`<div class="msg user"><div class="bubble">${esc(t.user_text)}</div><div class="meta">${src}</div></div>`);
    const versions = t.variants.length > 1
      ? `<span><button class="linkbtn" data-ver="${t.id}" data-delta="-1" ${idx === 0 ? "disabled" : ""}>◀</button>
         版本 ${idx + 1}/${t.variants.length}
         <button class="linkbtn" data-ver="${t.id}" data-delta="1" ${idx === t.variants.length - 1 ? "disabled" : ""}>▶</button></span>`
      : "";
    const corrected = v.overrides ? `<span title="用户更正">已更正：${esc(overridesText(v.overrides, state.intents))}</span>` : "";
    const note = v.note ? `<div class="note-card"><div class="small muted">屏幕卡片（不朗读）</div>${esc(v.note)}</div>` : "";
    parts.push(`<div class="msg bot ${t.id === state.selectedTurnId ? "selected" : ""}">
      <div class="bubble" data-select="${t.id}" title="点击查看分析">${esc(v.reply_text)}</div>${note}
      <div class="meta">${strategyChip(v, state.strategies)} ${guardChip(v)}
        <button class="linkbtn" data-play="${t.id}">${v.audio_url ? "播放" : "合成语音"}</button>
        ${versions} ${corrected}</div></div>`);
  }
  if (state.pending) {
    parts.push(`<div class="msg user"><div class="bubble">${esc(state.pending)}</div></div>`);
    parts.push(`<div class="msg bot thinking"><div class="bubble">思考中……</div></div>`);
  }
  box.innerHTML = parts.join("");
  box.scrollTop = box.scrollHeight;
}

async function switchVersion(turnId, delta) {
  const t = findTurn(turnId);
  const idx = t.variants.findIndex((v) => v.id === t.selected_variant_id);
  const nv = t.variants[idx + delta];
  if (!nv) return;
  try {
    await api.selectVariant(turnId, nv.id);
    t.selected_variant_id = nv.id;
    state.selectedTurnId = turnId;
    renderAll();
  } catch (e) {
    toast(e.message, true);
  }
}

// ------------------------------------------------------------ 发送与播放
// state.busy 只覆盖“请求进行中”；播放不算 busy，新的操作会直接打断正在播放的语音。
async function beginRequest(label) {
  if (state.busy) {
    toast("上一个请求还在处理，请稍候");
    return false;
  }
  state.busy = true;
  if (stopPlayback) stopPlayback();
  if (voice.continuous) await voice.pause(label);
  else setMicState("processing", label);
  return true;
}

/** 请求结束后：需要的话合成并播放（播放结束会恢复监听），否则直接恢复监听。 */
async function endRequest(turnIdToSpeak) {
  state.busy = false;
  if (turnIdToSpeak && $("#autoplay").checked) await speak(turnIdToSpeak);
  else await afterInteraction();
}

async function sendTurn({ text, audio, scenarioTurn }) {
  if (!(await beginRequest("处理中……"))) return;
  state.pending = text || "（语音识别中……）";
  renderMessages();
  let turnId = null;
  try {
    const turn = await api.postTurn(state.instance.id, { text, audio, scenarioTurn });
    state.instance.turns.push(turn);
    state.selectedTurnId = turn.id;
    turnId = turn.id;
    state.pending = null;
    renderAll();
    memoryPanel.refreshSoon();
  } catch (e) {
    state.pending = null;
    renderMessages();
    toast(e.message, true);
  }
  await endRequest(turnId);
}

async function afterInteraction() {
  if (voice.continuous) await voice.resume();
  else setMicState("idle", "麦克风未开启");
}

/** 为某轮当前选中的版本合成（如需要）并播放。script 是用户在“配音脚本”里调整过的脚本。 */
async function speak(turnId, { script = null } = {}) {
  const t = findTurn(turnId);
  if (!t) return;
  const v = selectedVariant(t);
  let url = v.audio_url;
  if (!url || script) {
    if (stopPlayback) stopPlayback();
    const label = state.engineStatus === "running" ? "合成语音中……" : "启动 TTS 引擎并合成中……";
    if (voice.continuous) await voice.pause(label);
    else setMicState("processing", label);
    try {
      const res = await api.speech(v.id, script);
      Object.assign(v, res.variant);
      url = res.audio_url;
      state.engineStatus = "running";
      renderStatus();
      renderMessages();
      if (state.selectedTurnId === t.id) renderPanel();
    } catch (e) {
      toast(`语音合成失败：${e.message}`, true);
      if (!state.busy) await afterInteraction();
      return;
    }
  }
  await playUrl(url);
}

async function playUrl(url) {
  if (stopPlayback) stopPlayback();
  if (voice.continuous) await voice.pause("角色说话中……");
  setMicState("playing", "播放中……");
  player.src = url;
  await new Promise((resolve) => {
    stopPlayback = () => { player.pause(); resolve(); };
    player.onended = resolve;
    player.onerror = resolve;
    player.play().catch(() => {
      toast("浏览器阻止了自动播放，请点击“播放”", true);
      resolve();
    });
  });
  stopPlayback = null;
  if (!state.busy) await afterInteraction();
}

// ------------------------------------------------------------ 分析面板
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
  const h = [`<section><h4>防护 <span class="kv">${esc(GUARD_ACTION_ZH[g.action] || g.action)}${g.attempts > 1 ? ` · 生成 ${g.attempts} 次` : ""}</span></h4>`];
  if (inp.level === "safe" && !inp.categories.length) {
    h.push(`<div class="small muted">输入：正常${inp.sources.length ? `（${esc(inp.sources.join("、"))}）` : ""}</div>`);
  } else {
    h.push(`<div class="small">输入判定：<b>${esc(GUARD_LEVEL_ZH[inp.level])}</b> · ${esc(inp.categories.map(guardCat).join("、"))}
      ${inp.matches.length ? `<div class="muted">命中：${esc(inp.matches.join(" / "))}</div>` : ""}
      ${inp.blocked_by_provider ? `<div class="warn-box">百炼内容安全拦截了输入</div>` : ""}</div>
      <div class="caveat">这是对话语的自动判定，可能是玩笑或好奇，不代表对方心怀恶意；角色会在自己的身份和边界内回应。</div>`);
  }
  if (inp.stripped?.length) h.push(`<div class="small muted">已去掉伪造的角色标记：${esc(inp.stripped.join(" "))}</div>`);
  if (issues.length) {
    h.push(`<ul class="small">${issues.map((i) => `<li class="${i.severity === "fixed" ? "muted" : ""}">${esc(i.detail)}
      <span class="kv">${i.severity === "fixed" ? "已自动修正" : i.severity === "rewrite" ? "需重写" : "需兜底"}</span></li>`).join("")}</ul>`);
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
      <div class="small muted">对照组：只给最近 ${tr.recent_turns} 轮对话原文，不载入长期记忆。</div></section>`;
  }
  const items = tr.items.map((i) => `<li><span class="kv">${esc(LAYER_ZH[i.layer])}·${esc(TRACE_REASON_ZH[i.reason] || i.reason)}${i.score != null ? ` ${i.score.toFixed(2)}` : ""}</span>
      ${esc(i.text)} ${i.layer !== "L3" ? `<button class="linkbtn" data-wrong="${esc(i.ref_id)}" title="删除这条记忆（可在记忆页恢复）">这条不对</button>` : ""}</li>`).join("");
  return `<section><h4>本轮载入的记忆 <span class="kv">最近原文 ${tr.recent_turns} 轮</span></h4>
    ${tr.gap_note ? `<div class="small">${esc(tr.gap_note)}</div>` : ""}
    ${items ? `<ul class="small">${items}</ul>` : `<div class="small muted">没有载入长期记忆。</div>`}
    <div class="kv">${Object.entries(tr.chars || {}).map(([k, n]) => `${k} ${n} 字`).join(" · ")}</div></section>`;
}

function renderPanel() {
  const panel = $("#panel");
  const t = findTurn(state.selectedTurnId);
  if (!t) {
    panel.innerHTML = `<p class="muted">点击一条角色回复，查看声音证据、意图、不确定判断、回应策略、防护和本轮载入的记忆。</p>`;
    return;
  }
  const v = selectedVariant(t);
  const p = t.perception;
  const ev = t.voice_evidence;
  const plan = v.plan;
  const h = [];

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
        <span>${esc(state.intents[it.label] || it.label)}</span><span class="small">${pct(it.confidence)}</span>
        ${it.evidence?.length ? `<span class="ev">${esc(it.evidence.join("；"))}</span>` : ""}</label>`);
    }
    h.push(`<label class="small">更正为其他意图：<select id="p-intent-other"><option value="">（不更正）</option>
      ${Object.entries(state.intents).map(([k, n]) => `<option value="${esc(k)}">${esc(n)}</option>`).join("")}</select></label></section>`);
    const risks = p.risk_flags.filter((f) => !f.startsWith("manipulation:"));
    h.push(`<section><h4>不确定判断</h4><ul class="small">${p.uncertainties.map((u) => `<li>${esc(u)}</li>`).join("") || "<li>无</li>"}</ul>
      ${risks.length ? `<div class="warn-box small">风险信号：${esc(risks.join("；"))}</div>` : ""}</section>`);
  }

  // 5. 防护、记忆
  h.push(guardSection(v));
  h.push(traceSection(v));

  // 6. 回应策略
  h.push(`<section><h4>回应策略 <span class="kv">${v.mode === "direct" ? "直接角色提示" : "策略规划"}</span></h4>`);
  if (plan) {
    h.push(`<label>策略 <select id="p-strategy">${state.strategies.map((s) =>
      `<option value="${s.id}" ${s.id === plan.primary ? "selected" : ""}>${esc(s.name)}（${s.id}）</option>`).join("")}</select></label>
      <div class="small">${esc(plan.rationale)}</div>
      ${plan.rule_notes.length ? `<div class="rule-notes">规则层：${esc(plan.rule_notes.join("；"))}</div>` : ""}
      <label class="small">要点（每行一条）<textarea id="p-keypoints">${esc(plan.key_points.join("\n"))}</textarea></label>
      <label class="small">避免（每行一条）<textarea id="p-avoid">${esc(plan.avoid.join("\n"))}</textarea></label>
      <label class="small">追问的问题<input id="p-question" value="${esc(plan.question_to_ask || "")}"></label>`);
  } else {
    h.push(`<div class="muted small">直接模式只用角色卡提示生成回复，没有显式策略。可以把下面的模式切换成“策略规划”再重新回应，对比两种做法。</div>`);
  }
  h.push(`<label class="small">额外要求<input id="p-extra" placeholder="例如：更简短一点 / 多一点幽默"></label>
    <label class="small">本次回应模式 <select id="p-mode">
      <option value="strategy" ${v.mode === "strategy" ? "selected" : ""}>策略规划</option>
      <option value="direct" ${v.mode === "direct" ? "selected" : ""}>直接角色提示</option></select></label>
    <div class="btn-row"><button class="btn primary" id="btn-regen">重新回应</button></div></section>`);

  // 7. 配音脚本（配音导演的结果，可以逐段调整后重新合成；引擎和音色由实例锁定）
  h.push(scriptSection(v));

  panel.innerHTML = h.join("");
  panel.querySelectorAll("input[type=range]").forEach((el) => {
    el.addEventListener("input", () => { el.nextElementSibling.textContent = el.value; });
  });
  $("#btn-regen").addEventListener("click", () => regenerate(t, v));
  $("#btn-resynth")?.addEventListener("click", () => resynth(t, v));
  $("#btn-play")?.addEventListener("click", () => speak(t.id));
}

function collectOverrides(t, v) {
  const o = {};
  const p = t.perception;
  const other = $("#p-intent-other")?.value;
  const radio = document.querySelector("input[name=p-intent]:checked")?.value;
  const top = topIntent(p);
  if (other) o.intent = other;
  else if (radio && top && radio !== top.label) o.intent = radio;

  const mode = $("#p-mode").value;
  if (mode !== v.mode) o.mode = mode;

  const plan = v.plan;
  if (plan && mode === "strategy") {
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
  if (!(await beginRequest("重新回应中……"))) return;
  const btn = $("#btn-regen");
  btn.disabled = true;
  btn.textContent = "生成中……";
  let ok = false;
  try {
    await api.regenerate(t.id, overrides);
    await refreshInstance();
    state.selectedTurnId = t.id;
    renderAll();
    ok = true;
  } catch (e) {
    toast(`重新回应失败：${e.message}`, true);
    renderPanel();
  }
  await endRequest(ok ? t.id : null);
}

function scriptSection(v) {
  const inst = state.instance;
  const head = `<h4>配音脚本 <span class="kv">${esc(engineLabel(state.engines, inst.tts.engine))} · ${esc(inst.tts.voice_id)}（已锁定）</span></h4>`;
  const sc = v.speech_script;
  if (!sc) {
    if (!state.scriptLoading.has(v.id)) loadScript(v);
    return `<section>${head}<div class="muted small">配音导演正在生成脚本……</div></section>`;
  }
  const emoOpts = (cur) => Object.entries(SPEECH_EMOTION_ZH).map(([k, n]) => `<option value="${k}" ${k === cur ? "selected" : ""}>${n}</option>`).join("");
  const nvOpts = (cur) => `<option value="">无</option>` + Object.entries(NONVERBAL_ZH)
    .map(([k, n]) => `<option value="${k}" ${k === cur ? "selected" : ""}>${n}</option>`).join("");
  const rows = sc.segments.map((g, i) => `<div class="seg-row" data-seg="${i}">
      <div class="seg-text">${i + 1}. ${esc(g.text)}</div>
      <label class="small">风格<input data-f="style" maxlength="24" value="${esc(g.style)}"></label>
      <div class="seg-grid">
        <label class="small">情绪<select data-f="emotion">${emoOpts(g.emotion)}</select></label>
        <label class="small">非语言<select data-f="nonverbal">${nvOpts(g.nonverbal)}</select></label>
        <label class="small">停顿 ms<input data-f="pause_after_ms" type="number" min="0" max="1000" step="50" value="${g.pause_after_ms}"></label>
      </div>
      ${slider(`s-int-${i}`, "强度", 0, 0.6, g.emotion_intensity, 0.05, "emotion_intensity")}
      ${slider(`s-spd-${i}`, "语速", 0.85, 1.15, g.speed, 0.01, "speed")}
      <label class="small">强调词（逗号分隔，最多 2 个）<input data-f="emphasis" value="${esc((g.emphasis || []).join("，"))}"></label>
    </div>`).join("");
  const r = v.render;
  const renderInfo = r ? `<div class="kv">已合成：${r.duration_s}s · 推理 ${r.infer_ms}ms · RTF ${r.rtf}
      ${r.dropped?.length ? `<br>该引擎不支持（已忽略）：${esc(r.dropped.join("、"))}` : ""}</div>` : "";
  const caps = state.engines.find((e) => e.id === inst.tts.engine)?.caps;
  return `<section>${head}
    <div class="small muted">导演：${esc(DIRECTOR_ZH[sc.director] || sc.director)} · 引擎能力：${esc(capsText(caps))}</div>
    ${sc.notes?.length ? `<details><summary class="small muted">校验记录 ${sc.notes.length}</summary><ul class="small">${sc.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></details>` : ""}
    ${rows}
    <div class="btn-row"><button class="btn" id="btn-resynth">按脚本重新合成</button>
      ${v.audio_url ? `<button class="btn ghost" id="btn-play">播放当前</button>` : ""}</div>
    ${renderInfo}
    <div class="kv">${esc(fmtLatency(v.latency_ms))}</div></section>`;
}

async function loadScript(v) {
  state.scriptLoading.add(v.id);
  try {
    v.speech_script = await api.script(v.id);
    if (selectedVariant(findTurn(state.selectedTurnId) || { variants: [] })?.id === v.id) renderPanel();
  } catch (e) {
    toast(`配音脚本生成失败：${e.message}`, true);
  } finally {
    state.scriptLoading.delete(v.id);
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

async function resynth(t, v) {
  if (!v.speech_script) return;
  await speak(t.id, { script: collectScript(v) });
}

async function markWrong(memoryId) {
  if (!confirm("删除这条记忆？之后的回复不会再用到它（可以在“记忆”页恢复）。")) return;
  try {
    await api.deleteMemory(memoryId);
    toast("已删除，可以在“记忆”页恢复");
    memoryPanel.refresh();
  } catch (e) {
    toast(e.message, true);
  }
}

// ------------------------------------------------------------ 麦克风
function setMicState(st, text) {
  $("#mic-dot").className = `mic-dot ${st}`;
  $("#mic-state").textContent = text || "";
}

async function toggleContinuous() {
  const btn = $("#mic-toggle");
  if (voice.continuous) {
    await voice.stopContinuous();
    btn.textContent = "开始连续语音对话";
    btn.classList.remove("on");
    $("#ptt").disabled = false;
    return;
  }
  try {
    await voice.startContinuous();
    btn.textContent = "结束连续对话";
    btn.classList.add("on");
    $("#ptt").disabled = true;
  } catch (e) {
    toast(`无法开启连续对话：${e.message}`, true);
    setMicState("idle", "麦克风未开启");
  }
}

function bindPushToTalk() {
  const btn = $("#ptt");
  let recording = false;
  const start = async (e) => {
    e.preventDefault();
    if (state.busy || voice.continuous || recording) return;
    recording = true;
    try {
      await voice.startPTT();
    } catch (err) {
      recording = false;
      toast(`无法打开麦克风：${err.message}`, true);
    }
  };
  const stop = async () => {
    if (!recording) return;
    recording = false;
    const wav = await voice.stopPTT();
    if (wav) await sendTurn({ audio: wav });
    else setMicState("idle", "录音太短，已取消");
  };
  btn.addEventListener("pointerdown", start);
  btn.addEventListener("pointerup", stop);
  btn.addEventListener("pointerleave", stop);
}

// ------------------------------------------------------------ 事件绑定
function switchTab(tab) {
  state.tab = tab;
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  $("#panel").classList.toggle("hidden", tab !== "panel");
  $("#memory-panel").classList.toggle("hidden", tab !== "memory-panel");
  memoryPanel.visible = tab === "memory-panel";
  if (memoryPanel.visible) memoryPanel.refresh();
}

function bindEvents() {
  $("#script-next").addEventListener("click", (e) => {
    const idx = Number(e.currentTarget.dataset.idx);
    sendTurn({ text: currentScenario().script[idx].turn.user, scenarioTurn: idx });
  });
  $("#text-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = $("#text-input").value.trim();
    if (!text) return;
    $("#text-input").value = "";
    sendTurn({ text });
  });
  $("#mic-toggle").addEventListener("click", toggleContinuous);
  bindPushToTalk();
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $("#panel").addEventListener("click", (e) => {
    const el = e.target.closest("[data-wrong]");
    if (el) markWrong(el.dataset.wrong);
  });
  $("#messages").addEventListener("click", (e) => {
    const el = e.target.closest("[data-select],[data-play],[data-play-url],[data-ver]");
    if (!el) return;
    if (el.dataset.select) {
      state.selectedTurnId = el.dataset.select;
      renderMessages();
      renderPanel();
      if (state.tab !== "panel") switchTab("panel");
    } else if (el.dataset.play) {
      speak(el.dataset.play);
    } else if (el.dataset.playUrl) {
      playUrl(el.dataset.playUrl);
    } else if (el.dataset.ver) {
      switchVersion(el.dataset.ver, Number(el.dataset.delta));
    }
  });
}

init();

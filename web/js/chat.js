// 对话页（一个角色实例 = 一条对话）：连续语音交互 + 可更正的意图/策略面板 + 防护与记忆展示 + 声音表达调整
import { bindViewMode, isAdvanced } from "./view-mode.js";
import { api } from "./api.js";
import {
  AGREEMENT_ZH, EMOTION_ZH, GUARD_ACTION_ZH, GUARD_LEVEL_ZH, LAYER_ZH, MEMORY_MODE_ZH, TRACE_REASON_ZH,
  DIRECTOR_ZH, ENGINE_STATUS_ZH, NONVERBAL_ZH, SPEECH_EMOTION_ZH, capsText, engineLabel,
  esc, fmtGap, fmtLatency, fmtTime, guardCat, llmText, modelRows, overridesText, pct, selectedVariant,
  strategyChip, toast, usesGemini,
} from "./common.js";
import { MemoryPanel } from "./memory.js";
import { VoiceInput } from "./recorder.js";
import { Microphone, micError } from "./microphone.js";

const $ = (s) => document.querySelector(s);
const state = {
  health: null, scenarios: [], strategies: [], intents: {}, engines: [], engineStatus: "", scriptLoading: new Set(),
  instance: null, selectedTurnId: null, busy: false, pending: null, failedTurn: null, tab: "panel",
  freshVariant: null, popped: new Set(), playToken: null,
};
const player = new Audio();
let stopPlayback = null;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** 这一版回复的各条消息（旧数据按一条处理）。 */
function bubblesOf(v) {
  return v.parts?.length ? v.parts : [{ say: v.reply_text, purpose: null }];
}

/** 新回复依次弹出：下一条的出现时间取决于上一条的长短（0.5–0.9 秒）。 */
function popDelays(bubbles) {
  let t = 0;
  return bubbles.map((b, i) => {
    const d = t;
    t += Math.min(900, Math.max(500, 300 + 25 * [...(bubbles[i].say || "")].length));
    return d;
  });
}

/** 播放时高亮正在说的那条消息（直接改 DOM，不重绘，避免打断弹出动画）。 */
function setSpeaking(turnId, part) {
  document.querySelectorAll(".bubble-row.speaking").forEach((el) => el.classList.remove("speaking"));
  if (turnId == null) return;
  document.querySelector(`.bubble-row[data-turn="${turnId}"][data-part="${part}"]`)?.classList.add("speaking");
}

function interruptPlayback() {
  state.playToken = null;
  if (stopPlayback) stopPlayback();
}
let voice = null;
let microphone = null;
let memoryPanel = null;

// ------------------------------------------------------------ 初始化
async function init() {
  const id = new URLSearchParams(location.search).get("instance");
  if (!id) {
    location.replace("index.html");
    return;
  }
  bindViewMode(updateView);
  try {
    state.instance = await api.getInstance(id);
  } catch (e) {
    toast(`加载失败：${e.message}`, true);
    $("#messages").innerHTML = `<div class="empty">无法加载这个角色实例（${esc(e.message)}）。<br><a href="index.html">返回实例列表</a></div>`;
    return;
  }
  state.selectedTurnId = state.instance.turns.at(-1)?.id || null;
  memoryPanel = new MemoryPanel($("#memory-panel"), state.instance);
  microphone = new Microphone();
  voice = new VoiceInput({ getStream: () => microphone.open(),
    onUtterance: (wav) => sendTurn({ audio: wav }), onState: setMicState });
  $("#chat-name").textContent = state.instance.label;
  document.title = `${state.instance.label} · 语音陪伴`;
  bindEvents();
  updateView();
  if (!window.isSecureContext) {
    toast("当前页面不是安全上下文，浏览器会禁用麦克风。请通过 localhost（SSH 端口转发）或 HTTPS 访问。", true);
  }
}

function renderStatus() {
  const h = state.health;
  if (!h || !isAdvanced()) return;
  const badge = (ok, okText, badText) => `<span class="badge ${ok ? "ok" : "warn"}">${esc(ok ? okText : badText)}</span>`;
  const eng = state.instance.tts.engine;
  const st = state.engineStatus;
  $("#status").innerHTML = [
    badge(h.llm_configured, `LLM：${h.models.llm}`, "未配置 DASHSCOPE_API_KEY"),
    badge(h.llm_configured, `ASR：${h.models.asr}`, "ASR 不可用"),
    `<span class="badge ${st === "running" ? "ok" : st === "unavailable" ? "warn" : ""}">TTS：${esc(engineLabel(state.engines, eng))}（${esc(ENGINE_STATUS_ZH[st] || st)}）</span>`,
    `<span class="badge">${h.ser_provider === "none" ? "情绪识别：仅 ASR 标签" : "情绪识别：" + esc(h.models.ser)}</span>`,
    usesGemini(state.instance.llm) ? geminiBadge(h.gemini) : "",
  ].join("");
}

function geminiBadge(g) {
  if (!g?.configured) return `<span class="badge warn">本实例选了 Gemini，但未配置 GEMINI_API_KEY</span>`;
  const u = g.usage || { calls: 0 };
  const limit = u.daily_limit ? ` / 上限 ${u.daily_limit}` : "";
  const full = u.daily_limit && u.calls >= u.daily_limit;
  return `<span class="badge ${full ? "warn" : "ok"}">Gemini：${esc(g.model)} · 今日 ${u.calls} 次${limit}</span>`;
}

let detailsRequest;
async function updateView() {
  if (!voice) return;
  if (!isAdvanced()) {
    switchTab("panel");
    renderMessages();
    return;
  }
  if (!detailsRequest) {
    detailsRequest = Promise.all([api.health(), api.scenarios(), api.strategies(), api.intents(), api.ttsEngines(true)])
      .then(([health, scenarios, strategies, intents, engines]) => {
        Object.assign(state, { health, scenarios, strategies, intents, engines });
        state.engineStatus = engines.find(e => e.id === state.instance.tts.engine)?.status || "unavailable";
      });
  }
  try { await detailsRequest; } catch (e) {
    detailsRequest = null;
    toast(`加载高级设置失败：${e.message}`, true);
    renderMessages();
    return;
  }
  if (!isAdvanced()) return;
  renderStatus();
  renderInstanceInfo();
  renderAll();
}

function renderInstanceInfo() {
  const i = state.instance;
  const c = i.card;
  $("#inst-info").innerHTML = `<div><b>${esc(i.label)}</b></div>
    <div class="identity">${esc(c.name)} · ${esc(c.identity)}</div>
    <div class="ic-tags">
      <span class="chip ${i.memory_mode === "layered" ? "comfort" : ""}">${esc(MEMORY_MODE_ZH[i.memory_mode])}</span></div>
    <div class="small">模型：${esc(llmText(i.llm))}</div>
    <div class="small">TTS：${esc(engineLabel(state.engines, i.tts.engine))}</div>
    <div class="small">音色：${esc(i.tts.voice_id)} · 配音导演：${esc(DIRECTOR_ZH[i.tts.director] || i.tts.director)}</div>
    <div class="small muted">基础风格：${esc(i.tts.base_style || "—")} · 语速 ${i.tts.base_speed} · 音量 ${i.tts.volume_db}dB</div>
    <details><summary class="small muted">角色卡快照（创建时冻结）</summary><div class="small">${esc(c.persona)}</div>
      ${c.supported_tasks?.length ? `<div class="small">可承接的任务：${esc(c.supported_tasks.join("、"))}</div>` : ""}
      <ul class="small">${[...c.speaking_style, ...c.boundaries].map((x) => `<li>${esc(x)}</li>`).join("")}</ul></details>
    <div class="small muted">创建于 ${esc(fmtTime(i.created_at))}</div>`;
  $("#link-export").href = api.exportUrl(i.id);
  $("#link-export").setAttribute("download", `${i.id}.md`);
}

function renderScenarioInfo() {
  const sc = state.scenarios.find(s => s.id === state.instance?.scenario_id);
  $("#scenario-card").classList.toggle("hidden", !sc);
  if (!sc) return;
  $("#scenario-info").innerHTML = [`<b>${esc(sc.title)}</b>`, esc(sc.background),
    sc.goal && `对话目标：${esc(sc.goal)}`].filter(Boolean).join("<br>");
}

async function refreshInstance() {
  state.instance = await api.getInstance(state.instance.id);
  memoryPanel.instance = state.instance;
  renderAll();
}

function renderAll() {
  renderMessages();
  renderPanel();
  if (isAdvanced()) renderScenarioInfo();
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
  if (!inst.turns.length && !state.pending && !state.failedTurn) {
    parts.push(`<div class="empty">这是和${esc(inst.card.name)}的对话。点击“开始连续语音对话”直接说话，或在下方打字。</div>`);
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
      : (isAdvanced() ? (ev?.simulated ? "文字 · 模拟声音证据" : "文字") : "");
    parts.push(`<div class="msg user"><div class="bubble">${esc(t.user_text)}</div>${src ? `<div class="meta">${src}</div>` : ""}</div>`);
    const versions = isAdvanced() && t.variants.length > 1
      ? `<span><button class="linkbtn" data-ver="${t.id}" data-delta="-1" ${idx === 0 ? "disabled" : ""}>◀</button>
         版本 ${idx + 1}/${t.variants.length}
         <button class="linkbtn" data-ver="${t.id}" data-delta="1" ${idx === t.variants.length - 1 ? "disabled" : ""}>▶</button></span>`
      : "";
    const corrected = isAdvanced() && v.overrides ? `<span title="用户更正">已更正：${esc(overridesText(v.overrides, state.intents))}</span>` : "";
    const note = v.note ? `<div class="note-card"><div class="small muted">屏幕卡片（不朗读）</div>${esc(v.note)}</div>` : "";
    const bubbles = bubblesOf(v);
    const pop = state.freshVariant === v.id && !state.popped.has(v.id);
    if (pop) state.popped.add(v.id);
    const delays = popDelays(bubbles);
    const rows = bubbles.map((b, i) => `<div class="bubble-row ${pop ? "pop" : ""}" data-turn="${t.id}" data-part="${i}"
        ${pop ? `style="animation-delay:${delays[i]}ms"` : ""}>
        <div class="bubble" ${isAdvanced() ? `data-select="${t.id}" title="点击查看分析"` : ""}>${esc(b.say)}</div>
        ${bubbles.length > 1 ? `<button class="linkbtn part-play" data-play="${t.id}" data-part="${i}"
          title="播放这一条" aria-label="播放第 ${i + 1} 条">▶</button>` : ""}</div>`).join("");
    const anyAudio = (v.audio_urls || []).some(Boolean) || v.audio_url;
    parts.push(`<div class="msg bot ${isAdvanced() && t.id === state.selectedTurnId ? "selected" : ""}">
      ${rows}${note}
      <div class="meta">${isAdvanced() ? strategyChip(v, state.strategies) + guardChip(v) : ""}
        <button class="linkbtn" data-play="${t.id}">${anyAudio ? (bubbles.length > 1 ? "依次播放" : "播放") : "合成语音"}</button>
        ${versions} ${corrected}</div></div>`);
  }
  if (state.pending) {
    parts.push(`<div class="msg user"><div class="bubble">${esc(state.pending)}</div></div>`);
    parts.push(`<div class="msg bot thinking"><div class="bubble">思考中……</div></div>`);
  } else if (state.failedTurn) {
    const failed = state.failedTurn;
    const retry = failed.retryable ? '<button type="button" class="linkbtn" data-retry-turn>重新发送</button>' : "";
    parts.push(`<div class="msg user"><div class="bubble">${esc(failed.text || "语音消息")}</div>
      <div class="meta" role="alert">${esc(failed.message)} ${retry}</div></div>`);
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
  interruptPlayback();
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

async function sendTurn({ text, audio }) {
  if (!(await beginRequest("处理中……"))) return;
  state.failedTurn = null;
  state.pending = text || "（语音识别中……）";
  renderMessages();
  let turn;
  try {
    turn = await api.postTurn(state.instance.id, { text, audio });
  } catch (e) {
    state.pending = null;
    const retryable = e.status === 502 || e.status === 503;
    const detail = audio && e.message.includes("没有识别到有效内容")
      ? "录音已收到，但没有识别到文字。请打开麦克风设置，检测输入电平或换一个设备。" : e.message;
    state.failedTurn = { text, audio, retryable, message: retryable ? e.message :
      (e.status && e.status < 500 ? detail : "未能确认发送结果，请刷新查看对话记录。") };
    renderMessages();
    await endRequest(null);
    return;
  }
  state.pending = null;
  state.instance.turns.push(turn);
  state.selectedTurnId = turn.id;
  state.freshVariant = selectedVariant(turn)?.id || null;
  renderAll();
  memoryPanel.refreshSoon();
  await endRequest(turn.id);
}

async function afterInteraction() {
  if (voice.continuous) {
    try { await voice.resume(); }
    catch (err) {
      await voice.stopContinuous();
      resetMicButtons();
      setMicState("idle", micError(err));
    }
  } else setMicState("idle", "麦克风未开启");
}

/**
 * 为某轮当前选中的版本合成（如需要）并播放。多条消息逐条合成、按顺序连播：
 * 播放第 i 条时就开始合成第 i+1 条。part 指定只播放某一条；script 是用户在“配音脚本”里调整过的脚本。
 */
async function speak(turnId, { script = null, part = null } = {}) {
  const t = findTurn(turnId);
  if (!t) return;
  const v = selectedVariant(t);
  const n = bubblesOf(v).length;
  const order = part === null ? [...Array(n).keys()] : [part];
  interruptPlayback();
  const token = {};
  state.playToken = token;
  const label = !isAdvanced() || state.engineStatus === "running" ? "正在准备语音回复……" : "启动 TTS 引擎并合成中……";
  const fetchPart = (i, withScript) => {
    const ready = v.audio_urls?.[i] || (n === 1 && v.audio_url);
    if (ready && !withScript) return Promise.resolve(ready);
    return api.speech(v.id, withScript ? script : null, i).then((res) => {
      Object.assign(v, res.variant);
      state.engineStatus = "running";
      return res.audio_url;
    });
  };
  let next = fetchPart(order[0], Boolean(script));
  for (let k = 0; k < order.length; k++) {
    let url;
    try {
      if (!(v.audio_urls?.[order[k]]) || script) {
        if (voice.continuous) await voice.pause(label);
        else setMicState("processing", label);
      }
      url = await next;
    } catch (e) {
      toast(`语音合成失败：${e.message}`, true);
      break;
    }
    if (state.playToken !== token) return;  // 被新的操作打断
    renderStatus();
    renderMessages();
    if (state.selectedTurnId === t.id && (k === 0 || script)) renderPanel();
    // 播放这一条的同时合成下一条（编辑过的脚本已随第一条请求保存，后面各条直接用）
    next = k + 1 < order.length ? fetchPart(order[k + 1], false) : null;
    next?.catch(() => {});
    const finished = await playUrl(url, { turnId, part: order[k], resume: false });
    if (!finished || state.playToken !== token) return;
    if (k + 1 < order.length) await sleep(250);  // 消息之间留一点间隔
  }
  if (state.playToken === token) state.playToken = null;
  if (!state.busy) await afterInteraction();
}

/** 播放一段音频。返回 true 表示自然播完，false 表示被打断。resume=false 时播完不恢复麦克风监听。 */
async function playUrl(url, { turnId = null, part = 0, resume = true } = {}) {
  if (stopPlayback) stopPlayback();
  if (voice.continuous) await voice.pause("角色说话中……");
  setMicState("playing", "播放中……");
  player.src = url;
  setSpeaking(turnId, part);
  const finished = await new Promise((resolve) => {
    stopPlayback = () => { player.pause(); resolve(false); };
    player.onended = () => resolve(true);
    player.onerror = () => resolve(true);
    player.play().catch(() => {
      toast("浏览器阻止了自动播放，请点击“播放”", true);
      resolve(false);
    });
  });
  stopPlayback = null;
  setSpeaking(null);
  if (resume && !state.busy) await afterInteraction();
  return finished;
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

function renderPanel() {
  if (!isAdvanced() || !state.health) return;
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
  h.push(`<section><h4>回应策略</h4>`);
  const rows = modelRows(state.instance.llm, v.models);
  if (rows.length && usesGemini(state.instance.llm)) {
    h.push(`<div class="small muted">本轮模型：${rows.map((r) => `${esc(r.stage)} ${esc(r.model)}`).join(" · ")}</div>`);
    for (const r of rows.filter((x) => x.fellBack)) {
      h.push(`<div class="warn-box small">本轮 Gemini 不可用，${esc(r.stage)}改用了千问。</div>`);
    }
  }
  if (plan) {
    h.push(`<label>策略 <select id="p-strategy">${state.strategies.map((s) =>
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
  if (!(await beginRequest("重新回应中……"))) return;
  const btn = $("#btn-regen");
  btn.disabled = true;
  btn.textContent = "生成中……";
  let ok = false;
  try {
    const nv = await api.regenerate(t.id, overrides);
    await refreshInstance();
    state.selectedTurnId = t.id;
    state.freshVariant = nv?.id || null;
    renderAll();
    ok = true;
  } catch (e) {
    toast(`重新回应失败：${e.message}`, true);
    renderPanel();
  }
  await endRequest(ok ? t.id : null);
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
  const caps = state.engines.find((e) => e.id === inst.tts.engine)?.caps;
  const inline = Boolean(caps?.inline_controls);
  const multi = bubblesOf(v).length > 1;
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
  const renders = (v.audio_parts || []).map((a) => a?.render).filter(Boolean);
  if (!renders.length && v.render) renders.push(v.render);
  const renderInfo = renders.map((r, i) => `<div class="kv">${renders.length > 1 ? `第 ${i + 1} 条` : "已合成"}：${r.duration_s}s · 推理 ${r.infer_ms}ms · RTF ${r.rtf}
      ${r.segments?.length ? ` · ${r.segments.length} 次合成` : ""}
      ${r.notes?.length ? `<br>${esc(r.notes.join("；"))}` : ""}
      ${r.dropped?.length ? `<br>该引擎不支持（已忽略）：${esc(r.dropped.join("、"))}` : ""}</div>`).join("");
  const cues = sc.cues ? `<details><summary class="small muted">配音输入转换（${esc(sc.cues.profile)}）</summary><ul class="small">
      ${sc.cues.items.map((c, i) => `<li>${i + 1}. ${esc(c.tagged_text || c.instruction || (c.emo_weights ? Object.entries(c.emo_weights).filter(([, x]) => x > 0).map(([k, x]) => `${k} ${x}`).join("，") : "（用确定性映射）"))}
        ${c.instruction && c.tagged_text ? `<br><span class="muted">${esc(c.instruction)}</span>` : ""}</li>`).join("")}
      ${sc.cues.notes.map((n) => `<li class="muted">${esc(n)}</li>`).join("")}</ul></details>` : "";
  return `<section>${head}
    <div class="small muted">导演：${esc(DIRECTOR_ZH[sc.director] || sc.director)} · 引擎能力：${esc(capsText(caps))}</div>
    ${sc.notes?.length ? `<details><summary class="small muted">校验记录 ${sc.notes.length}</summary><ul class="small">${sc.notes.map((n) => `<li>${esc(n)}</li>`).join("")}</ul></details>` : ""}
    ${cues}
    ${inline ? '<div class="small muted">把光标放在转折或发声处，再选标签。保留原台词，每条消息最多插入一个声音。</div>' : ""}
    ${rows}
    <div class="btn-row"><button class="btn" id="btn-resynth">按脚本重新合成</button>
      ${renders.length ? `<button class="btn ghost" id="btn-play">播放当前</button>` : ""}</div>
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
  $("#mic-settings-controls").disabled = st !== "idle";
  if (st !== "idle") microphone?.stopCheck("检测已结束。");
}

function resetMicButtons() {
  $("#mic-toggle").textContent = "开始连续语音对话";
  $("#mic-toggle").classList.remove("on");
  $("#ptt").disabled = false;
}

async function toggleContinuous() {
  const btn = $("#mic-toggle");
  if (state.busy || voice.ptt) return;
  if (voice.continuous) {
    await voice.stopContinuous();
    resetMicButtons();
    return;
  }
  btn.disabled = $("#ptt").disabled = true;
  try {
    await voice.startContinuous();
    btn.textContent = "结束连续对话";
    btn.classList.add("on");
    $("#ptt").disabled = true;
  } catch (e) {
    resetMicButtons();
    setMicState("idle", `无法开启连续对话：${micError(e)}`);
  } finally {
    btn.disabled = false;
  }
}

function bindPushToTalk() {
  const btn = $("#ptt");
  let starting = null;
  let activePointer = null;

  function start() {
    if (state.busy || voice.continuous || starting) return;
    $("#mic-toggle").disabled = true;
    starting = voice.startPTT().then(() => true).catch(err => {
      setMicState("idle", `无法打开麦克风：${micError(err)}`);
      return false;
    });
  }

  async function stop(send) {
    if (!starting) return;
    const ready = await starting;
    starting = null;
    $("#mic-toggle").disabled = false;
    if (!ready) return;
    const wav = await voice.stopPTT();
    if (wav && send) await sendTurn({ audio: wav });
    else setMicState("idle", send ? "录音太短，已取消" : "录音已取消");
  }

  btn.addEventListener("pointerdown", event => {
    if (!event.isPrimary || event.button !== 0 || starting) return;
    event.preventDefault();
    activePointer = event.pointerId;
    btn.setPointerCapture(activePointer);
    start();
  });
  function release(event) {
    if (event.pointerId !== activePointer) return;
    activePointer = null;
    stop(event.type === "pointerup");
  }
  btn.addEventListener("pointerup", release);
  btn.addEventListener("lostpointercapture", release);
  btn.addEventListener("pointercancel", release);
  btn.addEventListener("keydown", event => {
    if (event.code !== "Space" || activePointer !== null) return;
    event.preventDefault();
    if (!event.repeat) start();
  });
  btn.addEventListener("keyup", event => {
    if (event.code === "Space" && activePointer === null) {
      event.preventDefault();
      stop(true);
    }
  });
}

// ------------------------------------------------------------ 事件绑定
function switchTab(tab) {
  state.tab = tab;
  document.querySelectorAll(".tab").forEach((b) => b.classList.toggle("active", b.dataset.tab === tab));
  $("#panel").classList.toggle("hidden", tab !== "panel");
  $("#memory-panel").classList.toggle("hidden", tab !== "memory-panel");
  memoryPanel.visible = isAdvanced() && tab === "memory-panel";
  if (memoryPanel.visible) memoryPanel.refresh();
}

function bindEvents() {
  $("#text-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const text = $("#text-input").value.trim();
    if (!text) return;
    if (!state.busy) $("#text-input").value = "";
    sendTurn({ text });
  });
  $("#mic-toggle").addEventListener("click", toggleContinuous);
  bindPushToTalk();
  document.querySelectorAll(".tab").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $("#panel").addEventListener("change", (e) => {
    if (e.target.matches("[data-inline-tag]") && e.target.value) insertInlineTag(e.target);
  });
  $("#panel").addEventListener("click", (e) => {
    const clear = e.target.closest("[data-clear-tags]");
    if (clear) {
      const row = clear.closest(".seg-row");
      const v = selectedVariant(findTurn(state.selectedTurnId));
      const field = row.querySelector('[data-f="inline_text"]');
      field.value = v.speech_script.segments[Number(row.dataset.seg)].text;
      field.focus();
      return;
    }
    const el = e.target.closest("[data-wrong]");
    if (el) markWrong(el.dataset.wrong);
  });
  $("#messages").addEventListener("click", (e) => {
    if (e.target.closest("[data-retry-turn]") && state.failedTurn?.retryable) {
      sendTurn(state.failedTurn);
      return;
    }
    const el = e.target.closest("[data-select],[data-play],[data-play-url],[data-ver]");
    if (!el) return;
    if (el.dataset.select) {
      state.selectedTurnId = el.dataset.select;
      renderMessages();
      renderPanel();
      if (state.tab !== "panel") switchTab("panel");
    } else if (el.dataset.play) {
      speak(el.dataset.play, { part: el.dataset.part != null ? Number(el.dataset.part) : null });
    } else if (el.dataset.playUrl) {
      interruptPlayback();
      playUrl(el.dataset.playUrl);
    } else if (el.dataset.ver) {
      switchVersion(el.dataset.ver, Number(el.dataset.delta));
    }
  });
}

init();

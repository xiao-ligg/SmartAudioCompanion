// 聊天窗口（一个角色实例 = 一位“好友”的对话）：
// 回复以语音条出现（语音合成好才出现，不显示“思考中”），点击播放、可“转文字”；按住说话、连续对话、聊天信息。
// 开发者模式下联动开发者面板（本轮分析、记忆、配置）。
import { isAdvanced } from "./view-mode.js";
import { api } from "./api.js";
import { catalog } from "./catalog.js";
import { MY_AVATAR, avatar, esc, fmtChatTime, overridesText, selectedVariant, toast } from "./common.js";
import { MemoryPanel } from "./memory.js";
import { VoiceInput } from "./recorder.js";
import { Microphone, micError } from "./microphone.js";
import * as devpanel from "./devpanel.js";

const $ = (s) => document.querySelector(s);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const TIME_GAP_MS = 5 * 60 * 1000;  // 两条消息相隔超过 5 分钟时显示时间
const WAVE = `<svg class="wave" viewBox="0 0 24 24" aria-hidden="true"><circle class="w0" cx="6" cy="12" r="1.9"/>
  <path class="w1" d="M10 8.2a5.2 5.2 0 0 1 0 7.6"/><path class="w2" d="M13.6 4.8a10 10 0 0 1 0 14.4"/></svg>`;

const state = {
  instance: null, openToken: 0, selectedTurnId: null,
  busy: new Set(),          // 有请求在进行的实例
  pendingUser: null,        // 已发出、还在等结果的消息 {instId, text, audio, url, duration}
  failedTurn: null,         // 发送失败的消息（同上，加 retryable、message）
  delivering: new Map(),    // 正在投递的回复：variantId → {instId, shown, play}
  failedParts: new Map(),   // 语音合成失败、改为显示文字的消息：variantId → Set(part)
  unplayed: new Set(),      // 新收到、还没播放的语音（只记在本页）
  justShown: new Set(),     // 刚出现的消息，播放弹出动画
  loading: null,            // 点击播放时正在合成的语音
};
const playback = { queue: [], running: false, token: 0, current: null, stop: null };
const player = new Audio();
let hooks = { onActivity() {}, onUnread() {}, onDeleted() {}, onBack() {} };
let voice = null;
let microphone = null;
let memoryPanel = null;

// ------------------------------------------------------------ 本地偏好
const prefs = {
  get(key, fallback) {
    try { const v = localStorage.getItem(key); return v === null ? fallback : JSON.parse(v); } catch { return fallback; }
  },
  set(key, value) {
    try { localStorage.setItem(key, JSON.stringify(value)); } catch {}
  },
};
const transcripts = new Set(prefs.get("eqrole.transcripts", []));  // 已“转文字”的语音
function toggleTranscript(key) {
  if (transcripts.has(key)) transcripts.delete(key);
  else transcripts.add(key);
  prefs.set("eqrole.transcripts", [...transcripts].slice(-500));
}
const autoplay = () => prefs.get("eqrole.autoplay", true) !== false;

// ------------------------------------------------------------ 数据辅助
/** 这一版回复的各条消息（旧数据按一条处理）。 */
export function bubblesOf(v) {
  return v.parts?.length ? v.parts : [{ say: v.reply_text, purpose: null }];
}
const partKey = (vid, i) => `${vid}:${i}`;
const userKey = (turnId) => `u:${turnId}`;
function splitKey(key) {
  const i = key.lastIndexOf(":");
  return [key.slice(0, i), Number(key.slice(i + 1))];
}
function audioUrl(v, i) {
  return v.audio_urls?.[i] || (bubblesOf(v).length === 1 ? v.audio_url : null) || null;
}
function partSeconds(v, i) {
  const r = v.audio_parts?.[i]?.render || (bubblesOf(v).length === 1 ? v.render : null);
  return r?.duration_s ?? null;
}
const wavSeconds = (blob) => Math.max(0, (blob.size - 44) / 32000);  // 16kHz 单声道 16 位
const isOpen = (instId) => state.instance?.id === instId;

function findTurn(id) {
  return state.instance?.turns.find((t) => t.id === id);
}
function findVariant(vid) {
  for (const t of state.instance?.turns || []) {
    const v = t.variants.find((x) => x.id === vid);
    if (v) return [t, v];
  }
  return [null, null];
}

/** 合成结果写回：投递时持有的对象和当前对话里的对象（重新打开对话后是新对象）都要更新。 */
function applyVariant(v, updated) {
  Object.assign(v, updated);
  const [, cur] = findVariant(updated.id);
  if (cur && cur !== v) Object.assign(cur, updated);
}

async function synthPart(v, i, script = null) {
  const res = await api.speech(v.id, script, i);
  applyVariant(v, res.variant);
  devpanel.meta.engineStatus = "running";
  return res.audio_url;
}

// ------------------------------------------------------------ 初始化、打开与关闭
export function initChat(h) {
  hooks = { ...hooks, ...h };
  microphone = new Microphone();
  voice = new VoiceInput({ getStream: () => microphone.open(),
    onUtterance: (wav) => sendTurn({ audio: wav }), onState: setCallState });
  memoryPanel = new MemoryPanel($("#memory-panel"), null);
  devpanel.initDevPanel({ state, findTurn, bubblesOf, regenerate, resynth, playTurn, memoryPanel, toast });
  bindEvents();
  setInputMode(prefs.get("eqrole.inputMode", "voice"));
}

export async function openChat(id) {
  if (state.instance?.id === id) return;
  if (state.instance) await closeChat();
  const token = ++state.openToken;
  $("#chat-empty").hidden = true;
  $("#chat-view").hidden = false;
  $("#chat-name").textContent = "";
  $("#messages").innerHTML = "";
  if (isAdvanced()) $("#panel").innerHTML = `<p class="muted small">加载中……</p>`;
  let inst;
  try {
    [inst] = await Promise.all([api.getInstance(id), catalog.loadBase().catch(() => {})]);
  } catch (e) {
    if (token === state.openToken) $("#messages").innerHTML = `<div class="sys">无法打开这个对话（${esc(e.message)}）</div>`;
    return;
  }
  if (token !== state.openToken) return;
  state.instance = inst;
  state.selectedTurnId = inst.turns.at(-1)?.id || null;
  memoryPanel.instance = inst;
  memoryPanel.data = null;
  $("#chat-name").textContent = inst.label;
  document.title = `${inst.label} · 语音陪伴`;
  renderMessages();
  if (isAdvanced()) refreshDev();
  if (!window.isSecureContext) {
    toast("当前页面不是安全上下文，浏览器会禁用麦克风。请通过 localhost（SSH 端口转发）或 HTTPS 访问。", true);
  }
}

export async function closeChat() {
  state.openToken++;
  interruptPlayback();
  if (voice.ptt) await voice.stopPTT().catch(() => {});
  $("#ptt-overlay").hidden = true;
  if (voice.continuous) await voice.stopContinuous();
  setCallState("idle");
  state.instance = null;
  state.selectedTurnId = null;
  memoryPanel.instance = null;
  memoryPanel.visible = false;
  if ($("#info-drawer").open) $("#info-drawer").close();
  document.getElementById("app").classList.remove("dev-open");
  $("#chat-view").hidden = true;
  $("#chat-empty").hidden = false;
  document.title = "语音陪伴";
  if (isAdvanced()) devpanel.renderAll();
}

/** 切换标准模式 / 开发者模式。 */
export function onModeChange() {
  if (!isAdvanced()) {
    devpanel.switchTab("panel", { visible: false });
    document.getElementById("app").classList.remove("dev-open");
    if (state.instance) renderMessages({ keepScroll: true });
    return;
  }
  refreshDev();
}

async function refreshDev() {
  try { await devpanel.loadMeta(); } catch (e) {
    toast(`加载开发者信息失败：${e.message}`, true);
    return;
  }
  if (!isAdvanced()) return;
  if (state.instance) renderMessages({ keepScroll: true });
  devpanel.renderAll();
  const active = document.querySelector("#dev-pane .tab.active")?.dataset.tab || "panel";
  devpanel.switchTab(active);
}

function renderAll() {
  renderMessages();
  if (isAdvanced()) devpanel.renderAll();
}

// ------------------------------------------------------------ 消息渲染
function row(side, body, { pop = false } = {}) {
  const av = side === "me" ? MY_AVATAR : `<button type="button" class="avatar-btn" data-profile aria-label="查看聊天信息">
    ${avatar(state.instance.label, state.instance.card_id)}</button>`;
  return `<div class="msg ${side}${pop ? " pop" : ""}">${av}<div class="msg-body">${body}</div></div>`;
}

function voiceBubble({ key, seconds, text, mine = false, transcript = true }) {
  const secs = seconds == null ? null : Math.max(1, Math.round(seconds));
  const width = secs == null ? 96 : Math.min(240, 84 + secs * 8);
  const shown = transcript && transcripts.has(key);
  const cls = ["voice", state.loading === key && "loading", playback.current?.key === key && "playing"].filter(Boolean).join(" ");
  const dot = !mine && state.unplayed.has(key) ? `<span class="unread-dot" title="未播放"></span>` : "";
  return `<div class="voice-row">
      <button type="button" class="${cls}" data-voice="${esc(key)}" style="width:${width}px"
        aria-label="${mine ? "我的" : ""}语音${secs ? ` ${secs} 秒` : ""}，点击播放">${WAVE}<span class="secs">${secs ? `${secs}"` : ""}</span></button>
      ${dot}
      ${transcript ? `<button type="button" class="to-text" data-transcript="${esc(key)}">${shown ? "隐藏文字" : "转文字"}</button>` : ""}
    </div>
    ${shown ? `<div class="transcript">${esc(text)}</div>` : ""}`;
}

function userMessage(t, adv) {
  const meta = adv ? `<div class="msg-meta">${t.user_audio_url ? "语音" : (t.voice_evidence?.simulated ? "文字 · 模拟声音证据" : "文字")}</div>` : "";
  if (t.user_audio_url) {
    return row("me", voiceBubble({ key: userKey(t.id), mine: true, seconds: t.voice_evidence?.prosody?.duration_s, text: t.user_text }) + meta);
  }
  return row("me", `<div class="bubble">${esc(t.user_text)}</div>${meta}`);
}

function botMessages(t, adv) {
  const v = selectedVariant(t);
  if (!v) return "";
  const bubbles = bubblesOf(v);
  const d = state.delivering.get(v.id);
  const visible = d ? d.shown : bubbles.length;
  if (!visible) return "";  // 语音还没合成好：什么都不显示
  const failed = state.failedParts.get(v.id);
  const rows = [];
  for (let i = 0; i < visible; i++) {
    const key = partKey(v.id, i);
    const pop = state.justShown.has(key);
    if (failed?.has(i)) {
      rows.push(row("them", `<div class="fail-row"><div class="bubble">${esc(bubbles[i].say)}</div>
        <button type="button" class="fail-btn" data-retry-part="${esc(key)}" title="语音生成失败，点击重新生成" aria-label="语音生成失败，重新生成">!</button></div>`, { pop }));
    } else {
      rows.push(row("them", voiceBubble({ key, seconds: partSeconds(v, i), text: bubbles[i].say }), { pop }));
    }
  }
  if (v.note && !d) rows.push(row("them", `<div class="bubble note">${esc(v.note)}</div>`, { pop: state.justShown.has(`${v.id}:note`) }));
  let meta = "";
  if (adv) {
    const idx = t.variants.findIndex((x) => x.id === v.id);
    const versions = t.variants.length > 1
      ? `<span class="versions"><button type="button" class="linkbtn" data-ver="${t.id}" data-delta="-1" ${idx === 0 ? "disabled" : ""} aria-label="上一个版本">◀</button>
         版本 ${idx + 1}/${t.variants.length}
         <button type="button" class="linkbtn" data-ver="${t.id}" data-delta="1" ${idx === t.variants.length - 1 ? "disabled" : ""} aria-label="下一个版本">▶</button></span>`
      : "";
    const corrected = v.overrides ? `<span title="用户更正">已更正：${esc(overridesText(v.overrides, devpanel.meta.intents))}</span>` : "";
    meta = `<div class="turn-meta">${devpanel.strategyChip(v)}${devpanel.guardChip(v)}${versions}${corrected}
      <button type="button" class="linkbtn" data-select="${t.id}">分析</button></div>`;
  }
  return `<div class="turn-bot${adv && t.id === state.selectedTurnId ? " selected" : ""}" data-turn="${t.id}">${rows.join("")}${meta}</div>`;
}

function localUserMessage(p, failed) {
  const body = p.url
    ? voiceBubble({ key: "local", mine: true, seconds: p.duration, text: "", transcript: false })
    : `<div class="bubble">${esc(p.text)}</div>`;
  const mark = failed ? `<button type="button" class="fail-btn" data-retry-turn title="${esc(p.message)}"
    aria-label="发送失败，${p.retryable ? "点击重发" : "查看原因"}">!</button>` : "";
  return row("me", `<div class="fail-row">${mark}${body}</div>`)
    + (failed ? `<div class="sys">${esc(p.message)}${p.retryable ? "。点红色感叹号重新发送" : ""}</div>` : "");
}

function renderMessages({ keepScroll = false } = {}) {
  const box = $("#messages");
  const inst = state.instance;
  if (!inst) return;
  const nearBottom = box.scrollHeight - box.scrollTop - box.clientHeight < 80;
  const prevTop = box.scrollTop;
  const adv = isAdvanced();
  const out = [`<div class="sys">你已添加了 ${esc(inst.label)}，现在可以开始聊天了。</div>`];
  const sc = catalog.scenario(inst.scenario_id);
  if (sc) out.push(`<div class="sys">情境：${esc(sc.title)}</div>`);
  let prev = null;
  for (const t of inst.turns) {
    const newEpisode = !prev || t.episode !== prev.episode;
    if (!prev || new Date(t.created_at) - new Date(prev.created_at) > TIME_GAP_MS || (adv && newEpisode)) {
      out.push(`<div class="sys time">${esc(fmtChatTime(t.created_at))}${adv && newEpisode ? ` · 第 ${t.episode + 1} 次聊天` : ""}</div>`);
    }
    prev = t;
    out.push(userMessage(t, adv), botMessages(t, adv));
  }
  const p = state.pendingUser?.instId === inst.id ? state.pendingUser : null;
  const f = state.failedTurn?.instId === inst.id ? state.failedTurn : null;
  if (p) out.push(localUserMessage(p, false));
  else if (f) out.push(localUserMessage(f, true));
  box.innerHTML = out.join("");
  state.justShown.clear();
  box.scrollTop = keepScroll && !nearBottom ? prevTop : box.scrollHeight;
}

/** 播放状态、加载状态和未播放红点只改 DOM，不重绘（避免打断弹出动画和滚动位置）。 */
function markVoices() {
  document.querySelectorAll("#messages [data-voice]").forEach((el) => {
    const k = el.dataset.voice;
    el.classList.toggle("playing", playback.current?.key === k);
    el.classList.toggle("loading", state.loading === k);
    const dot = el.parentElement.querySelector(".unread-dot");
    if (dot && !state.unplayed.has(k)) dot.remove();
  });
}

function selectTurn(turnId, { reveal = true } = {}) {
  state.selectedTurnId = turnId;
  document.querySelectorAll("#messages .turn-bot").forEach((el) => el.classList.toggle("selected", el.dataset.turn === turnId));
  devpanel.switchTab("panel");
  devpanel.renderPanel();
  if (reveal) document.getElementById("app").classList.add("dev-open");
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
    interruptPlayback();
    renderMessages({ keepScroll: true });
    devpanel.renderPanel();
  } catch (e) {
    toast(e.message, true);
  }
}

// ------------------------------------------------------------ 发送与投递
async function sendTurn({ text, audio }) {
  const inst = state.instance;
  if (!inst) return false;
  const instId = inst.id;
  if (state.busy.has(instId)) {
    toast("对方还在回复上一条，请稍候");
    return false;
  }
  state.busy.add(instId);
  interruptPlayback();
  if (voice.continuous) await voice.pause();
  if (state.failedTurn?.url) URL.revokeObjectURL(state.failedTurn.url);
  state.failedTurn = null;
  const url = audio ? URL.createObjectURL(audio) : null;
  state.pendingUser = { instId, text, audio, url, duration: audio ? wavSeconds(audio) : null };
  renderMessages();
  let turn;
  try {
    turn = await api.postTurn(instId, { text, audio });
  } catch (e) {
    state.busy.delete(instId);
    const retryable = e.status === 502 || e.status === 503;
    const detail = audio && e.message.includes("没有识别到有效内容")
      ? "录音已收到，但没有识别到文字。可以在聊天信息的“麦克风设置”里检测输入" : e.message;
    const message = retryable ? `发送失败：${e.message}`
      : (e.status && e.status < 500 ? detail : "未能确认发送结果，请刷新查看聊天记录");
    state.failedTurn = { ...state.pendingUser, retryable, message };
    state.pendingUser = null;
    if (isOpen(instId)) renderMessages();
    maybeResume();
    return true;
  }
  state.busy.delete(instId);
  if (playback.current?.key === "local") interruptPlayback();
  if (url) URL.revokeObjectURL(url);
  state.pendingUser = null;
  hooks.onActivity(instId);
  const v = selectedVariant(turn);
  if (v) state.delivering.set(v.id, { instId, shown: 0, play: autoplay() && isOpen(instId) });
  if (isOpen(instId)) {
    state.instance.turns.push(turn);
    state.selectedTurnId = turn.id;
    renderAll();
    memoryPanel.refreshSoon();
  }
  if (v) deliver(v);
  else maybeResume();
  return true;
}

/**
 * 投递一版回复：逐条合成，每合成好一条就显示这一条语音（并按需放进播放队列），全部显示后再显示屏幕备注。
 * 下一条在上一条合成好后立即开始合成，和播放并行。投递不会被打断：停止播放、切换对话都不影响合成。
 */
async function deliver(v) {
  const d = state.delivering.get(v.id);
  const n = bubblesOf(v).length;
  let next = synthPart(v, 0);
  for (let i = 0; i < n; i++) {
    let ok = true;
    try { await next; } catch (e) {
      ok = false;
      d.error = e.message;
      if (!state.failedParts.has(v.id)) state.failedParts.set(v.id, new Set());
      state.failedParts.get(v.id).add(i);
    }
    if (i + 1 < n) {
      next = synthPart(v, i + 1);
      next.catch(() => {});
    }
    const key = partKey(v.id, i);
    d.shown = i + 1;
    if (ok) state.unplayed.add(key);
    if (i + 1 === n) state.delivering.delete(v.id);
    if (isOpen(d.instId)) {
      state.justShown.add(key);
      if (i + 1 === n && v.note) state.justShown.add(`${v.id}:note`);
      renderMessages();
      if (isAdvanced()) devpanel.refreshRenderInfo(v);
      if (ok && d.play) enqueue({ key, vid: v.id, part: i });
    } else {
      hooks.onUnread(d.instId);
    }
  }
  if (d.error && isOpen(d.instId)) {
    toast(isAdvanced() ? `语音生成失败，已改为显示文字：${d.error}` : "语音生成失败，已改为显示文字。点红色感叹号可以重试", true);
  }
  maybeResume();
}

async function retryFailed() {
  const f = state.failedTurn;
  if (!f) return;
  if (!f.retryable) {
    toast(f.message);
    return;
  }
  await sendTurn({ text: f.text, audio: f.audio });
}

async function retryPart(key) {
  const [vid, part] = splitKey(key);
  const [, v] = findVariant(vid);
  if (!v) return;
  const btn = document.querySelector(`[data-retry-part="${CSS.escape(key)}"]`);
  if (btn) btn.disabled = true;
  try {
    await synthPart(v, part);
  } catch (e) {
    toast(`语音合成失败：${e.message}`, true);
    if (btn) btn.disabled = false;
    return;
  }
  state.failedParts.get(vid)?.delete(part);
  renderMessages({ keepScroll: true });
  interruptPlayback();
  enqueue({ key, vid, part });
}

/** 请求、投递和播放都结束后，连续对话恢复监听。 */
function maybeResume() {
  if (state.busy.size || state.delivering.size || playback.running || playback.current) return;
  afterInteraction();
}

async function afterInteraction() {
  if (voice.continuous) {
    try { await voice.resume(); } catch (err) {
      await voice.stopContinuous();
      toast(`连续对话已结束：${micError(err)}`, true);
    }
  } else {
    setCallState("idle");
  }
}

// ------------------------------------------------------------ 播放
function enqueue(item) {
  playback.queue.push(item);
  if (!playback.running) pump(playback.token);
}

async function pump(token) {
  playback.running = true;
  while (playback.queue.length && token === playback.token) {
    const item = playback.queue.shift();
    const finished = await playItem(item, token);
    if (token !== playback.token) return;
    if (!finished) {
      playback.queue.length = 0;
      break;
    }
    if (playback.queue.length) await sleep(250);  // 消息之间留一点间隔
  }
  if (token !== playback.token) return;
  playback.running = false;
  maybeResume();
}

/** 停止播放并清空队列；正在投递的回复之后出现时也不再自动播放。 */
function interruptPlayback() {
  playback.token++;
  playback.queue.length = 0;
  playback.running = false;
  for (const d of state.delivering.values()) d.play = false;
  if (playback.stop) playback.stop();
}

async function playItem(item, token) {
  let url = item.url;
  if (!url) {
    const [, v] = findVariant(item.vid);
    if (!v) return false;
    url = audioUrl(v, item.part);
    if (!url) {  // 以前的回复没有音频：先合成
      state.loading = item.key;
      markVoices();
      if (voice.continuous) await voice.pause();
      try {
        url = await synthPart(v, item.part);
      } catch (e) {
        toast(`语音合成失败：${e.message}`, true);
        return false;
      } finally {
        if (state.loading === item.key) state.loading = null;
        markVoices();
      }
      renderMessages({ keepScroll: true });  // 时长有了
      if (isAdvanced()) devpanel.refreshRenderInfo(v);
      if (token !== playback.token) return false;
    }
  }
  if (token !== playback.token) return false;
  return playUrl(url, item.key);
}

/** 播放一段音频。返回 true 表示自然播完，false 表示被打断或被浏览器拦截。 */
async function playUrl(url, key) {
  if (voice.continuous) await voice.pause();
  playback.current = { key };
  setCallState("playing");
  markVoices();
  player.src = url;
  const finished = await new Promise((resolve) => {
    playback.stop = () => { player.pause(); resolve(false); };
    player.onended = () => resolve(true);
    player.onerror = () => resolve(true);
    player.play().then(() => {
      if (state.unplayed.delete(key)) markVoices();
    }).catch((err) => {
      if (err?.name === "NotAllowedError") toast("浏览器拦截了自动播放，点一下语音条即可播放");
      resolve(false);
    });
  });
  playback.stop = null;
  playback.current = null;
  markVoices();
  return finished;
}

function tapVoice(key) {
  if (playback.current?.key === key) {
    interruptPlayback();
    maybeResume();
    return;
  }
  interruptPlayback();
  if (key === "local") {
    const p = state.pendingUser || state.failedTurn;
    if (p?.url) enqueue({ key, url: p.url });
    return;
  }
  if (key.startsWith("u:")) {
    const t = findTurn(key.slice(2));
    if (t?.user_audio_url) enqueue({ key, url: t.user_audio_url });
    return;
  }
  const [vid, part] = splitKey(key);
  const [t, v] = findVariant(vid);
  if (!v) return;
  if (isAdvanced() && t.id !== state.selectedTurnId) selectTurn(t.id, { reveal: false });
  enqueue({ key, vid, part });
  // 和微信一样：接着播放同一轮里后面还没播放的消息
  for (let j = part + 1; j < bubblesOf(v).length; j++) {
    const k = partKey(vid, j);
    if (state.unplayed.has(k)) enqueue({ key: k, vid, part: j });
  }
}

/** 从头播放某一轮的全部消息（开发者面板“播放当前”）。 */
function playTurn(turnId) {
  const t = findTurn(turnId);
  if (!t) return;
  const v = selectedVariant(t);
  interruptPlayback();
  bubblesOf(v).forEach((_, i) => enqueue({ key: partKey(v.id, i), vid: v.id, part: i }));
}

// ------------------------------------------------------------ 开发者面板的回调
async function regenerate(t, overrides) {
  const instId = state.instance.id;
  if (state.busy.has(instId)) {
    toast("上一个请求还在处理，请稍候");
    return false;
  }
  state.busy.add(instId);
  interruptPlayback();
  if (voice.continuous) await voice.pause();
  let nv;
  try {
    nv = await api.regenerate(t.id, overrides);
  } catch (e) {
    state.busy.delete(instId);
    toast(`重新回应失败：${e.message}`, true);
    maybeResume();
    return false;
  }
  state.busy.delete(instId);
  state.delivering.set(nv.id, { instId, shown: 0, play: autoplay() && isOpen(instId) });
  const turn = isOpen(instId) ? findTurn(t.id) : null;
  if (turn) {
    turn.variants.push(nv);
    turn.selected_variant_id = nv.id;
    state.selectedTurnId = turn.id;
    renderAll();
  }
  deliver(nv);
  return true;
}

/** 按开发者面板里改过的配音脚本重新合成（第一条带上脚本，其余各条播放时再合成），然后从头播放。 */
async function resynth(t, v, script) {
  interruptPlayback();
  const key = partKey(v.id, 0);
  state.loading = key;
  markVoices();
  const btn = $("#btn-resynth");
  if (btn) btn.disabled = true;
  try {
    await synthPart(v, 0, script);
  } catch (e) {
    toast(`语音合成失败：${e.message}`, true);
    return;
  } finally {
    state.loading = null;
    if (btn) btn.disabled = false;
    markVoices();
  }
  state.failedParts.delete(v.id);
  renderMessages({ keepScroll: true });
  devpanel.renderPanel();
  playTurn(t.id);
}

// ------------------------------------------------------------ 输入区、按住说话、连续对话
function setInputMode(mode) {
  const voiceMode = mode === "voice";
  prefs.set("eqrole.inputMode", voiceMode ? "voice" : "text");
  document.querySelector(".composer").classList.toggle("voice-mode", voiceMode);
  $("#text-form").hidden = voiceMode;
  $("#ptt").hidden = !voiceMode;
  $("#btn-input-mode").setAttribute("aria-label", voiceMode ? "切换到键盘输入" : "切换到语音输入");
}

function syncSend() {
  $("#btn-send").classList.toggle("show", Boolean($("#text-input").value.trim()));
}

/** 连续对话状态栏。处理请求期间只显示“连续对话中”，不显示“思考”。 */
function setCallState(st) {
  const on = Boolean(voice?.continuous);
  $("#call-bar").hidden = !on;
  $("#btn-call").classList.toggle("on", on);
  $("#btn-call").setAttribute("aria-pressed", String(on));
  if (on) {
    $("#call-state").textContent = { listening: "连续对话中 · 正在听", speaking: "连续对话中 · 正在听你说",
      playing: "连续对话中 · 对方说话中" }[st] || "连续对话中";
  }
  $("#mic-settings-controls").disabled = st !== "idle";
  if (st !== "idle") microphone?.stopCheck("检测已结束。");
}

async function toggleCall() {
  if (!state.instance || voice.ptt) return;
  if (voice.continuous) {
    await voice.stopContinuous();
    setCallState("idle");
    return;
  }
  const btn = $("#btn-call");
  btn.disabled = true;
  try {
    await voice.startContinuous();
    toast("连续对话已开启，直接说话就行");
  } catch (e) {
    toast(`无法开启连续对话：${micError(e)}`, true);
  } finally {
    btn.disabled = false;
  }
  if (!voice.continuous) {
    setCallState("idle");
    return;
  }
  if (state.busy.size || state.delivering.size || playback.running) await voice.pause();
  setCallState(playback.current ? "playing" : "listening");
}

function bindPushToTalk() {
  const btn = $("#ptt");
  const overlay = $("#ptt-overlay");
  let starting = null;
  let pointer = null;
  let startY = 0;
  let cancel = false;
  let raf = 0;

  function setCancel(c) {
    cancel = c;
    overlay.classList.toggle("cancel", c);
    $("#ptt-hint").textContent = c ? "松开手指，取消发送" : "松开 发送 · 上滑 取消";
    btn.textContent = c ? "松开 取消" : "松开 发送";
  }
  function meter() {
    const chunks = voice.ptt?.chunks;
    if (chunks?.length) {
      let sum = 0;
      let n = 0;
      for (const c of chunks.slice(-8)) for (const s of c) { sum += s * s; n++; }
      const db = 10 * Math.log10(Math.max(1e-10, sum / Math.max(1, n)));
      $("#ptt-bars").style.setProperty("--lvl", Math.min(1, Math.max(0.1, (db + 55) / 40)).toFixed(2));
    }
    raf = requestAnimationFrame(meter);
  }
  function show() {
    setCancel(false);
    overlay.hidden = false;
    btn.classList.add("active");
    raf = requestAnimationFrame(meter);
  }
  function hide() {
    overlay.hidden = true;
    btn.classList.remove("active");
    btn.textContent = "按住 说话";
    cancelAnimationFrame(raf);
    $("#ptt-bars").style.removeProperty("--lvl");
  }
  function start() {
    if (!state.instance || starting) return false;
    if (voice.continuous) {
      toast("连续对话中，直接说话就行");
      return false;
    }
    if (state.busy.has(state.instance.id)) {
      toast("对方还在回复上一条，请稍候");
      return false;
    }
    interruptPlayback();
    show();
    starting = voice.startPTT().then(() => true).catch((err) => {
      toast(`无法打开麦克风：${micError(err)}`, true);
      return false;
    });
    return true;
  }
  async function stop(send) {
    if (!starting) return;
    const ready = await starting;
    starting = null;
    hide();
    if (!ready) {
      setCallState("idle");
      return;
    }
    const wav = await voice.stopPTT();
    if (wav && send) await sendTurn({ audio: wav });
    else {
      setCallState("idle");
      if (send) toast("说话时间太短");
    }
  }

  btn.addEventListener("pointerdown", (event) => {
    if (!event.isPrimary || event.button !== 0 || pointer !== null) return;
    event.preventDefault();
    if (!start()) return;
    pointer = event.pointerId;
    startY = event.clientY;
    btn.setPointerCapture(pointer);
  });
  btn.addEventListener("pointermove", (event) => {
    if (event.pointerId === pointer) setCancel(startY - event.clientY > 60);
  });
  function release(event) {
    if (event.pointerId !== pointer) return;
    pointer = null;
    stop(event.type === "pointerup" && !cancel);
  }
  btn.addEventListener("pointerup", release);
  btn.addEventListener("lostpointercapture", release);
  btn.addEventListener("pointercancel", release);
  btn.addEventListener("contextmenu", (event) => event.preventDefault());
  btn.addEventListener("keydown", (event) => {
    if (event.code !== "Space" || pointer !== null) return;
    event.preventDefault();
    if (!event.repeat) start();
  });
  btn.addEventListener("keyup", (event) => {
    if (event.code === "Space" && pointer === null) {
      event.preventDefault();
      stop(true);
    }
  });
}

// ------------------------------------------------------------ 聊天信息
function openInfo() {
  const i = state.instance;
  if (!i) return;
  const c = i.card;
  const sc = catalog.scenario(i.scenario_id);
  const list = (title, items) => items?.length
    ? `<div class="small muted">${title}</div><ul class="small">${items.map((x) => `<li>${esc(x)}</li>`).join("")}</ul>` : "";
  $("#info-body").innerHTML = `<div class="info-head">${avatar(i.label, i.card_id, "lg")}
      <div><div class="info-name">${esc(i.label)}</div><div class="small muted">${esc(c.name)} · ${esc(c.identity)}</div></div></div>
    <details class="info-row"><summary>角色设定</summary><p class="small">${esc(c.persona)}</p>
      ${list("说话风格", c.speaking_style)}${list("边界", c.boundaries)}</details>
    ${sc ? `<div class="info-row"><div class="small muted">情境</div><div>${esc(sc.title)}</div>
      ${sc.background ? `<div class="small muted">${esc(sc.background)}</div>` : ""}</div>` : ""}`;
  $("#autoplay").checked = autoplay();
  $("#link-export").href = api.exportUrl(i.id) + (isAdvanced() ? "" : "?annotate=false");
  $("#link-export").setAttribute("download", `${i.label}.md`);
  $("#info-drawer").showModal();
}

async function deleteChat() {
  const i = state.instance;
  if (!i) return;
  if (!confirm(`删除和“${i.label}”的对话？聊天记录、记忆和语音会一起删除，不能恢复。`)) return;
  try {
    await api.deleteInstance(i.id);
  } catch (e) {
    toast(e.message, true);
    return;
  }
  $("#info-drawer").close();
  hooks.onDeleted(i.id);
}

// ------------------------------------------------------------ 事件绑定
function bindEvents() {
  $("#text-form").addEventListener("submit", (e) => {
    e.preventDefault();
    const input = $("#text-input");
    const text = input.value.trim();
    if (!text || !state.instance) return;
    if (state.busy.has(state.instance.id)) {
      toast("对方还在回复上一条，请稍候");
      return;
    }
    input.value = "";
    syncSend();
    sendTurn({ text });
  });
  $("#text-input").addEventListener("input", syncSend);
  $("#btn-input-mode").addEventListener("click", () => {
    const toText = document.querySelector(".composer").classList.contains("voice-mode");
    setInputMode(toText ? "text" : "voice");
    if (toText) $("#text-input").focus();
  });
  bindPushToTalk();
  $("#btn-call").addEventListener("click", toggleCall);
  $("#call-end").addEventListener("click", toggleCall);
  $("#btn-back").addEventListener("click", () => hooks.onBack());
  $("#btn-info").addEventListener("click", openInfo);
  $("#chat-name").addEventListener("click", openInfo);
  $("#info-close").addEventListener("click", () => $("#info-drawer").close());
  $("#info-drawer").addEventListener("click", (e) => { if (e.target === e.currentTarget) e.currentTarget.close(); });
  $("#autoplay").addEventListener("change", (e) => prefs.set("eqrole.autoplay", e.target.checked));
  $("#btn-delete-chat").addEventListener("click", deleteChat);
  $("#btn-devpanel").addEventListener("click", () => document.getElementById("app").classList.toggle("dev-open"));
  $("#dev-close").addEventListener("click", () => document.getElementById("app").classList.remove("dev-open"));

  const box = $("#messages");
  box.addEventListener("click", (e) => {
    const el = e.target.closest("[data-voice],[data-transcript],[data-retry-turn],[data-retry-part],[data-select],[data-ver],[data-profile]");
    if (!el) return;
    if (el.dataset.voice !== undefined) tapVoice(el.dataset.voice);
    else if (el.dataset.transcript) {
      toggleTranscript(el.dataset.transcript);
      renderMessages({ keepScroll: true });
    } else if (el.dataset.retryTurn !== undefined) retryFailed();
    else if (el.dataset.retryPart) retryPart(el.dataset.retryPart);
    else if (el.dataset.select) selectTurn(el.dataset.select);
    else if (el.dataset.ver) switchVersion(el.dataset.ver, Number(el.dataset.delta));
    else openInfo();
  });
  // 右键（安卓上是长按）语音条，直接转文字
  box.addEventListener("contextmenu", (e) => {
    const el = e.target.closest("[data-voice]");
    if (!el || el.dataset.voice === "local") return;
    e.preventDefault();
    toggleTranscript(el.dataset.voice);
    renderMessages({ keepScroll: true });
  });
}

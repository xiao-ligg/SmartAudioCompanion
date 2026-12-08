// 角色实例主页：实例列表 + 创建实例（选择角色卡、音色、基础设定；创建后不可修改）
import { api } from "./api.js";
import { DIRECTOR_ZH, ENGINE_STATUS_ZH, MEMORY_MODE_ZH, MODE_ZH, capsText, esc, fmtTime, toast } from "./common.js";

const $ = (s) => document.querySelector(s);
const state = { health: null, roles: [], scenarios: [], engines: [], instances: [], directorTouched: false };
const player = new Audio();

async function init() {
  try {
    const [health, roles, scenarios, engines] = await Promise.all([api.health(), api.roles(), api.scenarios(), api.ttsEngines()]);
    Object.assign(state, { health, roles, scenarios, engines });
  } catch (e) {
    toast(`初始化失败：${e.message}`, true);
    return;
  }
  renderStatus();
  bindEvents();
  await loadInstances();
}

function renderStatus() {
  const h = state.health;
  const badge = (ok, text) => `<span class="badge ${ok ? "ok" : "warn"}">${esc(text)}</span>`;
  $("#status").innerHTML = [
    badge(h.llm_configured, h.llm_configured ? `LLM：${h.models.llm}` : "未配置 DASHSCOPE_API_KEY"),
    `<span class="badge">防护：规则${h.guard_provider !== "rules" ? " + " + esc(h.guard_provider) : ""}</span>`,
    `<span class="badge">记忆向量：${esc(h.embed_provider === "hash" ? "字符二元组（离线）" : h.models.embed)}</span>`,
    `<span class="badge">TTS 引擎：${state.engines.filter((e) => e.status === "running").length} 个运行中 / 共 ${state.engines.length} 个</span>`,
  ].join("");
}

async function loadInstances() {
  try {
    state.instances = await api.listInstances({ tag: $("#f-tag").value.trim() });
  } catch (e) {
    toast(e.message, true);
    return;
  }
  renderGrid();
}

function engineName(id) {
  return state.engines.find((e) => e.id === id)?.name || id;
}

function scenarioTitle(id) {
  return state.scenarios.find((s) => s.id === id)?.title || "";
}

function renderGrid() {
  const showExp = $("#f-exp").checked || $("#f-tag").value.trim();
  const list = state.instances.filter((i) => showExp || !i.tags.some((t) => t.startsWith("exp:")));
  const hidden = state.instances.length - list.length;
  const grid = $("#instance-grid");
  if (!list.length) {
    grid.innerHTML = `<div class="empty">还没有角色实例。点击右上角“创建角色实例”，从角色卡开始。
      ${hidden ? `<br><span class="small">（有 ${hidden} 个实验实例被隐藏）</span>` : ""}</div>`;
    return;
  }
  grid.innerHTML = list.map((i) => `<div class="instance-card">
      <div class="ic-head"><b>${esc(i.label)}</b><span class="badge lock" title="音色与基础设定在创建时锁定">已锁定</span></div>
      <div class="small muted">${esc(i.card_name)} · ${esc(i.card_identity)}</div>
      <div class="ic-tags">
        <span class="chip ${i.mode === "strategy" ? "advise" : ""}">${esc(MODE_ZH[i.mode])}</span>
        <span class="chip ${i.memory_mode === "layered" ? "comfort" : ""}">${esc(MEMORY_MODE_ZH[i.memory_mode])}</span>
        <span class="badge">${esc(engineName(i.tts.engine))} · ${esc(i.tts.voice_id)}</span>
        <span class="badge">${esc(DIRECTOR_ZH[i.tts.director] || i.tts.director)}</span>
        ${i.scenario_id ? `<span class="badge">${esc(scenarioTitle(i.scenario_id))}</span>` : ""}
        ${i.tags.map((t) => `<span class="badge">${esc(t)}</span>`).join("")}
      </div>
      <div class="small">${i.n_turns} 轮对话 · ${i.memory_mode === "layered" ? `${i.n_memories} 条记忆` : "不保存长期记忆"}
        · ${esc(fmtTime(i.last_active_at || i.created_at))}</div>
      ${i.last_text ? `<div class="ic-last small muted">最近：${esc(i.last_text)}</div>` : ""}
      <div class="btn-row">
        <a class="btn primary sm" href="chat.html?instance=${encodeURIComponent(i.id)}">进入对话</a>
        <a class="btn sm" href="replay.html?a=${encodeURIComponent(i.id)}">回放</a>
        <button class="btn sm ghost" data-delete="${esc(i.id)}" data-label="${esc(i.label)}">删除</button>
      </div>
    </div>`).join("") + (hidden ? `<div class="small muted">另有 ${hidden} 个实验实例已隐藏。</div>` : "");
}

// ------------------------------------------------------------ 创建实例
function slider(id, label, min, max, val, step = 1) {
  return `<div class="slider-row"><span class="small">${label}</span>
    <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"><span class="small">${val}</span></div>`;
}

function currentCard() {
  return state.roles.find((r) => r.id === $("#c-card").value);
}

function currentEngine() {
  return state.engines.find((e) => e.id === $("#c-engine").value);
}

function fillCardDependent() {
  const card = currentCard();
  if (!card) return;
  $("#c-card-preview").innerHTML = `<div class="identity">${esc(card.identity)}</div><div>${esc(card.persona)}</div>
    <details><summary class="muted">说话风格与边界</summary><ul>${[...card.speaking_style, ...card.boundaries]
      .map((x) => `<li>${esc(x)}</li>`).join("")}</ul></details>`;
  $("#c-label").placeholder = card.name;
  $("#c-style").value = card.voice_style?.instruction || "";
  const scs = state.scenarios.filter((s) => !s.role_ids.length || s.role_ids.includes(card.id));
  $("#c-scenario").innerHTML = `<option value="">自由对话</option>` +
    scs.map((s) => `<option value="${esc(s.id)}">${esc(s.title)}</option>`).join("");
  const engines = state.engines;
  const preferred = engines.find((e) => e.id === state.health.tts.default_engine) || engines[0];
  $("#c-engine").innerHTML = engines.map((e) => `<option value="${esc(e.id)}" ${e === preferred ? "selected" : ""}>
    ${esc(e.name)}（${esc(ENGINE_STATUS_ZH[e.status] || e.status)}）</option>`).join("");
  $("#c-sliders").innerHTML = slider("c-speed", "基础语速", 0.8, 1.25, 1.0, 0.05) + slider("c-volume", "音量 dB", -12, 6, 0, 1);
  $("#c-sliders").querySelectorAll("input[type=range]").forEach((el) => {
    el.addEventListener("input", () => { el.nextElementSibling.textContent = el.value; });
  });
  fillEngineDependent();
}

function fillEngineDependent() {
  const e = currentEngine();
  const card = currentCard();
  if (!e || !card) return;
  $("#c-engine-info").innerHTML = `${esc(e.description)}<br>能力：${esc(capsText(e.caps))} · 许可：${esc(e.license)}
    ${e.vram_gb ? ` · 显存约 ${e.vram_gb}GB` : ""} · 状态：${esc(ENGINE_STATUS_ZH[e.status] || e.status)}
    ${e.status === "stopped" ? "（试听或对话时自动启动）" : ""}${e.status === "unavailable" ? "（服务未运行）" : ""}`;
  const def = card.default_voices?.[e.id];
  $("#c-voice").innerHTML = e.voices.map((v) => `<option value="${esc(v.id)}" ${v.available ? "" : "disabled"}
    ${v.id === def ? "selected" : ""}>${esc(v.name)}${v.kind === "library" ? "（音色库）" : ""}${v.available ? "" : " · 未生成参考音频"}
    ${v.id === def ? " · 角色卡默认" : ""}</option>`).join("");
  if ($("#c-voice").selectedOptions[0]?.disabled) {
    const first = e.voices.find((v) => v.available);
    if (first) $("#c-voice").value = first.id;
  }
  fillVoiceInfo();
  $("#c-preview-state").textContent = "";
}

function fillVoiceInfo() {
  const v = currentEngine()?.voices.find((x) => x.id === $("#c-voice").value);
  $("#c-voice-info").textContent = v ? (v.description || "") : "该引擎没有可用的音色";
}

function ttsBinding() {
  let params = {};
  const raw = $("#c-params").value.trim();
  if (raw) {
    try { params = JSON.parse(raw); } catch { throw new Error("高级参数不是合法的 JSON"); }
  }
  return {
    engine: $("#c-engine").value, voice_id: $("#c-voice").value, base_style: $("#c-style").value.trim(),
    base_speed: Number($("#c-speed").value), volume_db: Number($("#c-volume").value),
    director: $("#c-director").value, engine_params: params,
  };
}

function openDialog() {
  $("#c-card").innerHTML = state.roles.map((r) => `<option value="${esc(r.id)}">${esc(r.name)}</option>`).join("");
  $("#c-label").value = "";
  $("#c-intro").value = "";
  $("#c-mode").value = "strategy";
  $("#c-memory").value = "layered";
  $("#c-director").value = "llm";
  $("#c-params").value = "";
  state.directorTouched = false;
  fillCardDependent();
  syncIntro();
  $("#create-dialog").showModal();
}

function syncIntro() {
  $("#c-intro-row").classList.toggle("hidden", $("#c-memory").value === "window");
}

async function preview() {
  const st = $("#c-preview-state");
  const e = currentEngine();
  st.textContent = e && e.status !== "running" ? "正在启动引擎（首次加载模型可能要几十秒）……" : "合成中……";
  try {
    const res = await api.ttsPreview({ card_id: $("#c-card").value, tts: ttsBinding() });
    const r = res.render || {};
    st.textContent = r.cached ? "（缓存）" : `RTF ${r.rtf ?? "—"}${r.dropped?.length ? ` · 该引擎不支持：${r.dropped.join("、")}` : ""}`;
    if (e) e.status = "running";
    player.src = res.audio_url;
    await player.play();
  } catch (err) {
    st.textContent = "";
    toast(`试听失败：${err.message}`, true);
  }
}

async function create(e) {
  e.preventDefault();
  const btn = $("#c-submit");
  btn.disabled = true;
  try {
    const memoryMode = $("#c-memory").value;
    const inst = await api.createInstance({
      card_id: $("#c-card").value, label: $("#c-label").value.trim(), tts: ttsBinding(), mode: $("#c-mode").value,
      memory_mode: memoryMode, scenario_id: $("#c-scenario").value || null,
      intro: memoryMode === "layered" ? $("#c-intro").value.trim() : "",
    });
    location.href = `chat.html?instance=${encodeURIComponent(inst.id)}`;
  } catch (err) {
    toast(`创建失败：${err.message}`, true);
    btn.disabled = false;
  }
}

function bindEvents() {
  $("#btn-new").addEventListener("click", openDialog);
  $("#c-cancel").addEventListener("click", () => $("#create-dialog").close());
  $("#c-card").addEventListener("change", fillCardDependent);
  $("#c-engine").addEventListener("change", fillEngineDependent);
  $("#c-voice").addEventListener("change", fillVoiceInfo);
  $("#c-director").addEventListener("change", () => { state.directorTouched = true; });
  $("#c-mode").addEventListener("change", () => {
    if (!state.directorTouched) $("#c-director").value = $("#c-mode").value === "direct" ? "plain" : "llm";
  });
  $("#c-memory").addEventListener("change", syncIntro);
  $("#c-preview").addEventListener("click", preview);
  $("#create-form").addEventListener("submit", create);
  $("#f-tag").addEventListener("change", loadInstances);
  $("#f-exp").addEventListener("change", renderGrid);
  $("#instance-grid").addEventListener("click", async (e) => {
    const el = e.target.closest("[data-delete]");
    if (!el) return;
    if (!confirm(`确定删除实例“${el.dataset.label}”？对话、记忆和音频都会一起删除，不能恢复。`)) return;
    try {
      await api.deleteInstance(el.dataset.delete);
      await loadInstances();
    } catch (err) {
      toast(err.message, true);
    }
  });
}

init();

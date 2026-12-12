// 角色实例主页：实例列表 + 创建实例（选择角色卡、音色、基础设定；创建后不可修改）
import { bindViewMode, isAdvanced } from "./view-mode.js";
import { api } from "./api.js";
import { DIRECTOR_ZH, ENGINE_STATUS_ZH, MEMORY_MODE_ZH, capsText, esc, fmtTime, llmText, toast, usesGemini } from "./common.js";

const $ = (s) => document.querySelector(s);
const state = { health: null, roles: [], scenarios: [], engines: [], instances: [] };
const player = new Audio();

let settingsRequest;
async function loadSettings() {
  if (!settingsRequest) {
    settingsRequest = Promise.all([api.health(), api.ttsEngines()]).then(([health, engines]) => {
      Object.assign(state, { health, engines });
      renderStatus();
      renderGrid();
    }).catch(error => { settingsRequest = null; throw error; });
  }
  return settingsRequest;
}

async function init() {
  bindViewMode(() => {
    if (isAdvanced()) loadSettings().catch(e => toast(e.message, true));
  });
  try {
    [state.roles, state.scenarios] = await Promise.all([api.roles(), api.scenarios()]);
    bindEvents();
    await loadInstances();
  } catch (e) {
    toast(`初始化失败：${e.message}`, true);
  }
}

function renderStatus() {
  const h = state.health;
  const badge = (ok, text) => `<span class="badge ${ok ? "ok" : "warn"}">${esc(text)}</span>`;
  $("#status").innerHTML = [
    badge(h.llm_configured, h.llm_configured ? `LLM：${h.models.llm}` : "未配置 DASHSCOPE_API_KEY"),
    badge(h.input_rules || h.guard_provider !== "rules", "输入检查：" + ([h.input_rules && "规则", h.guard_provider !== "rules" && h.guard_provider].filter(Boolean).join(" + ") || "关闭")),
    `<span class="badge">声音线索：${h.ser_provider === "emotion2vec" ? "ASR + emotion2vec" : "ASR"}</span>`,
    `<span class="badge">记忆向量：${esc(h.embed_provider === "hash" ? "字符二元组（离线）" : h.models.embed)}</span>`,
    `<span class="badge">TTS 引擎：${state.engines.filter((e) => e.status === "running").length} 个运行中 / 共 ${state.engines.length} 个</span>`,
    h.gemini?.configured ? `<span class="badge">Gemini：${esc(h.gemini.model)} · 今日 ${h.gemini.usage?.calls ?? 0} 次${h.gemini.usage?.daily_limit ? ` / 上限 ${h.gemini.usage.daily_limit}` : ""}</span>` : "",
  ].join("");
}

async function loadInstances() {
  try {
    state.instances = await api.listInstances();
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
  const list = state.instances.filter(i => !i.tags.some(tag => tag.startsWith("exp:")));
  const grid = $("#instance-grid");
  if (!list.length) {
    grid.innerHTML = `<p class="empty">选择一位角色，开始第一段对话。</p>`;
    return;
  }
  grid.innerHTML = list.map((i) => `<div class="instance-card">
      <div class="ic-head"><b>${esc(i.label)}</b><span data-advanced class="badge lock" title="音色与基础设定在创建时锁定">已锁定</span></div>
      <div class="small muted">${esc(i.card_name)} · ${esc(i.card_identity)}</div>
      <div data-advanced class="ic-tags">
        <span class="chip ${i.memory_mode === "layered" ? "comfort" : ""}">${esc(MEMORY_MODE_ZH[i.memory_mode])}</span>
        <span class="badge">${esc(engineName(i.tts.engine))} · ${esc(i.tts.voice_id)}</span>
        <span class="badge">${esc(DIRECTOR_ZH[i.tts.director] || i.tts.director)}</span>
        ${usesGemini(i.llm) ? `<span class="badge ok" title="${esc(llmText(i.llm))}">Gemini</span>` : ""}
        ${i.scenario_id ? `<span class="badge">${esc(scenarioTitle(i.scenario_id))}</span>` : ""}
      </div>
      <div class="small">${i.n_turns} 轮对话<span data-advanced> · ${i.memory_mode === "layered" ? `${i.n_memories} 条记忆` : "不保存长期记忆"}</span>
        · ${esc(fmtTime(i.last_active_at || i.created_at))}</div>
      ${i.last_text ? `<div class="ic-last small muted">最近：${esc(i.last_text)}</div>` : ""}
      <div class="btn-row">
        <a class="btn primary sm" href="chat.html?instance=${encodeURIComponent(i.id)}">进入对话</a>
        <button data-advanced class="btn sm ghost" data-delete="${esc(i.id)}" data-label="${esc(i.label)}">删除</button>
      </div>
    </div>`).join("");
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
    <details><summary class="muted">说话风格与边界</summary>
    ${card.supported_tasks?.length ? `<div>可承接的任务：${esc(card.supported_tasks.join("、"))}</div>` : ""}<ul>${[...card.speaking_style, ...card.boundaries]
      .map((x) => `<li>${esc(x)}</li>`).join("")}</ul></details>`;
  $("#c-label").placeholder = card.name;
  $("#c-style").value = card.voice_style?.instruction || "";
  const engines = state.engines;
  if (!engines.length) return;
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
  const option = (v) => `<option value="${esc(v.id)}" ${v.available ? "" : "disabled"}
    ${v.id === def ? "selected" : ""}>${esc(v.name)}${v.kind === "library" ? "（音色库）" : ""}${v.available ? "" : " · 未生成参考音频"}
    ${v.id === def ? " · 角色卡默认" : ""}</option>`;
  // 预设音色较多时按分组（普通话女声、方言……）显示
  const groups = [...new Set(e.voices.map((v) => v.group || ""))];
  $("#c-voice").innerHTML = groups.length > 1
    ? groups.map((g) => `<optgroup label="${esc(g || "其他")}">${e.voices.filter((v) => (v.group || "") === g).map(option).join("")}</optgroup>`).join("")
    : e.voices.map(option).join("");
  if ($("#c-voice").selectedOptions[0]?.disabled) {
    const first = e.voices.find((v) => v.available);
    if (first) $("#c-voice").value = first.id;
  }
  fillVoiceInfo();
  $("#c-preview-state").textContent = "";
}

function fillVoiceInfo() {
  const v = currentEngine()?.voices.find((x) => x.id === $("#c-voice").value);
  const cloneHint = currentEngine()?.id === "qwen_cloud_plus" && v?.kind === "library"
    ? "首次使用会将此音色的参考录音发给百炼复刻。" : "";
  $("#c-voice-info").textContent = v ? [v.description, cloneHint].filter(Boolean).join(" ") : "该引擎没有可用的音色";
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

async function openDialog(cardId = state.lastCard, scenarioId = state.lastScenario) {
  if (isAdvanced()) {
    try {
      if (state.engines.length) {
        const voices = await api.ttsVoices();
        for (const engine of state.engines) engine.voices = voices[engine.id] || [];
      } else {
        await loadSettings();
      }
    } catch (e) { toast(e.message, true); return; }
  }
  $("#c-card").replaceChildren(...state.roles.map(roleOption));
  if (cardId) $("#c-card").value = cardId;
  $("#c-scenario").replaceChildren(new Option("自由对话", ""),
    ...state.scenarios.map(scene => new Option(scene.title, scene.id, false, scene.id === scenarioId)));
  $("#c-label").value = "";
  $("#c-intro").value = "";
  $("#c-memory").value = "layered";
  $("#c-director").value = "llm";
  fillLlmSelects();
  $("#c-params").value = "";
  if (isAdvanced()) fillCardDependent();
  syncIntro();
  $("#create-dialog").showModal();
}

// 各环节模型：默认千问；没配置 GEMINI_API_KEY 时 Gemini 选项不可选
function fillLlmSelects() {
  const ready = !!state.health?.gemini?.configured;
  for (const sel of document.querySelectorAll("#c-llm select")) {
    sel.replaceChildren(new Option("千问（默认）", "qwen", true, true),
      Object.assign(new Option(ready ? `Gemini（${state.health.gemini.model}，用量有限）` : "Gemini（未配置 GEMINI_API_KEY）", "gemini"),
        { disabled: !ready }));
  }
}

function llmBinding() {
  return Object.fromEntries([...document.querySelectorAll("#c-llm select")].map((sel) => [sel.dataset.stage, sel.value]));
}

function roleOption(card) {
  const label = card.id.startsWith("custom_") ? `${card.name}（自定义）` : card.name;
  return new Option(label, card.id);
}

function syncCardSource() {
  const fromFile = $("#card-source").value === "file";
  $("#card-fields").hidden = $("#card-fields").disabled = fromFile;
  $("#card-upload").hidden = $("#card-upload").disabled = !fromFile;
  $("#card-error").textContent = "";
}

async function saveCard(event) {
  event.preventDefault();
  const form = event.currentTarget;
  const data = new FormData(form);
  const btn = $("#card-save");
  btn.disabled = $("#card-cancel").disabled = true;
  $("#card-error").textContent = "";
  try {
    let card;
    if ($("#card-source").value === "file") {
      card = await api.importRole(data.get("file"));
    } else {
      const field = (name) => data.get(name).trim();
      const lines = (name) => field(name).split(/\r?\n/).map((line) => line.trim()).filter(Boolean);
      if (!field("name") || !field("identity") || !field("persona")) {
        throw new Error("请填写角色名、身份和人设");
      }
      card = await api.createRole({
        name: field("name"), identity: field("identity"), persona: field("persona"), background: field("background"),
        speaking_style: lines("speaking_style"), boundaries: lines("boundaries"), supported_tasks: lines("supported_tasks"),
        sample_lines: lines("sample_lines"),
        voice_style: { instruction: field("voice_instruction") },
      });
    }
    state.roles.push(card);
    state.lastCard = card.id;
    $("#card-dialog").close();
    toast(`已保存「${card.name}」，创建角色实例时可选用。`);
  } catch (err) {
    $("#card-error").textContent = err.message;
  } finally {
    btn.disabled = $("#card-cancel").disabled = false;
  }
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
    const body = { card_id: $("#c-card").value, scenario_id: $("#c-scenario").value || null };
    if (isAdvanced()) {
      Object.assign(body, { label: $("#c-label").value.trim(), tts: ttsBinding(), llm: llmBinding(),
        memory_mode: $("#c-memory").value,
        intro: $("#c-memory").value === "layered" ? $("#c-intro").value.trim() : "" });
    }
    const inst = await api.createInstance(body);
    location.href = `chat.html?instance=${encodeURIComponent(inst.id)}`;
  } catch (err) {
    toast(`创建失败：${err.message}`, true);
    btn.disabled = false;
  }
}

function fillModelControls() {
  const h = state.health;
  $("#m-ser").checked = h.ser_provider === "emotion2vec";
  $("#m-rules").checked = h.input_rules;
  $("#m-guard").value = h.guard_provider;
  $("#m-source")?.toggleAttribute("hidden", h.model_controls?.source !== "ui");
}

function bindEvents() {
  $("#btn-models").addEventListener("click", async () => {
    try { await loadSettings(); } catch (e) { toast(e.message, true); return; }
    const dialog = $("#model-dialog");
    $("#m-message").textContent = "";
    fillModelControls();
    dialog.showModal();
    try { await refreshModelEngines(); } catch (e) { $("#m-message").textContent = e.message; }
  });
  $("#m-close").onclick = () => $("#model-dialog").close();
  $("#m-reset")?.addEventListener("click", async () => {
    $("#m-reset").disabled = true;
    $("#m-message").textContent = "正在恢复 .env 中的设置……";
    try {
      state.health = await api.resetModelControls();
      fillModelControls();
      renderStatus();
      $("#m-message").textContent = "已恢复为 .env 设置。";
    } catch (e) { $("#m-message").textContent = e.message; }
    finally { $("#m-reset").disabled = false; }
  });
  $("#model-form").onsubmit = async (event) => {
    event.preventDefault();
    $("#m-save").disabled = true;
    $("#m-message").textContent = "正在应用设置，首次加载本地模型可能需要一些时间……";
    try {
      state.health = await api.setModelControls({ser_provider: $("#m-ser").checked ? "emotion2vec" : "none",
        input_rules: $("#m-rules").checked, guard_provider: $("#m-guard").value});
      renderStatus();
      $("#model-dialog").close();
      toast("模型与规则已保存");
    } catch (e) { $("#m-message").textContent = e.message; }
    finally { $("#m-save").disabled = false; }
  };
  $("#m-engines").onclick = async (event) => {
    const btn = event.target.closest("button[data-engine]");
    if (!btn) return;
    $("#m-engines").querySelectorAll("button").forEach(b => b.disabled = true);
    $("#m-message").textContent = "正在切换引擎……";
    try {
      await (btn.dataset.running === "true" ? api.ttsStop : api.ttsStart)(btn.dataset.engine);
      $("#m-message").textContent = "";
    } catch (e) { $("#m-message").textContent = e.message; }
    finally { try { await refreshModelEngines(); } catch (e) { $("#m-message").textContent = e.message; } }
  };
  $("#btn-new").addEventListener("click", () => openDialog());
  bindStudio();
  $("#btn-new-card").addEventListener("click", () => {
    $("#card-form").reset();
    syncCardSource();
    $("#card-dialog").showModal();
  });
  $("#card-source").addEventListener("change", syncCardSource);
  $("#card-cancel").addEventListener("click", () => $("#card-dialog").close());
  $("#card-dialog").addEventListener("cancel", (e) => { if ($("#card-save").disabled) e.preventDefault(); });
  $("#card-form").addEventListener("submit", saveCard);
  $("#c-cancel").addEventListener("click", () => $("#create-dialog").close());
  $("#c-card").addEventListener("change", fillCardDependent);
  $("#c-engine").addEventListener("change", fillEngineDependent);
  $("#c-voice").addEventListener("change", fillVoiceInfo);
  $("#c-memory").addEventListener("change", syncIntro);
  $("#c-preview").addEventListener("click", preview);
  $("#create-form").addEventListener("submit", create);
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

function bindStudio() {
  const history = [];
  $("#btn-new-scenario").onclick = () => {
    $("#scenario-form").reset();
    $("#scenario-error").textContent = "";
    $("#scenario-dialog").showModal();
  };
  $("#scenario-cancel").onclick = () => $("#scenario-dialog").close();
  $("#scenario-form").onsubmit = async (event) => {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    const get = key => fields.get(key).trim();
    $("#scenario-save").disabled = true;
    $("#scenario-error").textContent = "";
    try {
      const turns = get("turns").split(/\r?\n/).map(line => line.trim()).filter(Boolean).map(user => ({user}));
      const scene = await api.createScenario({title:get("title"),
        background:get("background"), goal:get("goal"), category:get("category"), turns});
      state.scenarios.push(scene);
      state.lastScenario = scene.id;
      $("#scenario-dialog").close();
      toast(`已保存情境「${scene.title}」。`);
    } catch (e) { $("#scenario-error").textContent = e.message; }
    finally { $("#scenario-save").disabled = false; }
  };
  $("#studio-dismiss").onclick = () => {
    $("#studio-chat").replaceChildren();
    $("#studio-dismiss").hidden = true;
    $("#studio-prompt").focus();
  };
  function bubble(text, user = false) {
    const item = document.createElement("article");
    if (user) item.className = "user";
    item.textContent = text;
    $("#studio-chat").append(item);
    return item;
  }
  $("#studio-form").onsubmit = async (event) => {
    event.preventDefault();
    const prompt = $("#studio-prompt").value.trim();
    if (!prompt || $("#studio-send").disabled) return;
    const kind = $("#studio-kind").value;
    $("#studio-send").disabled = true;
    $("#studio-prompt").value = "";
    $("#studio-chat").replaceChildren();
    $("#studio-dismiss").hidden = true;
    bubble(prompt, true);
    const reply = bubble("千问正在创作……");
    try {
      const {role, scenario} = await api.generateMaterial({kind, prompt, history});
      const summary = [];
      if (role) {
        state.roles.push(role);
        state.lastCard = role.id;
        summary.push(`已导入角色卡「${role.name}」\n${role.identity}\n${role.persona}`);
      }
      if (scenario) {
        state.scenarios.push(scenario);
        state.lastScenario = scenario.id;
        const turns = scenario.turns.length ? scenario.turns : scenario.episodes.flatMap(e => e.turns);
        summary.push([`已导入情境「${scenario.title}」`, scenario.background, scenario.goal,
          ...turns.map((t,i) => `${i+1}. ${t.user}`)].filter(Boolean).join("\n"));
      }
      const text = summary.join("\n\n");
      reply.textContent = text;
      const use = document.createElement("button");
      use.type = "button";
      use.className = "btn sm";
      use.textContent = "用于新实例";
      use.onclick = () => openDialog(role?.id, scenario?.id);
      reply.append(document.createElement("br"), use);
      history.push({role:"user",content:prompt}, {role:"assistant",content:text.slice(0,4800)});
      if (history.length > 8) history.splice(0, 2);
    } catch (e) {
      reply.textContent = `生成失败：${e.message}`;
      if (!$("#studio-prompt").value) $("#studio-prompt").value = prompt;
    } finally {
      $("#studio-send").disabled = false;
      $("#studio-dismiss").hidden = false;
      $("#studio-chat").scrollTop = $("#studio-chat").scrollHeight;
    }
  };
}

async function refreshModelEngines() {
  state.engines = await api.ttsEngines();
  const workers = new Map();
  for (const engine of state.engines) {
    if (engine.worker && !workers.has(engine.worker)) workers.set(engine.worker, engine);
  }
  $("#m-engines-help").textContent = [...workers.values()].some(e => e.managed)
    ? "带加载按钮的引擎会在首次使用时启动，也可以在这里手动管理。"
    : workers.size ? "本地引擎由服务器管理，当前状态如下。" : "当前未配置本地引擎。";
  $("#m-engines").innerHTML = [...workers.values()].map(e => `<div class="btn-row">
    <span>${esc(e.name.split(" · ")[0])} · ${esc(ENGINE_STATUS_ZH[e.status] || e.status)}</span>
    ${e.managed ? `<button class="btn sm" type="button" data-engine="${esc(e.id)}" data-running="${e.status === "running"}">
      ${e.status === "running" ? "释放" : "加载"}</button>` : '<span class="small muted">服务器管理</span>'}</div>`).join("");
  renderStatus();
}

init();

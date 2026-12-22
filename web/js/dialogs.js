// “+”菜单和设置菜单里的对话框：发起新对话（创建角色实例）、新建角色卡、新建情境、千问生成素材、模型与规则
import { isAdvanced } from "./view-mode.js";
import { api } from "./api.js";
import { catalog } from "./catalog.js";
import { ENGINE_STATUS_ZH, capsText, esc, toast } from "./common.js";

const $ = (s) => document.querySelector(s);
const player = new Audio();
let hooks = { onCreated() {}, onHealth() {} };

export function initDialogs(h) {
  hooks = { ...hooks, ...h };
  bindCreate();
  bindCard();
  bindScenario();
  bindStudio();
  bindModels();
}

// ------------------------------------------------------------ 发起新对话
function slider(id, label, min, max, val, step = 1) {
  return `<div class="slider-row"><span class="small">${label}</span>
    <input type="range" id="${id}" min="${min}" max="${max}" step="${step}" value="${val}"><span class="small">${val}</span></div>`;
}

function currentCard() {
  return catalog.roles.find((r) => r.id === $("#c-card").value);
}

function currentEngine() {
  return catalog.engines.find((e) => e.id === $("#c-engine").value);
}

function fillCardDependent() {
  const card = currentCard();
  if (!card) return;
  $("#c-card-preview").innerHTML = `<div class="identity">${esc(card.identity)}</div><div class="persona">${esc(card.persona)}</div>
    <details data-advanced><summary class="muted">说话风格与边界</summary>
    ${card.supported_tasks?.length ? `<div>可承接的任务：${esc(card.supported_tasks.join("、"))}</div>` : ""}<ul>${[...card.speaking_style, ...card.boundaries]
      .map((x) => `<li>${esc(x)}</li>`).join("")}</ul></details>`;
  $("#c-label").placeholder = card.name;
  $("#c-style").value = card.voice_style?.instruction || "";
  const engines = catalog.engines;
  if (!engines.length) {
    $("#c-engine").innerHTML = `<option value="">没有可用的语音引擎</option>`;
    return;
  }
  const keep = $("#c-engine").value;
  const preferred = engines.find((e) => e.id === keep) || engines.find((e) => e.id === catalog.health?.tts.default_engine) || engines[0];
  $("#c-engine").innerHTML = engines.map((e) => `<option value="${esc(e.id)}" ${e === preferred ? "selected" : ""}>
    ${esc(e.name)}${e.status === "running" ? "" : `（${esc(ENGINE_STATUS_ZH[e.status] || e.status)}）`}</option>`).join("");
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
    ${v.id === def ? " · 角色默认" : ""}</option>`;
  // 预设音色较多时按分组（普通话女声、方言……）显示
  const voices = e.voices || [];
  const groups = [...new Set(voices.map((v) => v.group || ""))];
  $("#c-voice").innerHTML = groups.length > 1
    ? groups.map((g) => `<optgroup label="${esc(g || "其他")}">${voices.filter((v) => (v.group || "") === g).map(option).join("")}</optgroup>`).join("")
    : voices.map(option).join("");
  if ($("#c-voice").selectedOptions[0]?.disabled) {
    const first = voices.find((v) => v.available);
    if (first) $("#c-voice").value = first.id;
  }
  fillVoiceInfo();
  $("#c-preview-state").textContent = "";
}

function fillVoiceInfo() {
  const v = currentEngine()?.voices?.find((x) => x.id === $("#c-voice").value);
  const cloneHint = currentEngine()?.id === "qwen_cloud_plus" && v?.kind === "library"
    ? "首次使用会将此音色的参考录音发给百炼复刻。" : "";
  $("#c-voice-info").textContent = v ? [v.description, cloneHint].filter(Boolean).join(" ") : "该引擎没有可用的音色";
}

function ttsBinding() {
  let params = {};
  const raw = $("#c-params").value.trim();
  if (raw && isAdvanced()) {
    try { params = JSON.parse(raw); } catch { throw new Error("高级参数不是合法的 JSON"); }
  }
  return {
    engine: $("#c-engine").value, voice_id: $("#c-voice").value, base_style: $("#c-style").value.trim(),
    base_speed: Number($("#c-speed")?.value ?? 1), volume_db: Number($("#c-volume")?.value ?? 0),
    director: isAdvanced() ? $("#c-director").value : "llm", engine_params: params,
  };
}

// 各环节模型：默认千问；没配置 GEMINI_API_KEY 时 Gemini 选项不可选
function fillLlmSelects() {
  const ready = !!catalog.health?.gemini?.configured;
  for (const sel of document.querySelectorAll("#c-llm select")) {
    sel.replaceChildren(new Option("千问（默认）", "qwen", true, true),
      Object.assign(new Option(ready ? `Gemini（${catalog.health.gemini.model}，用量有限）` : "Gemini（未配置 GEMINI_API_KEY）", "gemini"),
        { disabled: !ready }));
  }
}

function llmBinding() {
  if (!isAdvanced()) return Object.fromEntries([...document.querySelectorAll("#c-llm select")].map((sel) => [sel.dataset.stage, "qwen"]));
  return Object.fromEntries([...document.querySelectorAll("#c-llm select")].map((sel) => [sel.dataset.stage, sel.value]));
}

function roleOption(card) {
  const label = card.id.startsWith("custom_") ? `${card.name}（自定义）` : card.name;
  return new Option(`${label} · ${card.identity}`.slice(0, 60), card.id);
}

function syncIntro() {
  $("#c-intro-row").classList.toggle("hidden", isAdvanced() && $("#c-memory").value === "window");
}

export async function openCreate(cardId = catalog.lastCard, scenarioId = catalog.lastScenario) {
  try {
    await Promise.all([catalog.loadBase(), catalog.loadSettings()]);
    const voices = await api.ttsVoices();
    for (const engine of catalog.engines) engine.voices = voices[engine.id] || [];
  } catch (e) {
    toast(`加载失败：${e.message}`, true);
    return;
  }
  if (!catalog.roles.length) {
    toast("还没有角色卡，请先新建一张。");
    return;
  }
  $("#c-card").replaceChildren(...catalog.roles.map(roleOption));
  if (cardId && catalog.roles.some((r) => r.id === cardId)) $("#c-card").value = cardId;
  $("#c-scenario").replaceChildren(new Option("自由对话", ""),
    ...catalog.scenarios.map((scene) => new Option(scene.title, scene.id, false, scene.id === scenarioId)));
  $("#c-label").value = "";
  $("#c-intro").value = "";
  $("#c-memory").value = "layered";
  $("#c-director").value = "llm";
  $("#c-params").value = "";
  $("#c-submit").disabled = false;
  fillLlmSelects();
  fillCardDependent();
  syncIntro();
  $("#create-dialog").showModal();
}

async function preview() {
  const st = $("#c-preview-state");
  const e = currentEngine();
  st.textContent = e && e.status !== "running" ? "正在准备声音，第一次可能要几十秒……" : "合成中……";
  try {
    const res = await api.ttsPreview({ card_id: $("#c-card").value, tts: ttsBinding() });
    const r = res.render || {};
    st.textContent = isAdvanced()
      ? (r.cached ? "（缓存）" : `RTF ${r.rtf ?? "—"}${r.dropped?.length ? ` · 该引擎不支持：${r.dropped.join("、")}` : ""}`)
      : "";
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
    const layered = !isAdvanced() || $("#c-memory").value === "layered";
    const body = {
      card_id: $("#c-card").value, scenario_id: $("#c-scenario").value || null,
      label: $("#c-label").value.trim(), tts: ttsBinding(), llm: llmBinding(),
      memory_mode: layered ? "layered" : "window", intro: layered ? $("#c-intro").value.trim() : "",
    };
    const inst = await api.createInstance(body);
    player.pause();
    $("#create-dialog").close();
    hooks.onCreated(inst);
  } catch (err) {
    toast(`创建失败：${err.message}`, true);
    btn.disabled = false;
  }
}

function bindCreate() {
  $("#c-cancel").addEventListener("click", () => { player.pause(); $("#create-dialog").close(); });
  $("#c-card").addEventListener("change", fillCardDependent);
  $("#c-engine").addEventListener("change", fillEngineDependent);
  $("#c-voice").addEventListener("change", fillVoiceInfo);
  $("#c-memory").addEventListener("change", syncIntro);
  $("#c-preview").addEventListener("click", preview);
  $("#create-form").addEventListener("submit", create);
}

// ------------------------------------------------------------ 新建角色卡
function syncCardSource() {
  const fromFile = $("#card-source").value === "file";
  $("#card-fields").hidden = $("#card-fields").disabled = fromFile;
  $("#card-upload").hidden = $("#card-upload").disabled = !fromFile;
  $("#card-error").textContent = "";
}

export function openCard() {
  $("#card-form").reset();
  syncCardSource();
  $("#card-dialog").showModal();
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
    await catalog.loadBase().catch(() => {});
    catalog.roles.push(card);
    catalog.lastCard = card.id;
    $("#card-dialog").close();
    toast(`已保存角色「${card.name}」`);
    openCreate(card.id);
  } catch (err) {
    $("#card-error").textContent = err.message;
  } finally {
    btn.disabled = $("#card-cancel").disabled = false;
  }
}

function bindCard() {
  $("#card-source").addEventListener("change", syncCardSource);
  $("#card-cancel").addEventListener("click", () => $("#card-dialog").close());
  $("#card-dialog").addEventListener("cancel", (e) => { if ($("#card-save").disabled) e.preventDefault(); });
  $("#card-form").addEventListener("submit", saveCard);
}

// ------------------------------------------------------------ 新建情境
export function openScenario() {
  $("#scenario-form").reset();
  $("#scenario-error").textContent = "";
  $("#scenario-dialog").showModal();
}

function bindScenario() {
  $("#scenario-cancel").onclick = () => $("#scenario-dialog").close();
  $("#scenario-form").onsubmit = async (event) => {
    event.preventDefault();
    const fields = new FormData(event.currentTarget);
    const get = (key) => fields.get(key).trim();
    $("#scenario-save").disabled = true;
    $("#scenario-error").textContent = "";
    try {
      const turns = get("turns").split(/\r?\n/).map((line) => line.trim()).filter(Boolean).map((user) => ({ user }));
      const scene = await api.createScenario({ title: get("title"),
        background: get("background"), goal: get("goal"), category: get("category"), turns });
      await catalog.loadBase().catch(() => {});
      catalog.scenarios.push(scene);
      catalog.lastScenario = scene.id;
      $("#scenario-dialog").close();
      toast(`已保存情境「${scene.title}」，发起新对话时可以选用`);
    } catch (e) { $("#scenario-error").textContent = e.message; }
    finally { $("#scenario-save").disabled = false; }
  };
}

// ------------------------------------------------------------ 千问生成素材
export function openStudio() {
  $("#studio-dialog").showModal();
  $("#studio-prompt").focus();
}

function bindStudio() {
  const history = [];
  $("#studio-close").onclick = () => $("#studio-dialog").close();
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
    bubble(prompt, true);
    const reply = bubble("千问正在创作……");
    try {
      const { role, scenario } = await api.generateMaterial({ kind, prompt, history });
      await catalog.loadBase().catch(() => {});
      const summary = [];
      if (role) {
        catalog.roles.push(role);
        catalog.lastCard = role.id;
        summary.push(`已导入角色卡「${role.name}」\n${role.identity}\n${role.persona}`);
      }
      if (scenario) {
        catalog.scenarios.push(scenario);
        catalog.lastScenario = scenario.id;
        const turns = scenario.turns.length ? scenario.turns : scenario.episodes.flatMap((e) => e.turns);
        summary.push([`已导入情境「${scenario.title}」`, scenario.background, scenario.goal,
          ...turns.map((t, i) => `${i + 1}. ${t.user}`)].filter(Boolean).join("\n"));
      }
      const text = summary.join("\n\n");
      reply.textContent = text;
      const use = document.createElement("button");
      use.type = "button";
      use.className = "btn sm primary";
      use.textContent = "用于新对话";
      use.onclick = () => { $("#studio-dialog").close(); openCreate(role?.id, scenario?.id); };
      reply.append(document.createElement("br"), use);
      history.push({ role: "user", content: prompt }, { role: "assistant", content: text.slice(0, 4800) });
      if (history.length > 8) history.splice(0, 2);
    } catch (e) {
      reply.textContent = `生成失败：${e.message}`;
      if (!$("#studio-prompt").value) $("#studio-prompt").value = prompt;
    } finally {
      $("#studio-send").disabled = false;
      $("#studio-chat").scrollTop = $("#studio-chat").scrollHeight;
    }
  };
}

// ------------------------------------------------------------ 模型与规则（开发者模式）
function fillModelControls() {
  const h = catalog.health;
  $("#m-ser").checked = h.ser_provider === "emotion2vec";
  $("#m-rules").checked = h.input_rules;
  $("#m-guard").value = h.guard_provider;
  $("#m-source")?.toggleAttribute("hidden", h.model_controls?.source !== "ui");
}

async function refreshModelEngines() {
  catalog.engines = await api.ttsEngines();
  const workers = new Map();
  for (const engine of catalog.engines) {
    if (engine.worker && !workers.has(engine.worker)) workers.set(engine.worker, engine);
  }
  $("#m-engines-help").textContent = [...workers.values()].some((e) => e.managed)
    ? "带加载按钮的引擎会在首次使用时启动，也可以在这里手动管理。"
    : workers.size ? "本地引擎由服务器管理，当前状态如下。" : "当前未配置本地引擎。";
  $("#m-engines").innerHTML = [...workers.values()].map((e) => `<div class="btn-row">
    <span>${esc(e.name.split(" · ")[0])} · ${esc(ENGINE_STATUS_ZH[e.status] || e.status)}</span>
    ${e.managed ? `<button class="btn sm" type="button" data-engine="${esc(e.id)}" data-running="${e.status === "running"}">
      ${e.status === "running" ? "释放" : "加载"}</button>` : '<span class="small muted">服务器管理</span>'}</div>`).join("");
  hooks.onHealth();
}

export async function openModels() {
  try { await catalog.loadSettings(); } catch (e) { toast(e.message, true); return; }
  $("#m-message").textContent = "";
  fillModelControls();
  $("#model-dialog").showModal();
  try { await refreshModelEngines(); } catch (e) { $("#m-message").textContent = e.message; }
}

function bindModels() {
  $("#m-close").onclick = () => $("#model-dialog").close();
  $("#m-reset")?.addEventListener("click", async () => {
    $("#m-reset").disabled = true;
    $("#m-message").textContent = "正在恢复 .env 中的设置……";
    try {
      catalog.health = await api.resetModelControls();
      fillModelControls();
      hooks.onHealth();
      $("#m-message").textContent = "已恢复为 .env 设置。";
    } catch (e) { $("#m-message").textContent = e.message; }
    finally { $("#m-reset").disabled = false; }
  });
  $("#model-form").onsubmit = async (event) => {
    event.preventDefault();
    $("#m-save").disabled = true;
    $("#m-message").textContent = "正在应用设置，首次加载本地模型可能需要一些时间……";
    try {
      catalog.health = await api.setModelControls({ ser_provider: $("#m-ser").checked ? "emotion2vec" : "none",
        input_rules: $("#m-rules").checked, guard_provider: $("#m-guard").value });
      hooks.onHealth();
      $("#model-dialog").close();
      toast("模型与规则已保存");
    } catch (e) { $("#m-message").textContent = e.message; }
    finally { $("#m-save").disabled = false; }
  };
  $("#m-engines").onclick = async (event) => {
    const btn = event.target.closest("button[data-engine]");
    if (!btn) return;
    $("#m-engines").querySelectorAll("button").forEach((b) => { b.disabled = true; });
    $("#m-message").textContent = "正在切换引擎……";
    try {
      await (btn.dataset.running === "true" ? api.ttsStop : api.ttsStart)(btn.dataset.engine);
      $("#m-message").textContent = "";
    } catch (e) { $("#m-message").textContent = e.message; }
    finally { try { await refreshModelEngines(); } catch (e) { $("#m-message").textContent = e.message; } }
  };
}

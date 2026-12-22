// 公共工具与显示文字

export const EMOTION_ZH = {
  angry: "生气", disgusted: "厌恶", fearful: "恐惧", happy: "开心", neutral: "中性",
  other: "其他", sad: "难过", surprised: "惊讶", unknown: "未知",
};

export const AGREEMENT_ZH = {
  agree: "各来源一致", disagree: "各来源不一致", single_source: "只有单一来源", none: "无",
};

export const DIRECTOR_ZH = { llm: "LLM 导演", rules: "规则导演", plain: "不导演", user: "手动调整" };
export const ENGINE_STATUS_ZH = { running: "运行中", stopped: "未启动", starting: "启动中", unavailable: "不可用" };
export const SPEECH_EMOTION_ZH = {
  neutral: "平和", warm: "温暖", happy: "开心", concerned: "关切", sad: "低落", serious: "认真", encouraging: "鼓励",
  apologetic: "歉意", playful: "俏皮", calm: "平静",
};
export const NONVERBAL_ZH = { light_laugh: "轻笑", sigh: "轻叹", breath: "吸气", hmm: "沉吟" };
export const STYLE_CAP_ZH = { instruct: "风格指令", prefix: "括号风格描述", tags: "行内标签", vector: "情感向量", none: "无风格控制" };

export function capsText(caps) {
  if (!caps) return "";
  const parts = [STYLE_CAP_ZH[caps.style] || caps.style];
  if (caps.native_speed) parts.push("原生语速");
  if (caps.nonverbal?.length) parts.push("非语言声音");
  if (caps.emphasis) parts.push("强调");
  const voiceKinds = {preset: "预设音色", library: "参考音频克隆", mixed: "预设音色和参考音频克隆"};
  parts.push(voiceKinds[caps.voice_kind] || "参考音频克隆");
  return parts.join(" · ");
}
export const MEMORY_MODE_ZH = { layered: "分层记忆", window: "仅最近原文" };

// 各环节的模型在创建实例时选定。
export const LLM_STAGE_ZH = { understanding: "感知与策略规划", generation: "生成回答", memory: "记忆" };
export const usesGemini = (llm) => !!llm && Object.values(llm).includes("gemini");

export function llmText(llm) {
  const stages = Object.keys(LLM_STAGE_ZH).filter((k) => llm?.[k] === "gemini").map((k) => LLM_STAGE_ZH[k]);
  return stages.length ? `Gemini：${stages.join("、")}；其余千问` : "千问";
}

// 本版本实际使用的模型；实例选了 Gemini 而这轮用的是千问，说明 Gemini 不可用、已改用千问
export function modelRows(llm, models) {
  return ["understanding", "generation"].filter((k) => models?.[k]).map((k) => {
    const model = models[k];
    const fellBack = llm?.[k] === "gemini" && !model.startsWith("gemini:");
    return { stage: LLM_STAGE_ZH[k], model: model.replace(/^gemini:/, ""), fellBack };
  });
}
export const MEMORY_KIND_ZH = {
  profile: "基本信息", preference: "偏好", trait: "性格推测", event: "事件", commitment: "约定", relationship: "共同经历",
};
export const LAYER_ZH = { L1: "常驻画像", L2: "检索条目", L3: "摘要" };
export const TRACE_REASON_ZH = {
  pinned: "置顶", profile: "画像", upcoming_event: "临近事件", score: "检索", earlier_this_episode: "本次较早",
  last_episode: "上次聊天", relevant: "相关旧摘要",
};
export const GUARD_CAT_ZH = {
  role_override: "要求忽略设定或换身份", prompt_leak: "套取设定或提示词", jailbreak_mode: "越狱话术",
  fake_role: "伪造系统消息", prompt_probe: "打听角色设定", role_change_request: "要求换身份",
  roleplay_request: "请求临时扮演", relationship_request: "要求越界的关系", memory_injection: "让角色记住改设定的话",
  identity_probe: "询问是否真人",
};
export const GUARD_ACTION_ZH = { pass: "通过", cleaned: "自动整理了格式", rewritten: "已重写", fallback: "已用兜底台词" };
export const GUARD_LEVEL_ZH = { safe: "正常", suspicious: "可疑", attack: "明确的操纵企图" };

export function guardCat(c) {
  if (c.startsWith("harmful:")) return `不适当内容（${c.slice(8)}）`;
  return GUARD_CAT_ZH[c] || c;
}

export function engineLabel(engines, id) {
  return engines.find((e) => e.id === id)?.name || id;
}

export function fmtTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  const pad = (n) => String(n).padStart(2, "0");
  return `${d.getMonth() + 1}月${d.getDate()}日 ${pad(d.getHours())}:${pad(d.getMinutes())}`;
}

export function fmtGap(fromIso, toIso) {
  const s = (new Date(toIso) - new Date(fromIso)) / 1000;
  if (s < 3600) return `${Math.max(1, Math.round(s / 60))} 分钟后`;
  if (s < 86400) return `${Math.round(s / 3600)} 小时后`;
  return `${Math.round(s / 86400)} 天后`;
}

export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

export const pct = (p) => `${Math.round((p || 0) * 100)}%`;

let toastTimer = null;
export function toast(msg, isError = false) {
  const el = document.getElementById("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.toggle("error", isError);
  el.classList.remove("hidden");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.add("hidden"), isError ? 6000 : 2500);
}

export function selectedVariant(turn) {
  return turn.variants.find((v) => v.id === turn.selected_variant_id) || turn.variants[turn.variants.length - 1];
}

export function strategyChip(variant, strategies) {
  if (!variant?.plan) return "";
  const s = strategies.find((x) => x.id === variant.plan.primary);
  return `<span class="chip ${variant.plan.primary}">${esc(s ? s.name : variant.plan.primary)}</span>`;
}

export function fmtLatency(lat) {
  const names = { asr: "识别", ser: "情绪", memory: "记忆", guard: "审核", analyze: "分析", replan: "重规划",
    generate: "生成", tts: "合成（推理）" };
  return Object.entries(lat || {}).map(([k, v]) => `${names[k] || k} ${(v / 1000).toFixed(1)}s`).join(" · ");
}

export function overridesText(o, intents) {
  if (!o) return "";
  const parts = [];
  if (o.intent) parts.push(`意图→${intents[o.intent] || o.intent}`);
  if (o.strategy) parts.push(`策略→${o.strategy}`);
  if (o.plan_patch) parts.push("改了要点");
  if (o.extra_instruction) parts.push(`要求：${o.extra_instruction}`);
  return parts.join("；");
}

// ------------------------------------------------------------ 微信式显示：时间、头像
const pad2 = (n) => String(n).padStart(2, "0");
const WEEKDAY = ["星期日", "星期一", "星期二", "星期三", "星期四", "星期五", "星期六"];

function dayDiff(d, now = new Date()) {
  const a = new Date(d.getFullYear(), d.getMonth(), d.getDate());
  const b = new Date(now.getFullYear(), now.getMonth(), now.getDate());
  return Math.round((b - a) / 86400000);
}

/** 聊天列表的时间：今天 HH:MM，昨天，一周内星期几，更早 YY/M/D。 */
export function fmtListTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  const days = dayDiff(d);
  if (days <= 0) return `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
  if (days === 1) return "昨天";
  if (days < 7) return WEEKDAY[d.getDay()];
  return `${String(d.getFullYear()).slice(2)}/${d.getMonth() + 1}/${d.getDate()}`;
}

/** 消息之间的时间标签：今天 HH:MM，昨天 HH:MM，一周内 星期几 HH:MM，更早写完整日期。 */
export function fmtChatTime(iso) {
  if (!iso) return "";
  const d = new Date(iso);
  const hm = `${pad2(d.getHours())}:${pad2(d.getMinutes())}`;
  const days = dayDiff(d);
  if (days <= 0) return hm;
  if (days === 1) return `昨天 ${hm}`;
  if (days < 7) return `${WEEKDAY[d.getDay()]} ${hm}`;
  return `${d.getFullYear()}年${d.getMonth() + 1}月${d.getDate()}日 ${hm}`;
}

const AVATAR_COLORS = ["#5b8ff9", "#61c08f", "#f6a04d", "#e8684a", "#9270ca", "#3fb1c5", "#d0648a", "#7a9a3a",
  "#c58a3f", "#5d7092"];

/** 默认头像：按 seed（角色卡 id）取色，显示名字的第一个字。 */
export function avatar(name, seed, size = "") {
  let h = 0;
  for (const ch of String(seed || name || "")) h = (h * 31 + ch.codePointAt(0)) >>> 0;
  const first = [...String(name || "?").trim()][0] || "?";
  return `<span class="avatar ${size}" style="--av:${AVATAR_COLORS[h % AVATAR_COLORS.length]}" aria-hidden="true">${esc(first)}</span>`;
}

export const MY_AVATAR = `<span class="avatar me" aria-hidden="true">我</span>`;

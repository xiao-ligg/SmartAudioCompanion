// 盲听评测：样本按评分人打乱顺序，按五项打分并选出每句最好的一个；评完可以揭晓引擎与客观指标
import { api } from "./api.js";
import { DIRECTOR_ZH, esc, toast } from "./common.js";

const $ = (s) => document.querySelector(s);
const DIMS = [["naturalness", "自然度"], ["appropriateness", "情绪适切"], ["restraint", "不夸张"],
  ["character_fit", "角色贴合"], ["clarity", "清晰度"]];
const state = { comparisons: [], data: null, done: new Set() };

async function init() {
  try {
    state.comparisons = await api.comparisons();
  } catch (e) {
    toast(e.message, true);
    return;
  }
  const params = new URLSearchParams(location.search);
  $("#cmp-select").innerHTML = state.comparisons.length
    ? state.comparisons.map((c) => `<option value="${esc(c.id)}">${esc(c.name)}（${c.n_samples} 个样本，${c.n_ratings} 条评分）</option>`).join("")
    : `<option value="">还没有比较：先运行 scripts/tts_compare.py</option>`;
  if (params.get("c")) $("#cmp-select").value = params.get("c");
  $("#rater").value = localStorage.getItem("eqrole.rater") || "";
  $("#btn-load").addEventListener("click", load);
  $("#reveal").addEventListener("change", load);
  $("#listen-items").addEventListener("click", onClick);
}

async function load() {
  const id = $("#cmp-select").value;
  const rater = $("#rater").value.trim();
  if (!id) return;
  if (!rater) return toast("请先填写评分人");
  localStorage.setItem("eqrole.rater", rater);
  try {
    state.data = await api.comparison(id, { reveal: $("#reveal").checked, rater });
  } catch (e) {
    return toast(e.message, true);
  }
  render();
}

function sampleBox(s, itemIdx) {
  const dims = DIMS.map(([k, n]) => `<label>${n} <select data-dim="${k}"><option value="">-</option>
    ${[1, 2, 3, 4, 5].map((i) => `<option>${i}</option>`).join("")}</select></label>`).join("");
  const reveal = s.engine ? `<div class="small muted">${esc(s.engine)} · ${esc(s.voice_id)} · ${esc(DIRECTOR_ZH[s.director] || s.director)}
      ${s.metrics ? ` · RTF ${s.metrics.rtf ?? "—"}${s.metrics.cer !== undefined ? ` · 字错误率 ${(s.metrics.cer * 100).toFixed(1)}%` : ""}
      · ${s.metrics.duration_s ?? "—"}s` : ""}</div>` : "";
  return `<div class="listen-sample ${state.done.has(s.id) ? "done" : ""}" data-sample="${esc(s.id)}">
    <h5>样本 ${esc(s.label)}</h5>${reveal}
    <audio controls preload="none" src="${esc(s.audio_url)}"></audio>
    <div class="listen-dims">${dims}</div>
    <label class="check small"><input type="radio" name="best-${itemIdx}" value="${esc(s.id)}"> 这句里最好的</label>
  </div>`;
}

function render() {
  const d = state.data;
  if (!d.items.length) {
    $("#listen-items").innerHTML = `<p class="muted">这个比较没有可播放的样本。</p>`;
    return;
  }
  $("#listen-items").innerHTML = d.items.map((it) => `<div class="listen-item" data-item="${it.item_idx}">
      <div class="listen-text">${it.item_idx + 1}. ${esc(it.text)}</div>
      <div class="listen-samples">${it.samples.map((s) => sampleBox(s, it.item_idx)).join("")}</div>
      <div class="btn-row"><input placeholder="备注（可选）" data-notes>
        <button class="btn sm primary" data-save="${it.item_idx}">保存这句的评分</button></div>
    </div>`).join("");
}

async function onClick(e) {
  const btn = e.target.closest("[data-save]");
  if (!btn) return;
  const box = btn.closest(".listen-item");
  const rater = $("#rater").value.trim();
  const best = box.querySelector("input[type=radio]:checked")?.value;
  const notes = box.querySelector("[data-notes]").value.trim();
  const jobs = [];
  for (const el of box.querySelectorAll("[data-sample]")) {
    const scores = {};
    el.querySelectorAll("[data-dim]").forEach((sel) => { if (sel.value) scores[sel.dataset.dim] = Number(sel.value); });
    if (!Object.keys(scores).length) continue;
    jobs.push(api.listenRate(el.dataset.sample, { rater, scores, best: el.dataset.sample === best, notes })
      .then(() => { state.done.add(el.dataset.sample); el.classList.add("done"); }));
  }
  if (!jobs.length) return toast("请至少给一个样本打分");
  try {
    await Promise.all(jobs);
    toast(`已保存 ${jobs.length} 个样本的评分`);
  } catch (err) {
    toast(err.message, true);
  }
}

init();

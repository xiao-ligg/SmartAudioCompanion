// 记忆面板：分层展示角色实例的记忆，用户可以编辑、置顶、删除、恢复，查看变更日志（记忆对用户透明）
import { api } from "./api.js";
import { MEMORY_KIND_ZH, esc, fmtTime, toast } from "./common.js";

const OP_ZH = {
  add: "新增", supersede: "更正", reinforce: "印证", forget: "按要求忘记", rejected: "拒绝写入", archive: "归档",
  edit: "编辑", delete: "删除", restore: "恢复", summary: "摘要",
};
const ACTOR_ZH = { extractor: "逐轮抽取", reflection: "反思", summarizer: "段摘要", user: "你", decay: "衰减" };
const KIND_ORDER = ["profile", "preference", "trait", "event", "commitment", "relationship"];

export class MemoryPanel {
  constructor(el, instance) {
    this.el = el;
    this.instance = instance;
    this.visible = false;
    this.data = null;
    this.log = [];
    this.editing = null;
    this.timer = null;
    el.addEventListener("click", (e) => this.onClick(e));
    el.addEventListener("submit", (e) => this.onSubmit(e));
  }

  /** 新的一轮之后：记忆在后台整理，稍等再刷新。 */
  refreshSoon() {
    if (!this.visible) return;
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.refresh(), 2500);
  }

  async refresh() {
    if (!this.visible) return;
    if (this.instance.memory_mode === "window") {
      this.el.innerHTML = `<p class="muted small">这个实例使用“仅最近原文”记忆模式，只使用最近的对话记录。</p>`;
      return;
    }
    try {
      [this.data, this.log] = await Promise.all([api.memory(this.instance.id), api.memoryLog(this.instance.id)]);
    } catch (e) {
      toast(`记忆加载失败：${e.message}`, true);
      return;
    }
    this.render();
  }

  itemRow(m, { restorable = false } = {}) {
    const tags = [];
    if (m.pinned) tags.push(`<span class="badge ok">置顶</span>`);
    if (m.l1 && m.status === "active") tags.push(`<span class="badge">常驻</span>`);
    if (m.kind === "trait" || m.origin === "inferred") tags.push(`<span class="badge warn">推测 ${Number(m.confidence).toFixed(1)}</span>`);
    if (m.sensitive) tags.push(`<span class="badge warn">敏感</span>`);
    if (m.event_date) tags.push(`<span class="badge">${esc(m.event_date)}</span>`);
    const src = m.origin === "user" ? (m.source_idx < 0 && m.pinned ? "初始信息 / 手动" : "手动添加")
      : `来自第 ${m.source_idx + 1} 轮${m.source_turn_ids.length > 1 ? `等 ${new Set(m.source_turn_ids).size} 轮` : ""}`;
    const body = this.editing === m.id
      ? `<form class="mem-edit" data-edit-form="${esc(m.id)}"><input name="content" value="${esc(m.content)}" maxlength="120">
          <button class="btn sm primary">保存</button><button type="button" class="btn sm" data-cancel>取消</button></form>`
      : `<div>${esc(m.content)}</div>`;
    const actions = restorable
      ? `<button class="linkbtn" data-restore="${esc(m.id)}">恢复</button>`
      : `<button class="linkbtn" data-pin="${esc(m.id)}" data-pinned="${m.pinned ? 1 : 0}">${m.pinned ? "取消置顶" : "置顶"}</button>
         <button class="linkbtn" data-edit="${esc(m.id)}">编辑</button>
         <button class="linkbtn" data-del="${esc(m.id)}">删除</button>`;
    return `<div class="mem-item">${body}
      <div class="mem-meta">${tags.join(" ")} <span class="muted">${esc(src)} · 重要度 ${m.importance} · 用过 ${m.use_count} 次</span>
      ${m.evidence?.length ? `<span class="muted" title="出处（对方原话）">“${esc(m.evidence.at(-1))}”</span>` : ""}</div>
      <div class="mem-actions">${actions}</div></div>`;
  }

  render() {
    const d = this.data;
    const h = [`<section><div class="small muted">记忆分层载入：<b>常驻画像</b>每轮都带上；<b>事件、约定等</b>按相关性、重要度和时间检索，临近的事件一定带上；
      <b>摘要</b>用于回顾较早的对话。所有内容都可以在这里查看和修改，声音线索不会被写成性格结论。</div>
      <div class="btn-row"><button class="btn sm" data-consolidate>整理记忆</button><button class="btn sm ghost" data-refresh>刷新</button></div></section>`];
    let total = 0;
    for (const kind of KIND_ORDER) {
      const items = d.groups[kind] || [];
      total += items.length;
      if (!items.length) continue;
      h.push(`<section><h4>${esc(MEMORY_KIND_ZH[kind])} <span class="kv">${items.length}</span></h4>
        ${items.map((m) => this.itemRow(m)).join("")}</section>`);
    }
    if (!total) h.push(`<section><p class="muted small">还没有长期记忆。聊天里提到的称呼、偏好、考试日期等会在每轮之后自动整理到这里。</p></section>`);
    if (d.summaries.length) {
      h.push(`<section><h4>摘要 <span class="kv">${d.summaries.length}</span></h4>${d.summaries.map((s) => `<div class="mem-item">
        <div class="mem-meta"><span class="badge">${s.level === "episode" ? `第 ${s.episode + 1} 次聊天` : "段摘要"}</span>
        <span class="muted">第 ${s.turn_from + 1}–${s.turn_to + 1} 轮</span></div><div>${esc(s.content)}</div></div>`).join("")}</section>`);
    }
    h.push(`<section><h4>手动添加</h4><form class="mem-add" data-add-form>
      <select name="kind">${KIND_ORDER.filter((k) => k !== "trait").map((k) => `<option value="${k}">${esc(MEMORY_KIND_ZH[k])}</option>`).join("")}</select>
      <input name="content" maxlength="120" placeholder="例如：对方喜欢用番茄钟">
      <label class="check small"><input type="checkbox" name="pinned"> 置顶</label>
      <button class="btn sm">添加</button></form></section>`);
    for (const [key, title] of [["archived", "已归档（不再检索）"], ["deleted", "已删除"]]) {
      if (d[key].length) {
        h.push(`<section><details><summary class="small">${title} ${d[key].length}</summary>
          ${d[key].map((m) => this.itemRow(m, { restorable: true })).join("")}</details></section>`);
      }
    }
    if (this.log.length) {
      h.push(`<section><details><summary class="small">变更日志 ${this.log.length}</summary><ul class="small mem-log">
        ${this.log.map((x) => `<li><span class="muted">${esc(fmtTime(x.created_at))} · ${esc(ACTOR_ZH[x.actor] || x.actor)}</span>
          ${esc(OP_ZH[x.op] || x.op)}：${esc(x.detail.content || "")}${x.detail.reason ? `<span class="muted">（${esc(x.detail.reason)}）</span>` : ""}</li>`).join("")}
        </ul></details></section>`);
    }
    this.el.innerHTML = h.join("");
  }

  async act(fn, okMsg) {
    try {
      await fn();
      if (okMsg) toast(okMsg);
      await this.refresh();
    } catch (e) {
      toast(e.message, true);
    }
  }

  onClick(e) {
    const el = e.target.closest("[data-pin],[data-edit],[data-del],[data-restore],[data-cancel],[data-consolidate],[data-refresh]");
    if (!el) return;
    const ds = el.dataset;
    if (ds.pin) this.act(() => api.patchMemory(ds.pin, { pinned: ds.pinned !== "1" }));
    else if (ds.edit) { this.editing = ds.edit; this.render(); }
    else if (ds.cancel !== undefined) { this.editing = null; this.render(); }
    else if (ds.del) this.act(() => api.deleteMemory(ds.del), "已删除，可以在“已删除”里恢复");
    else if (ds.restore) this.act(() => api.patchMemory(ds.restore, { status: "active" }), "已恢复");
    else if (ds.consolidate !== undefined) {
      this.act(async () => {
        const r = await api.consolidateMemory(this.instance.id);
        toast(`整理完成：新增段摘要 ${r.segments} 条、情节摘要 ${r.episodes} 条，归档 ${r.archived} 条`);
      });
    } else if (ds.refresh !== undefined) this.refresh();
  }

  onSubmit(e) {
    e.preventDefault();
    const form = e.target;
    if (form.dataset.editForm) {
      const id = form.dataset.editForm;
      this.editing = null;
      this.act(() => api.patchMemory(id, { content: form.content.value.trim() }), "已保存");
    } else if (form.dataset.addForm !== undefined) {
      const content = form.content.value.trim();
      if (!content) return;
      this.act(() => api.addMemory(this.instance.id, { kind: form.kind.value, content, pinned: form.pinned.checked }), "已添加");
    }
  }
}

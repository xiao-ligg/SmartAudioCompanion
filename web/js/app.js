// 入口：标准模式 / 开发者模式、路由（?instance=）、聊天列表、“+”菜单和设置菜单
import { bindViewMode, isAdvanced } from "./view-mode.js";
import { api } from "./api.js";
import { catalog } from "./catalog.js";
import { avatar, esc, fmtListTime, toast } from "./common.js";
import { initDialogs, openCard, openCreate, openModels, openScenario, openStudio } from "./dialogs.js";
import { closeChat, initChat, onModeChange, openChat } from "./chat.js";
import { reloadMeta, statusBadges } from "./devpanel.js";

const $ = (s) => document.querySelector(s);
const state = { instances: [], unread: new Map(), filter: "", openId: null, loaded: false };

// ------------------------------------------------------------ 聊天列表
async function loadInstances() {
  try {
    state.instances = await api.listInstances();
    state.loaded = true;
  } catch (e) {
    toast(`对话列表加载失败：${e.message}`, true);
    return;
  }
  renderList();
}

function renderList() {
  const q = state.filter.trim().toLowerCase();
  const list = state.instances
    .filter((i) => !i.tags.some((tag) => tag.startsWith("exp:")))
    .filter((i) => !q || i.label.toLowerCase().includes(q) || i.card_name.toLowerCase().includes(q));
  const box = $("#chat-list");
  if (!state.loaded) return;
  if (!list.length) {
    box.innerHTML = q
      ? `<p class="list-empty">没有找到“${esc(state.filter.trim())}”</p>`
      : `<div class="list-empty">还没有对话<br><button type="button" class="btn primary sm" data-action="new-chat">发起新对话</button></div>`;
    return;
  }
  box.innerHTML = list.map((i) => {
    const unread = state.unread.get(i.id) || 0;
    return `<button type="button" class="chat-item${i.id === state.openId ? " active" : ""}" data-open="${esc(i.id)}">
      <span class="ci-avatar">${avatar(i.label, i.card_id)}${unread ? `<span class="badge-count">${unread > 99 ? "99+" : unread}</span>` : ""}</span>
      <span class="ci-main">
        <span class="ci-top"><span class="ci-name">${esc(i.label)}</span><span class="ci-time">${esc(fmtListTime(i.last_active_at || i.created_at))}</span></span>
        <span class="ci-last">${i.n_turns ? "[语音]" : esc(i.card_identity)}</span>
      </span></button>`;
  }).join("");
}

// ------------------------------------------------------------ 路由
function currentId() {
  return new URLSearchParams(location.search).get("instance");
}

function navigate(id, { replace = false } = {}) {
  const url = id ? `?instance=${encodeURIComponent(id)}` : location.pathname;
  history[replace ? "replaceState" : "pushState"]({ instance: id, fromList: !replace && Boolean(id) }, "", url);
  route();
}

function route() {
  const id = currentId();
  state.openId = id;
  $("#app").classList.toggle("chat-open", Boolean(id));
  if (id) {
    state.unread.delete(id);
    openChat(id);
  } else {
    closeChat();
  }
  renderList();
}

function back() {
  if (history.state?.fromList) history.back();
  else navigate(null, { replace: true });
}

// ------------------------------------------------------------ 菜单
function closeMenus() {
  document.querySelectorAll(".popmenu").forEach((m) => { m.hidden = true; });
  document.querySelectorAll("[data-menu]").forEach((b) => b.setAttribute("aria-expanded", "false"));
}

let menuAnchor = null;
function toggleMenu(button) {
  const menu = document.getElementById(button.dataset.menu);
  const wasOpen = !menu.hidden && menuAnchor === button;
  closeMenus();
  if (wasOpen) return;
  menuAnchor = button;
  menu.hidden = false;
  button.setAttribute("aria-expanded", "true");
  const r = button.getBoundingClientRect();
  const w = menu.offsetWidth;
  const h = menu.offsetHeight;
  let left;
  let top;
  if (button.closest(".rail")) {  // 导航栏底部的设置：菜单出现在按钮右侧
    left = r.right + 8;
    top = Math.max(8, r.bottom - h);
  } else {
    left = r.left + w + 8 > window.innerWidth ? Math.max(8, r.right - w) : r.left;
    top = r.bottom + 6 + h > window.innerHeight - 8 ? Math.max(8, r.top - h - 6) : r.bottom + 6;
  }
  menu.style.left = `${left}px`;
  menu.style.top = `${top}px`;
}

function runAction(action) {
  closeMenus();
  if (action === "new-chat") openCreate();
  else if (action === "new-card") openCard();
  else if (action === "new-scenario") openScenario();
  else if (action === "studio") openStudio();
  else if (action === "models") openModels();
}

// ------------------------------------------------------------ 开发者模式下的服务状态（首页占位处）
async function renderHomeStatus() {
  if (!isAdvanced()) return;
  try { await catalog.loadSettings(); } catch (e) {
    toast(e.message, true);
    return;
  }
  $("#home-status").innerHTML = statusBadges();
}

// ------------------------------------------------------------ 初始化
function bindEvents() {
  document.addEventListener("click", (e) => {
    const menuBtn = e.target.closest("[data-menu]");
    if (menuBtn) {
      toggleMenu(menuBtn);
      return;
    }
    const action = e.target.closest("[data-action]");
    if (action) {
      runAction(action.dataset.action);
      return;
    }
    if (!e.target.closest(".popmenu")) closeMenus();
  });
  document.addEventListener("keydown", (e) => { if (e.key === "Escape") closeMenus(); });
  window.addEventListener("resize", closeMenus);
  $("#chat-list").addEventListener("click", (e) => {
    const item = e.target.closest("[data-open]");
    if (!item) return;
    if (item.dataset.open === state.openId) return;
    // 窄屏：从列表进入聊天，返回时用浏览器后退；宽屏：直接替换当前对话
    navigate(item.dataset.open, { replace: Boolean(state.openId) && window.innerWidth > 860 });
  });
  $("#search").addEventListener("input", (e) => {
    state.filter = e.target.value;
    renderList();
  });
  window.addEventListener("popstate", route);
}

function init() {
  initChat({
    onActivity: () => loadInstances(),
    onUnread: (id) => {
      if (id === state.openId) return;
      state.unread.set(id, (state.unread.get(id) || 0) + 1);
      renderList();
    },
    onDeleted: (id) => {
      state.instances = state.instances.filter((i) => i.id !== id);
      navigate(null, { replace: true });
      loadInstances();
    },
    onBack: back,
  });
  initDialogs({
    onCreated: (inst) => {
      loadInstances();
      navigate(inst.id, { replace: Boolean(state.openId) && window.innerWidth > 860 });
    },
    onHealth: () => {
      reloadMeta();
      renderHomeStatus();
      onModeChange();
    },
  });
  bindEvents();
  bindViewMode(() => {
    closeMenus();
    renderHomeStatus();
    onModeChange();
  });
  if (currentId()) history.replaceState({ instance: currentId(), fromList: false }, "", location.href);
  route();
  loadInstances();
  catalog.loadBase().catch((e) => toast(`角色卡加载失败：${e.message}`, true));
}

init();

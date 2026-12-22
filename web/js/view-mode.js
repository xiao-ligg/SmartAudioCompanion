// 标准模式 / 开发者模式（localStorage 的键和值沿用旧版：simple / advanced）
const key = "eqrole.viewMode";

export function isAdvanced() {
  return document.documentElement.dataset.view === "advanced";
}

export function bindViewMode(onChange) {
  const toggle = document.getElementById("view-toggle");
  function apply(advanced) {
    document.documentElement.dataset.view = advanced ? "advanced" : "simple";
    toggle.checked = advanced;
    document.querySelectorAll("[data-mode-name]").forEach((el) => { el.textContent = advanced ? "开发者模式" : "标准模式"; });
    onChange();
  }
  function restore() {
    let saved;
    try { saved = localStorage.getItem(key); } catch {}
    apply(saved === "advanced");
  }
  restore();
  window.addEventListener("pageshow", (event) => { if (event.persisted) restore(); });
  toggle.addEventListener("change", () => {
    apply(toggle.checked);
    try { localStorage.setItem(key, document.documentElement.dataset.view); } catch {}
  });
  window.addEventListener("storage", (event) => {
    if (event.key === key || event.key === null) apply(event.newValue === "advanced");
  });
}

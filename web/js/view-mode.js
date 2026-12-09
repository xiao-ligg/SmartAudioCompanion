const key = "eqrole.viewMode";

export function isAdvanced() {
  return document.documentElement.dataset.view === "advanced";
}

export function bindViewMode(onChange) {
  const toggle = document.getElementById("view-toggle");
  const label = document.getElementById("view-label");
  function apply(advanced) {
    document.documentElement.dataset.view = advanced ? "advanced" : "simple";
    toggle.checked = advanced;
    label.textContent = advanced ? "高级模式" : "简洁模式";
    onChange();
  }
  function restore() {
    let saved;
    try { saved = localStorage.getItem(key); } catch {}
    apply(saved === "advanced");
  }
  restore();
  window.addEventListener("pageshow", event => { if (event.persisted) restore(); });
  toggle.addEventListener("change", () => {
    apply(toggle.checked);
    try { localStorage.setItem(key, document.documentElement.dataset.view); } catch {}
  });
  window.addEventListener("storage", (event) => {
    if (event.key === key || event.key === null) apply(event.newValue === "advanced");
  });
}

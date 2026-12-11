// 后端 API 封装
async function request(method, url, body, isForm = false) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    if (isForm) {
      opts.body = body;
    } else {
      opts.headers["Content-Type"] = "application/json";
      opts.body = JSON.stringify(body);
    }
  }
  const res = await fetch(url, opts);
  const type = res.headers.get("content-type") || "";
  const data = type.includes("application/json") ? await res.json() : await res.text();
  if (!res.ok) {
    const msg = (data && data.detail) ? (typeof data.detail === "string" ? data.detail : JSON.stringify(data.detail)) : `HTTP ${res.status}`;
    const error = new Error(msg);
    error.status = res.status;
    throw error;
  }
  return data;
}

export const api = {
  health: () => request("GET", "/api/health"),
  setModelControls: (body) => request("PUT", "/api/model-controls", body),
  resetModelControls: () => request("DELETE", "/api/model-controls"),
  ttsStop: (id) => request("POST", `/api/tts/engines/${encodeURIComponent(id)}/stop`),
  roles: () => request("GET", "/api/roles"),
  createRole: (card) => request("POST", "/api/roles", card),
  importRole: (file) => {
    const body = new FormData();
    body.append("file", file);
    return request("POST", "/api/roles/import", body, true);
  },
  scenarios: () => request("GET", "/api/scenarios"),
  createScenario: (body) => request("POST", "/api/scenarios", body),
  generateMaterial: (body) => request("POST", "/api/studio/generate", body),
  strategies: () => request("GET", "/api/strategies"),
  intents: () => request("GET", "/api/intents"),
  ttsEngines: (includeDev) => request("GET", "/api/tts/engines" + (includeDev ? "?include_dev=true" : "")),
  ttsVoices: () => request("GET", "/api/tts/voices"),
  ttsStart: (engineId) => request("POST", `/api/tts/engines/${engineId}/start`),
  ttsPreview: (body) => request("POST", "/api/tts/preview", body),
  script: (variantId) => request("GET", `/api/variants/${variantId}/script`),


  createInstance: (body) => request("POST", "/api/instances", body),
  listInstances: (params = {}) => {
    const q = new URLSearchParams(Object.entries(params).filter(([, v]) => v)).toString();
    return request("GET", "/api/instances" + (q ? `?${q}` : ""));
  },
  getInstance: (id) => request("GET", `/api/instances/${id}`),
  deleteInstance: (id) => request("DELETE", `/api/instances/${id}`),
  exportUrl: (id) => `/api/instances/${id}/export`,

  postTurn: (instanceId, { text, audio }) => {
    const form = new FormData();
    if (text) form.append("text", text);
    if (audio) form.append("audio", audio, "speech.wav");
    return request("POST", `/api/instances/${instanceId}/turns`, form, true);
  },
  regenerate: (turnId, overrides) => request("POST", `/api/turns/${turnId}/regenerate`, overrides),
  selectVariant: (turnId, variantId) => request("POST", `/api/turns/${turnId}/select`, { variant_id: variantId }),
  speech: (variantId, script, part = null) =>
    request("POST", `/api/variants/${variantId}/speech`, { script: script || null, part }),

  memory: (instanceId) => request("GET", `/api/instances/${instanceId}/memory`),
  memoryLog: (instanceId) => request("GET", `/api/instances/${instanceId}/memory/log`),
  addMemory: (instanceId, body) => request("POST", `/api/instances/${instanceId}/memory`, body),
  consolidateMemory: (instanceId) => request("POST", `/api/instances/${instanceId}/memory/consolidate`),
  patchMemory: (memoryId, body) => request("PATCH", `/api/memories/${memoryId}`, body),
  deleteMemory: (memoryId) => request("DELETE", `/api/memories/${memoryId}`),
};

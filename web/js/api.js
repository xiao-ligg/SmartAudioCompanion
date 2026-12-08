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
    throw new Error(msg);
  }
  return data;
}

export const api = {
  health: () => request("GET", "/api/health"),
  roles: () => request("GET", "/api/roles"),
  scenarios: () => request("GET", "/api/scenarios"),
  strategies: () => request("GET", "/api/strategies"),
  intents: () => request("GET", "/api/intents"),
  ttsEngines: (includeDev) => request("GET", "/api/tts/engines" + (includeDev ? "?include_dev=true" : "")),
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

  postTurn: (instanceId, { text, audio, mode, scenarioTurn }) => {
    const form = new FormData();
    if (text) form.append("text", text);
    if (mode) form.append("mode", mode);
    if (scenarioTurn !== undefined && scenarioTurn !== null) form.append("scenario_turn", String(scenarioTurn));
    if (audio) form.append("audio", audio, "speech.wav");
    return request("POST", `/api/instances/${instanceId}/turns`, form, true);
  },
  regenerate: (turnId, overrides) => request("POST", `/api/turns/${turnId}/regenerate`, overrides),
  selectVariant: (turnId, variantId) => request("POST", `/api/turns/${turnId}/select`, { variant_id: variantId }),
  speech: (variantId, script) => request("POST", `/api/variants/${variantId}/speech`, { script: script || null }),
  rate: (variantId, scores, notes) => request("POST", `/api/variants/${variantId}/rating`, { scores, notes }),

  memory: (instanceId) => request("GET", `/api/instances/${instanceId}/memory`),
  memoryLog: (instanceId) => request("GET", `/api/instances/${instanceId}/memory/log`),
  addMemory: (instanceId, body) => request("POST", `/api/instances/${instanceId}/memory`, body),
  consolidateMemory: (instanceId) => request("POST", `/api/instances/${instanceId}/memory/consolidate`),
  patchMemory: (memoryId, body) => request("PATCH", `/api/memories/${memoryId}`, body),
  deleteMemory: (memoryId) => request("DELETE", `/api/memories/${memoryId}`),

  comparisons: () => request("GET", "/api/tts/comparisons"),
  comparison: (id, { reveal = false, rater = "" } = {}) =>
    request("GET", `/api/tts/comparisons/${id}?reveal=${reveal}&rater=${encodeURIComponent(rater)}`),
  listenRate: (sampleId, body) => request("POST", `/api/tts/samples/${sampleId}/rating`, body),
  listenRatings: (id) => request("GET", `/api/tts/comparisons/${id}/ratings`),
};

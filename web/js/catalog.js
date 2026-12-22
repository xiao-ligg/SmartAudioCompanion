// 角色卡、情境和服务状态的共享缓存（聊天列表、创建对话框和聊天窗口都会用到）
import { api } from "./api.js";

export const catalog = {
  health: null, engines: [], roles: [], scenarios: [],
  _base: null, _settings: null,

  /** 角色卡和情境。 */
  loadBase() {
    if (!this._base) {
      this._base = Promise.all([api.roles(), api.scenarios()]).then(([roles, scenarios]) => {
        Object.assign(this, { roles, scenarios });
      }).catch((e) => { this._base = null; throw e; });
    }
    return this._base;
  },

  /** 服务状态和 TTS 引擎（创建对话、开发者模式用）。 */
  loadSettings() {
    if (!this._settings) {
      this._settings = Promise.all([api.health(), api.ttsEngines()]).then(([health, engines]) => {
        Object.assign(this, { health, engines });
      }).catch((e) => { this._settings = null; throw e; });
    }
    return this._settings;
  },

  scenario(id) {
    return this.scenarios.find((s) => s.id === id) || null;
  },
};

// 检测在浏览器本地完成。检测、按住说话、连续对话共用同一套采集参数。
import { VoiceInput } from "./recorder.js";

const PREFS = "eqrole.microphone";

// 最响的 200 ms 语音频段均方电平；使用整段录音，避开页面定时器节流或采样间隙。
async function bandLevel(blob, ctx) {
  if (!blob?.size) return null;
  const audio = await ctx.decodeAudioData(await blob.arrayBuffer());
  const offline = new OfflineAudioContext(1, Math.ceil(audio.duration * 16000), 16000);
  const source = offline.createBufferSource();
  source.buffer = audio;
  const hp = offline.createBiquadFilter(), lp = offline.createBiquadFilter();
  hp.type = "highpass"; hp.frequency.value = 250;
  lp.type = "lowpass"; lp.frequency.value = 4000;
  source.connect(hp).connect(lp).connect(offline.destination);
  source.start();
  const samples = (await offline.startRendering()).getChannelData(0);
  const levels = [];
  for (let i = 0; i + 320 <= samples.length; i += 320) {
    let sum = 0;
    for (let j = i; j < i + 320; j++) sum += samples[j] ** 2;
    levels.push(sum / 320);
  }
  // 连续 10 帧中取中位数，单个接通脉冲不会被当作一段讲话。
  let loudest = 0;
  for (let i = 0; i + 10 <= levels.length; i += 5) {
    loudest = Math.max(loudest, levels.slice(i, i + 10).sort((a, b) => a - b)[4]);
  }
  return Math.round(10 * Math.log10(Math.max(1e-12, loudest)));
}

export function micError(error) {
  const messages = {
    NotAllowedError: "请在地址栏的网站权限中允许使用麦克风。",
    NotFoundError: "没有找到麦克风，请检查连接，并重新选择输入设备。",
    OverconstrainedError: "所选麦克风不可用，请重新选择输入设备。",
    NotReadableError: "无法读取麦克风，请检查设备连接或其他应用的占用情况。",
  };
  return messages[error.name] || error.message;
}

export class Microphone {
  constructor() {
    this.devices = document.querySelector("#mic-device");
    this.processing = document.querySelector("#mic-processing");
    this.button = document.querySelector("#mic-check");
    this.meter = document.querySelector("#mic-level");
    this.status = document.querySelector("#mic-check-status");
    this.replay = document.querySelector("#mic-check-replay");
    this.check = null;
    let saved;
    try { saved = JSON.parse(localStorage.getItem(PREFS)); } catch {}
    this.deviceId = saved?.deviceId || "";
    this.processing.checked = saved?.processing !== false;
    const save = () => {
      this.stopCheck();
      this.clearReplay();
      this.status.textContent = "说一句话，查看输入电平。";
      this.deviceId = this.devices.value;
      try { localStorage.setItem(PREFS, JSON.stringify({deviceId: this.deviceId, processing: this.processing.checked})); } catch {}
    };
    this.devices.onchange = save;
    this.processing.onchange = save;
    this.button.onclick = () => this.check ? this.stopCheck("检测已结束。") : this.test();
    navigator.mediaDevices?.addEventListener("devicechange", () => this.refreshDevices());
    window.addEventListener("pagehide", () => { this.stopCheck(); this.clearReplay(); });
    this.refreshDevices();
  }

  clearReplay() {
    this.replay.pause();
    if (this.replayUrl) URL.revokeObjectURL(this.replayUrl);
    this.replayUrl = null;
    this.replay.removeAttribute("src");
    this.replay.hidden = true;
  }

  async refreshDevices() {
    let inputs = [];
    try { inputs = (await navigator.mediaDevices.enumerateDevices()).filter(d => d.kind === "audioinput" && d.deviceId); } catch {}
    const options = [new Option("浏览器默认麦克风", "")];
    for (const d of inputs) {
      if (d.deviceId === "default") {
        if (d.label) options[0].text = d.label;
      } else {
        options.push(new Option(d.label || `麦克风 ${options.length}`, d.deviceId));
      }
    }
    if (this.deviceId && !options.some(o => o.value === this.deviceId)) {
      options.push(new Option("已保存的设备（待确认）", this.deviceId));
    }
    this.devices.replaceChildren(...options);
    this.devices.value = this.deviceId;
  }

  async open() {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error("请通过 localhost 或 HTTPS 打开网页以启用麦克风。");
    const processed = this.processing.checked;
    const audio = { channelCount: 1, echoCancellation: processed, noiseSuppression: processed, autoGainControl: processed };
    if (this.deviceId) audio.deviceId = { exact: this.deviceId };
    const stream = await navigator.mediaDevices.getUserMedia({ audio });
    this.refreshDevices();
    return stream;
  }

  stopCheck(message) {
    const check = this.check;
    if (!check) return;
    this.check = null;
    clearInterval(check.timer);
    if (check.native?.state === "recording") check.native.stop();
    check.ptt?.stopPTT().catch(() => {});
    check.stream?.getTracks().forEach(t => t.stop());
    if (check.ctx) check.ctx.close().catch(() => {});
    this.meter.value = 0;
    this.button.textContent = "检测输入";
    if (message) this.status.textContent = message;
  }

  async test() {
    this.clearReplay();
    const check = {};
    this.check = check;
    this.button.textContent = "结束检测";
    this.status.textContent = "正在打开麦克风……";
    try {
      const stream = await this.open();
      if (this.check !== check) { stream.getTracks().forEach(t => t.stop()); return; }
      check.stream = stream;
      const ctx = check.ctx = new AudioContext();
      await ctx.resume();
      if (this.check !== check) return;
      // 复用对话的实际录音和 WAV 编码，与同一输入轨的浏览器原生录音对照。
      const ptt = check.ptt = new VoiceInput({ getStream: () => Promise.resolve(stream.clone()) });
      await ptt.startPTT();
      if (this.check !== check) { await ptt.stopPTT(); return; }
      let nativeResult;
      if (window.MediaRecorder) {
        try {
          const native = check.native = new MediaRecorder(stream);
          nativeResult = new Promise(resolve => {
            const chunks = [];
            native.ondataavailable = e => chunks.push(e.data);
            native.onstop = () => resolve(new Blob(chunks, {type: native.mimeType}));
            native.onerror = () => resolve(null);
          });
          native.start();
        } catch { nativeResult = null; }
      }
      const source = ctx.createMediaStreamSource(stream);
      const filter = ctx.createBiquadFilter();
      filter.type = "highpass";
      filter.frequency.value = 220; // 减轻电源嗡声对电平显示的影响。
      const analyser = ctx.createAnalyser();
      analyser.fftSize = 1024;
      source.connect(filter).connect(analyser);
      const frame = new Float32Array(analyser.fftSize);
      const label = stream.getAudioTracks()[0].label || "当前设备";
      this.status.textContent = `正在检测 ${label}，请连续说一句话。录音仅供本页回听。`;
      const start = performance.now();
      check.timer = setInterval(async () => {
        analyser.getFloatTimeDomainData(frame);
        let sum = 0;
        for (const sample of frame) sum += sample * sample;
        const db = 10 * Math.log10(Math.max(1e-12, sum / frame.length));
        this.meter.value = Math.min(1, Math.max(0, (db + 60) / 54));
        if (performance.now() - start < 6000) return;
        clearInterval(check.timer);
        try {
          if (check.native?.state === "recording") check.native.stop();
          const wav = await ptt.stopPTT();
          stream.getTracks().forEach(t => t.stop());
          if (this.check !== check) return;
          const [sent, original] = await Promise.all([
            bandLevel(wav, ctx), nativeResult ? nativeResult.then(b => bandLevel(b, ctx)).catch(() => null) : null
          ]);
          if (this.check !== check) return;
          if (wav) {
            this.replay.src = this.replayUrl = URL.createObjectURL(wav);
            this.replay.hidden = false;
          }
          const levels = `对话录音 ${sent ?? "无数据"}${sent === null ? "" : " dBFS"}`
            + (original === null ? "" : `，浏览器原始录音 ${original} dBFS`);
          let result = "有持续输入，可回听确认人声。";
          if (sent === null || sent < -55) result = original !== null && original >= -45
            ? "浏览器原始录音有信号，对话采集信号弱。" : "语音频段信号弱，请回听确认。";
          this.stopCheck(`${label} · ${levels}。${result}`);
        } catch (error) {
          if (this.check === check) this.stopCheck(micError(error));
        }
      }, 80);
    } catch (error) {
      if (this.check === check) this.stopCheck(micError(error));
    }
  }
}

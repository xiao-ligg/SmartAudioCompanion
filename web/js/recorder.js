// 语音输入：连续对话（vad-web 自动断句）+ 按住说话（AudioWorklet 录 PCM）
// 统一输出 16kHz 单声道 PCM16 WAV（Blob），后端不需要 ffmpeg。

const VAD_BASE = "https://cdn.jsdelivr.net/npm/@ricky0123/vad-web@0.0.31/dist/";
const ORT_BASE = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.22.0/dist/";
const TARGET_SR = 16000;
const MIC_CONSTRAINTS = { audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true, autoGainControl: true } };

export function encodeWav(samples, sampleRate = TARGET_SR) {
  const buffer = new ArrayBuffer(44 + samples.length * 2);
  const view = new DataView(buffer);
  const writeStr = (off, s) => { for (let i = 0; i < s.length; i++) view.setUint8(off + i, s.charCodeAt(i)); };
  writeStr(0, "RIFF");
  view.setUint32(4, 36 + samples.length * 2, true);
  writeStr(8, "WAVE");
  writeStr(12, "fmt ");
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true); // PCM
  view.setUint16(22, 1, true); // 单声道
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeStr(36, "data");
  view.setUint32(40, samples.length * 2, true);
  for (let i = 0; i < samples.length; i++) {
    const s = Math.max(-1, Math.min(1, samples[i]));
    view.setInt16(44 + i * 2, s < 0 ? s * 0x8000 : s * 0x7fff, true);
  }
  return new Blob([buffer], { type: "audio/wav" });
}

function resampleLinear(x, srIn, srOut) {
  if (srIn === srOut) return x;
  const n = Math.round(x.length * srOut / srIn);
  const out = new Float32Array(n);
  const ratio = srIn / srOut;
  for (let i = 0; i < n; i++) {
    const pos = i * ratio;
    const i0 = Math.floor(pos);
    const i1 = Math.min(i0 + 1, x.length - 1);
    const frac = pos - i0;
    out[i] = x[i0] * (1 - frac) + x[i1] * frac;
  }
  return out;
}

export class VoiceInput {
  /**
   * @param {{onUtterance: (wav: Blob) => void, onState: (state: string, text: string) => void}} cb
   */
  constructor({ onUtterance, onState }) {
    this.onUtterance = onUtterance;
    this.onState = onState || (() => {});
    this.micvad = null;
    this.continuous = false;
    this.ptt = null;
  }

  get vadAvailable() {
    return typeof window.vad !== "undefined" && window.vad.MicVAD;
  }

  _state(state, text) { this.onState(state, text); }

  async startContinuous() {
    if (!this.vadAvailable) {
      throw new Error("VAD 组件未加载（可能无法访问 jsdelivr CDN），请使用“按住说话”。");
    }
    if (!this.micvad) {
      this._state("processing", "正在加载语音检测模型……");
      this.micvad = await window.vad.MicVAD.new({
        model: "v5",
        baseAssetPath: VAD_BASE,
        onnxWASMBasePath: ORT_BASE,
        redemptionMs: 1000, // 说完后停顿约 1 秒视为一句结束
        minSpeechMs: 400,
        preSpeechPadMs: 300,
        getStream: () => navigator.mediaDevices.getUserMedia(MIC_CONSTRAINTS),
        onSpeechStart: () => this._state("speaking", "正在说话……"),
        onVADMisfire: () => this._state("listening", "正在听（刚才太短，已忽略）"),
        onSpeechEnd: (audio) => {
          this._state("processing", "识别中……");
          this.onUtterance(encodeWav(audio, TARGET_SR));
        },
      });
    }
    this.continuous = true;
    await this.micvad.start();
    this._state("listening", "正在听，请说话");
  }

  async stopContinuous() {
    this.continuous = false;
    if (this.micvad) await this.micvad.pause();
    this._state("idle", "麦克风未开启");
  }

  /** 半双工：处理和播放期间暂停监听，避免把角色的声音录进去 */
  async pause(text = "处理中……") {
    if (this.micvad && this.continuous) await this.micvad.pause();
    this._state("processing", text);
  }

  async resume() {
    if (this.micvad && this.continuous) {
      await this.micvad.start();
      this._state("listening", "正在听，请说话");
    } else {
      this._state("idle", "麦克风未开启");
    }
  }

  async startPTT() {
    const stream = await navigator.mediaDevices.getUserMedia(MIC_CONSTRAINTS);
    const ctx = new AudioContext();
    await ctx.audioWorklet.addModule("js/pcm-worklet.js");
    const source = ctx.createMediaStreamSource(stream);
    const node = new AudioWorkletNode(ctx, "pcm-capture");
    const chunks = [];
    node.port.onmessage = (e) => chunks.push(e.data);
    const mute = ctx.createGain();
    mute.gain.value = 0;
    source.connect(node).connect(mute).connect(ctx.destination);
    this.ptt = { stream, ctx, source, node, chunks };
    this._state("speaking", "录音中，松开发送");
  }

  async stopPTT() {
    if (!this.ptt) return null;
    const { stream, ctx, source, node, chunks } = this.ptt;
    this.ptt = null;
    source.disconnect();
    node.disconnect();
    stream.getTracks().forEach((t) => t.stop());
    const sr = ctx.sampleRate;
    await ctx.close();
    const total = chunks.reduce((n, c) => n + c.length, 0);
    if (total < sr * 0.3) {
      this._state("idle", "录音太短");
      return null;
    }
    const all = new Float32Array(total);
    let off = 0;
    for (const c of chunks) { all.set(c, off); off += c.length; }
    this._state("processing", "识别中……");
    return encodeWav(resampleLinear(all, sr, TARGET_SR), TARGET_SR);
  }
}

class Mic extends AudioWorkletProcessor {
  constructor() { super(); this.buf = []; }
  process(inputs) {
    const ch = inputs[0][0];
    if (ch) {
      for (const v of ch) this.buf.push(Math.max(-1, Math.min(1, v)) * 32767);
      if (this.buf.length >= 1600) this.port.postMessage(Int16Array.from(this.buf.splice(0, 1600)).buffer);
    }
    return true;
  }
}
registerProcessor("mic", Mic);

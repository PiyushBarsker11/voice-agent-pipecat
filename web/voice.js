const tenant = location.pathname.split("/").pop();
const log = document.getElementById("log");
const add = (text, who) => {
  const d = document.createElement("div");
  d.className = "m " + who; d.textContent = text; log.appendChild(d); d.scrollIntoView();
};
document.getElementById("go").onclick = async (ev) => {
  ev.target.disabled = true;
  const ctx = new AudioContext({ sampleRate: 16000 });
  await ctx.audioWorklet.addModule("/static/mic-worklet.js");
  const media = await navigator.mediaDevices.getUserMedia({ audio: { echoCancellation: true } });
  const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/voice/${tenant}`);
  ws.binaryType = "arraybuffer";
  let rate = 16000, next = 0, live = new Set(), ended = true;
  const done = () => { if (ended && !live.size && ws.readyState === 1) ws.send("playback_done"); };
  ws.onmessage = (e) => {
    if (typeof e.data !== "string") {
      const pcm = new Int16Array(e.data), buf = ctx.createBuffer(1, pcm.length, rate);
      buf.getChannelData(0).set(Float32Array.from(pcm, (v) => v / 32768));
      const src = ctx.createBufferSource();
      src.buffer = buf; src.connect(ctx.destination);
      next = Math.max(next, ctx.currentTime); src.start(next); next += buf.duration;
      live.add(src); src.onended = () => { live.delete(src); done(); };
      return;
    }
    const m = JSON.parse(e.data);
    if (m.type === "transcript") add(m.text, "user");
    if (m.type === "reply") add(m.text, "bot");
    if (m.type === "audio_start") { rate = m.rate; ended = false; }
    if (m.type === "audio_end") { ended = true; done(); }
    if (m.type === "clear") { for (const s of live) { s.onended = null; s.stop(); } live.clear(); next = 0; ended = true; }
  };
  const node = new AudioWorkletNode(ctx, "mic");
  node.port.onmessage = (e) => ws.readyState === 1 && ws.send(e.data);
  ctx.createMediaStreamSource(media).connect(node);
  ws.onclose = () => { media.getTracks().forEach((t) => t.stop()); add("Call ended.", "bot"); };
};

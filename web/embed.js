// Usage: <script src="https://HOST/static/embed.js" data-tenant="securelife"></script>
(() => {
  const s = document.currentScript, host = new URL(s.src).origin;
  const f = document.createElement("iframe");
  f.src = `${host}/widget/${encodeURIComponent(s.dataset.tenant)}?mode=${s.dataset.mode || "chat"}`;
  f.title = "Support assistant";
  f.allow = "microphone";
  f.setAttribute("sandbox", "allow-scripts allow-same-origin");
  Object.assign(f.style, { position: "fixed", right: "16px", bottom: "16px", width: "340px", height: "460px",
    border: "1px solid #ccc", borderRadius: "12px", background: "#fff" });
  document.body.appendChild(f);
})();

const tenant = location.pathname.split("/").pop();
const ws = new WebSocket(`${location.protocol === "https:" ? "wss" : "ws"}://${location.host}/ws/chat/${tenant}`);
const $ = (id) => document.getElementById(id);
function add(text, who) {
  const d = document.createElement("div");
  d.className = "m " + who;
  d.textContent = text; // textContent, never innerHTML: blocks script injection
  $("log").appendChild(d);
  d.scrollIntoView();
}
ws.onmessage = (e) => add(JSON.parse(e.data).reply, "bot");
ws.onclose = () => add("Conversation closed. Refresh to start again.", "bot");
$("f").onsubmit = (e) => {
  e.preventDefault();
  const t = $("i").value.trim();
  if (!t || ws.readyState !== 1) return;
  add(t, "user");
  ws.send(t);
  $("i").value = "";
};

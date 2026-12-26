// The menu: the two pages, the theme, the state of the connection; then the data feed.
import { api } from "./api.js";
import { store } from "./store.js";
import { gb } from "./format.js";
import { toast } from "./ui.js";

const HISTORY_INIT_S = 900;

function setMode(mode) {
  store.set("mode", mode);
  for (const sec of document.querySelectorAll(".mode")) sec.hidden = sec.id !== mode;
  for (const b of document.querySelectorAll("[data-mode-btn]")) {
    const on = b.dataset.modeBtn === mode;
    b.classList.toggle("on", on);
    if (on) b.setAttribute("aria-current", "page");
    else b.removeAttribute("aria-current");
  }
}

function setTheme(theme, { persist = false } = {}) {
  document.documentElement.dataset.theme = theme;
  try { localStorage.setItem("ai-health-theme", theme); } catch { /* private mode */ }
  store.set("theme", theme);
  // the desktop window runs in private mode: the settings file is the durable copy
  if (persist) api.post("/api/settings", { theme }).catch(() => {});
}

function initShell() {
  for (const b of document.querySelectorAll("[data-mode-btn]")) {
    b.addEventListener("click", () => setMode(b.dataset.modeBtn));
  }
  document.getElementById("theme-btn").addEventListener("click", () => {
    setTheme(document.documentElement.dataset.theme === "light" ? "dark" : "light", { persist: true });
  });
  addEventListener("keydown", (e) => {
    if (e.target.closest("input, textarea, select")) return;
    if (e.key === "1") setMode("monitor");
    if (e.key === "2") setMode("explorer");
  });
  let theme = "dark";
  try { theme = localStorage.getItem("ai-health-theme") || "dark"; } catch { /* ignore */ }
  setTheme(theme);
  api.get("/api/settings").then((st) => { if (st?.theme && st.theme !== theme) setTheme(st.theme); }).catch(() => {});
  store.on("conn", (state) => {
    const el = document.getElementById("conn");
    el.textContent = state === "live" ? "" : "Connection lost, trying again…";
    el.hidden = state === "live";
  });
  store.on("sample", (sample) => {
    const g = sample.gpu?.devices?.[0];
    const lines = [g ? `${g.name.replace(/^NVIDIA (GeForce )?/, "")}, ${gb(g.mem_total, 0)} GB` : "No graphics card",
      `${gb(sample.system?.ram_total, 0)} GB of memory`];
    const el = document.getElementById("machine");
    if (el.dataset.said !== lines.join()) {
      el.dataset.said = lines.join();
      el.replaceChildren(lines[0], document.createElement("br"), lines[1]);
    }
  });
  setMode(location.hash === "#explorer" ? "explorer" : "monitor");
}

async function initData() {
  try {
    store.set("meta", await api.get("/api/meta"));
    store.set("history", await api.get(`/api/history?seconds=${HISTORY_INIT_S}`));
  } catch (e) {
    toast(`AI health does not answer: ${e.message}`, { error: true });
  }
  api.stream((sample) => store.set("sample", sample));
}

async function initViews() {
  const views = [
    ["./monitor/index.js", "monitor"],
    ["./explorer/index.js", "explorer"],
  ];
  for (const [path, id] of views) {
    try {
      const mod = await import(path);
      mod.mount(document.getElementById(id));
    } catch (e) {
      console.error(`view ${id}: ${e?.stack || e}`);
    }
  }
}

initShell();
await initViews();
initData();

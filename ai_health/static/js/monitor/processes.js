// All llama.cpp processes, those started by another one under it.
import { store } from "../store.js";
import { h } from "../ui.js";
import { DASH, bytes, modelName, pct } from "../format.js";

// Not in the card's own list: it holds nothing there. In the list without a number: the driver hides it.
function onCard(sample, p) {
  if (p.vram_bytes != null) return bytes(p.vram_bytes);
  const cards = sample.gpu?.devices || [];
  return !cards.length || cards.some((g) => (g.processes || []).some((x) => x.pid === p.pid)) ? DASH : "0";
}

export function mount(root) {
  const head = h("tr");
  const body = h("tbody");
  root.append(h("thead", {}, head), body);
  store.on("sample", (sample) => {
    const procs = sample.processes || [];
    root.hidden = procs.length === 0;
    const swapping = procs.some((p) => p.swap);
    const names = ["Process", "Number", "Graphics memory", "Memory", ...(swapping ? ["In swap"] : []), "Processor", "Threads"];
    if (head.children.length !== names.length) {
      head.replaceChildren(...names.map((n, i) => h("th", { class: i > 1 ? "number" : null }, n)));
    }
    const byPid = new Map(procs.map((p) => [p.pid, p]));
    const rows = [];
    const add = (p, child) => {
      const cells = [onCard(sample, p), bytes(p.rss), ...(swapping ? [bytes(p.swap)] : []), pct(p.cpu_percent), p.threads ?? DASH];
      rows.push(h("tr", { class: child ? "child" : null },
        h("td", { title: p.model }, p.name, p.model ? h("span", { class: "look-muted" }, modelName(p.model)) : ""),
        h("td", {}, p.pid), ...cells.map((c) => h("td", { class: "number" }, c))));
      for (const c of p.children || []) if (byPid.has(c)) add(byPid.get(c), true);
    };
    for (const p of procs) if (!byPid.has(p.ppid)) add(p, false);
    body.replaceChildren(...rows);
  });
}

// One row for each thing that can run out: its name, its value now, its last
// minutes, a detail. The map of the graphics memory opens under its row.
import { store } from "../store.js";
import { h, s } from "../ui.js";
import { DASH, bytes, gb, modelName, num, pct } from "../format.js";
import { gpu0, holders } from "./data.js";
import { drawing, path } from "./past.js";
import * as vrammap from "./vrammap.js";

const LARGE = 512 * 2 ** 20;  // from here on, a program has its name in the detail

function row(name, layers, most, say) {
  const value = h("b", {}, DASH);
  const detail = h("span");
  const svg = s("svg", { viewBox: "0 0 360 32", preserveAspectRatio: "none", "aria-hidden": "true" });
  const paths = layers.map(([field, cls]) => ({ field, cls, el: s("path", { class: cls }) }));
  svg.append(...paths.map((p) => p.el));
  const plot = h("div", { class: "small" }, svg);
  const el = h("div", { class: "need" }, h("span", {}, name), value, plot, h("div", { class: "detail" }, detail));
  drawing(plot, (v) => {
    const top = most();
    for (const { field, cls, el: p } of paths) {
      p.setAttribute("d", top ? path(v, field, 360, (y) => 32 - Math.min(1, y / top) * 32, cls === "line" ? null : 32) : "");
    }
  }, say);
  return { el, value, detail };
}

function worst(sample, codes) {
  const levels = (sample.warnings || []).filter((w) => codes.includes(w.code)).map((w) => w.level);
  return levels.includes("danger") ? "bad" : levels.includes("warn") ? "warning" : "";
}

function whoHolds(sample) {
  const models = new Map((sample.processes || []).map((p) => [p.pid, p.model]));
  const said = [];
  let rest = 0;
  for (const x of holders(sample)) {
    const large = x.kind === "llama" || (x.kind === "other" && x.bytes >= LARGE);
    if (large) said.push(`${models.get(x.pid) ? modelName(models.get(x.pid)) : x.name} ${bytes(x.bytes)}`);
    else rest += x.bytes;
  }
  if (rest) said.push(`desktop ${gb(rest)}\u00a0GB`);
  return said.join(", ");
}

export function mount(root) {
  const sample = () => store.get("sample") || {};
  const card = row("Graphics card", [["gpu", "area"]], () => 100, (r) => `${pct(r.gpu)} busy`);
  const cpu = row("Processor", [["cpu", "area"]], () => 100, (r) => `${pct(r.cpu)} busy`);
  const vram = row("Graphics memory", [["vram", "rest"], ["model", "area"]], () => gpu0(sample())?.mem_total,
    (r) => `${bytes(r.vram)}, ${bytes(r.model)} of it for models`);
  const ram = row("Memory", [["ram", "area"], ["swap", "line"]], () => sample().system?.ram_total,
    (r) => `${bytes(r.ram)}, and ${bytes(r.swap)} in swap`);
  const map = h("div", { class: "map", id: "map", hidden: true });
  const toggle = h("button", { class: "look-link", "aria-expanded": "false", "aria-controls": "map", onclick: () => {
    map.hidden = !map.hidden;
    toggle.setAttribute("aria-expanded", String(!map.hidden));
    toggle.textContent = map.hidden ? "Map" : "Close";
  } }, "Map");
  vram.detail.after(toggle);
  vrammap.mount(map);
  root.append(card.el, cpu.el, vram.el, map, ram.el);

  store.on("sample", (x) => {
    const g = gpu0(x), sys = x.system || {};
    vram.el.hidden = !g;
    if (!g) map.hidden = true;
    card.el.classList.toggle("none", !g);
    if (g) {
      card.value.textContent = g.util_gpu != null ? `${pct(g.util_gpu)} busy` : DASH;
      card.detail.textContent = [g.temp_c != null && `${g.temp_c}\u00a0°C`,
        g.power_w != null && `${Math.round(g.power_w)} of ${Math.round(g.power_limit_w || 0)} W`,
        g.sm_clock_mhz != null && `${num(g.sm_clock_mhz)} MHz`].filter(Boolean).join(", ");
      vram.value.textContent = `${gb(g.mem_used)} of ${gb(g.mem_total, 0)} GB`;
      vram.value.className = worst(x, ["vram_high"]);
      vram.value.title = `${pct((100 * g.mem_used) / g.mem_total)} used, ${bytes(g.mem_total - g.mem_used, 2)} free`;
      vram.detail.textContent = whoHolds(x);
      vram.detail.title = vram.detail.textContent;
    } else {
      card.value.textContent = "none seen";
      card.detail.textContent = x.gpu?.reason ? `The NVIDIA driver says: ${x.gpu.reason}` : "No NVIDIA card in this computer";
      card.detail.title = card.detail.textContent;
    }
    cpu.value.textContent = `${pct(sys.cpu_percent)} busy`;
    const threads = (x.servers || []).reduce((a, sv) => a + (sv.threads || 0), 0);
    cpu.detail.textContent = threads ? `${threads} threads for the model${x.servers.length > 1 ? "s" : ""}` : "";
    ram.value.textContent = `${gb(sys.ram_used)} of ${gb(sys.ram_total, 0)} GB`;
    ram.value.className = worst(x, ["llm_swapping"]);
    ram.detail.textContent = sys.swap_used ? `swap ${gb(sys.swap_used)} GB` : "nothing in swap";
  });
}

// The memory of the card as cells of 128 MB, one shade of grey for each holder.
import { store } from "../store.js";
import { h, hideTip, showTip } from "../ui.js";
import { bytes, num, pct } from "../format.js";
import { gpu0, holders } from "./data.js";

const CELL = 128 * 2 ** 20;
const SHADES = { llama: [85, 70, 95, 60], other: [44, 36, 52, 30], driver: [22] };

export function mount(root) {
  const grid = h("div", { class: "cells", role: "img" });
  const legend = h("ul", { class: "who" });
  root.append(grid, legend);
  let cells = [];
  let said = "";

  store.on("sample", (sample) => {
    const g = gpu0(sample);
    if (!g) return;
    const n = Math.max(1, Math.round(g.mem_total / CELL));
    if (cells.length !== n) {
      cells = Array.from({ length: n }, () => h("div"));
      grid.style.setProperty("--cols", n > 64 ? Math.ceil(n / 4) : Math.ceil(n / 3));
      grid.replaceChildren(...cells);
    }
    const nth = {};
    const all = holders(sample).map((x) => {
      const i = nth[x.kind] = (nth[x.kind] ?? -1) + 1;
      return { ...x, shade: SHADES[x.kind][i % SHADES[x.kind].length] };
    });
    // cells follow the running total, so that together they are what is used
    let total = 0, cursor = 0;
    const owner = new Array(n).fill(null);
    for (const x of all) {
      total += x.bytes;
      const end = Math.min(n, Math.round(total / CELL));
      for (; cursor < end; cursor++) owner[cursor] = x;
    }
    cells.forEach((c, i) => {
      c.style.setProperty("--shade", owner[i] ? `${owner[i].shade}%` : "0%");
      c.owner = owner[i];
    });
    grid.setAttribute("aria-label", `${pct((100 * g.mem_used) / g.mem_total)} of the graphics memory is used`);
    const key = JSON.stringify(all) + g.mem_used;
    if (key === said) return;
    said = key;
    const item = (shade, name, more, size) => h("li", {}, h("i", { style: { "--shade": `${shade}%` } }), name,
      more ? h("span", { class: "look-muted" }, more) : "", h("span", { class: "numbers look-muted" }, size));
    legend.replaceChildren(...all.map((x) => item(x.shade, x.name, x.pid ? `process ${x.pid}` : "", bytes(x.bytes))),
      item(0, "Free", "", bytes(g.mem_total - g.mem_used)),
      h("li", { class: "look-muted" }, `One cell is ${num(CELL / 2 ** 20)} MB`));
  });
  grid.addEventListener("mousemove", (e) => {
    if (e.target === grid) return hideTip();
    const o = e.target.owner;
    showTip(e.clientX, e.clientY, o ? [h("div", {}, `${o.name}, ${bytes(o.bytes)}`), o.pid ? h("div", {}, `process ${o.pid}`) : ""] : h("div", {}, "Free"));
  });
  grid.addEventListener("mouseleave", hideTip);
}

// One cell for each layer, under the drawing: how much of it is on the card, or
// how large it is. A click or the arrows choose the layer that is drawn.
import { store } from "../store.js";
import { h, hideTip, showTip, tabs } from "../ui.js";
import { bytes } from "../format.js";
import { PLACE } from "./words.js";

export function mount(root) {
  let mode = "placement";
  const by = tabs("Layers by", [["placement", "By place"], ["bytes", "By size"]], mode, (m) => { mode = m; render(); });
  const info = h("span", { class: "look-muted" });
  const cells = h("div", { class: "cells-row", role: "listbox", "aria-label": "Layers", "aria-orientation": "horizontal" });
  const axis = h("div", { class: "axis look-muted", "aria-hidden": "true" });
  root.append(h("div", { class: "title-row" }, h("b", {}, "Layers"), info, by.el), cells, axis);

  const placed = () => store.get("placement")?.placement;
  const render = () => {
    const arch = store.get("model");
    if (!arch) return;
    const n = arch.layers.length;
    root.hidden = n === 0;  // e.g. a multimodal projector (mmproj) file has no repeating layers
    if (n === 0) return;
    const place = placed();
    const how = place ? mode : "bytes";  // without a placement there is only the size to show
    by.mark(how);
    by.el.firstChild.disabled = !place;
    const L = store.get("layer") ?? 0;
    const most = Math.max(1, ...arch.layers.map((l) => l.bytes));
    const byIndex = new Map((place?.layers || []).map((l) => [l.index, l]));
    if (cells.children.length !== n) {
      cells.replaceChildren(...arch.layers.map((_, i) => h("button", { role: "option", "data-i": i })));
    }
    arch.layers.forEach((layer, i) => {
      const c = cells.children[i], p = byIndex.get(layer.index);
      const share = how === "bytes" ? layer.bytes / most : p ? p.gpu_bytes / Math.max(1, p.gpu_bytes + p.cpu_bytes) : 0;
      c.style.setProperty("--share", `${Math.round(100 * share)}%`);
      c.classList.toggle("ssm", arch.block.hybrid && layer.mixer === "ssm");
      c.setAttribute("aria-label", `Layer ${layer.index}`);
      c.setAttribute("aria-selected", String(i === L));
      c.tabIndex = i === L ? 0 : -1;
    });
    axis.replaceChildren(h("span", {}, "0"), h("span", {}, String(Math.floor(n / 2))), h("span", {}, String(n - 1)));
    const count = { GPU: 0, CPU: 0, MIXED: 0 };
    for (const l of place?.layers || []) count[l.device]++;
    const said = place ? [count.GPU && `${count.GPU} on the card`, count.CPU && `${count.CPU} on the processor`, count.MIXED && `${count.MIXED} split`]
      : [`${n}, one is drawn above`];
    if (arch.block.hybrid) said.push("a dot: state space");
    info.textContent = said.filter(Boolean).join(", ");
  };
  cells.addEventListener("click", (e) => {
    const c = e.target.closest("button");
    if (c) store.set("layer", Number(c.dataset.i));
  });
  cells.addEventListener("keydown", (e) => {
    const L = store.get("layer") ?? 0;
    const n = store.get("model")?.layers.length || 0;
    const to = e.key === "ArrowRight" ? L + 1 : e.key === "ArrowLeft" ? L - 1 : -1;
    if (to < 0 || to >= n) return;
    store.set("layer", to);
    cells.children[to].focus();
  });
  cells.addEventListener("mousemove", (e) => {
    const c = e.target.closest("button");
    if (!c) return hideTip();
    const layer = store.get("model").layers[Number(c.dataset.i)];
    const p = (placed()?.layers || []).find((l) => l.index === layer.index);
    const mixer = { ssm: "state space", attention: "attention" }[layer.mixer];
    const ffn = { moe: "experts", dense: "feed-forward" }[layer.ffn];
    showTip(e.clientX, e.clientY, [h("div", {}, `Layer ${layer.index}, ${bytes(layer.bytes)}`),
      h("div", {}, [mixer, ffn].filter(Boolean).join(", ")),
      p ? h("div", {}, p.device === "MIXED" ? `${bytes(p.gpu_bytes)} on the card, ${bytes(p.cpu_bytes)} on the processor` : PLACE[p.device]) : ""]);
  });
  cells.addEventListener("mouseleave", hideTip);
  for (const k of ["model", "placement", "layer"]) store.on(k, render, { immediate: false });
}

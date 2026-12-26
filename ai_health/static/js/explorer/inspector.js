// The numbers of the chosen tensor: its map, how they are spread, and statistics.
import { api } from "../api.js";
import { store } from "../store.js";
import { h, hideTip, s, showTip, tabs } from "../ui.js";
import { bytes, num, params, pct, sci, shape } from "../format.js";
import { PLACE } from "./words.js";

// The map is the one thing in colour on this page: the green of the app, from
// nearly nothing to strong; with a sign, violet below zero and green above
// (the pair that everyone tells apart). The end that says "nothing" is the page.
const SCALES = {
  dark: {
    absmax: ["#1B1E15", "#3A4B1B", "#64862E", "#93BC52", "#BDE583", "#F4FFE2"], // onelook: ok, scale of the weights
    mean: ["#DDB8FF", "#9C6DD2", "#523875", "#222222", "#466518", "#8DB94A", "#D6F7A2"], // onelook: ok, scale of the weights
  },
  light: {
    absmax: ["#F5F8EE", "#DAEBB8", "#AFD36A", "#7DA729", "#4C7000", "#1D2C00"], // onelook: ok, scale of the weights
    mean: ["#472173", "#875BBD", "#CBB3E9", "#F4F4F2", "#C3E08F", "#7DA729", "#395500"], // onelook: ok, scale of the weights
  },
};
const FROM_TO = { absmax: ["0", "the largest"], mean: ["below zero", "above zero"] };

function colours(reduce) {
  const anchors = SCALES[document.documentElement.dataset.theme === "light" ? "light" : "dark"][reduce];
  const rgb = anchors.map((c) => [1, 3, 5].map((i) => parseInt(c.slice(i, i + 2), 16)));
  const out = new Uint8ClampedArray(256 * 4).fill(255);
  for (let i = 0; i < 256; i++) {
    const f = (i / 255) * (rgb.length - 1);
    const a = Math.floor(f), b = Math.min(a + 1, rgb.length - 1), t = f - a;
    for (let k = 0; k < 3; k++) out[i * 4 + k] = rgb[a][k] + (rgb[b][k] - rgb[a][k]) * t;
  }
  return out;
}

function paint(canvas, w, hgt, level, scale) {
  canvas.width = w;
  canvas.height = hgt;
  const ctx = canvas.getContext("2d");
  const img = ctx.createImageData(w, hgt);
  for (let i = 0; i < w * hgt; i++) img.data.set(scale.subarray(level(i) * 4, level(i) * 4 + 4), i * 4);
  ctx.putImageData(img, 0, 0);
}

function map(v) {
  const canvas = h("canvas", { role: "img", "aria-label": "Map of the weights" });
  const raw = atob(v.heatmap_b64);
  const scale = colours(v.reduce);
  paint(canvas, v.heat_w, v.heat_h, (i) => raw.charCodeAt(i), scale);
  // the proportions of the matrix, as far as the column allows; a list of numbers is a band
  if (v.rows_total < 2) canvas.style.height = "24px";
  else canvas.style.aspectRatio = Math.max(0.8, Math.min(v.shape[0] / v.rows_total, 8));
  const strip = h("canvas", { "aria-hidden": "true" });
  paint(strip, 256, 1, (i) => i, scale);
  const rows = v.rows_total, cols = v.shape[0];
  canvas.addEventListener("mousemove", (e) => {
    const r = canvas.getBoundingClientRect();
    const cx = Math.min(v.heat_w - 1, Math.floor(((e.clientX - r.left) / r.width) * v.heat_w));
    const cy = Math.min(v.heat_h - 1, Math.floor(((e.clientY - r.top) / r.height) * v.heat_h));
    const val = raw.charCodeAt(cy * v.heat_w + cx) / 255 * (v.heat_max - v.heat_min) + v.heat_min;
    const span = (i, n, all) => {
      const a = Math.floor((i / n) * all), b = Math.floor(((i + 1) / n) * all) - 1;
      return b > a ? `${num(a)} to ${num(b)}` : num(a);
    };
    showTip(e.clientX, e.clientY, [h("div", {}, `${v.reduce === "absmax" ? "Largest" : "Mean"} ${sci(val)}`),
      h("div", {}, `Rows ${span(cy, v.heat_h, rows)}`), h("div", {}, `Columns ${span(cx, v.heat_w, cols)}`)]);
  });
  canvas.addEventListener("mouseleave", hideTip);
  const notes = [`${num(v.heat_w)} × ${num(v.heat_h)} cells`, v.sampled && `${num(v.rows_used)} of ${num(v.rows_total)} rows read`,
    v.shape.length > 2 && "the experts one under the other"].filter(Boolean).join(", ");
  const [from, to] = FROM_TO[v.reduce];
  return h("div", { class: "heat" }, canvas,
    h("div", { class: "ends" }, h("span", { title: from }, sci(v.heat_min)), strip, h("span", { title: to }, sci(v.heat_max))),
    h("small", {}, notes));
}

export function mount(root) {
  let reduce = "absmax", logY = true, current = null, reqId = 0;

  const empty = () => root.replaceChildren(h("div", { class: "look-empty" }, h("h2", { class: "look-section" }, "Weights"),
    h("p", {}, "Click a part of the drawing, or a line of the list, to see its numbers: a map of the matrix, how they are spread, and statistics.")));

  const spread = (v) => {
    const svg = s("svg", { viewBox: "0 0 300 84", preserveAspectRatio: "none", role: "img", "aria-label": "How many weights have each value" });
    const e0 = v.hist_edges[0], e1 = v.hist_edges.at(-1);
    const zero = e0 < 0 && e1 > 0 ? -e0 / (e1 - e0) : null;
    const draw = () => {
      const counts = v.hist_counts.map((x) => (logY ? Math.log10(1 + x) : x));
      const most = Math.max(...counts) || 1;
      const w = 300 / counts.length;
      svg.replaceChildren(s("path", { class: "area", d: counts.map((x, i) => (x ? `M${(i * w).toFixed(2)} 84V${(84 - (x / most) * 84).toFixed(2)}h${(w * 0.86).toFixed(2)}V84Z` : "")).join("") }));
    };
    draw();
    const near = zero !== null && (zero < 0.18 || zero > 0.82);  // no room for the 0 beside the ends
    return h("section", {}, h("div", { class: "title-row" }, h("h2", { class: "look-section" }, "Spread"),
      tabs("Scale of the counts", [["log", "Log"], ["linear", "Linear"]], logY ? "log" : "linear", (x) => { logY = x === "log"; draw(); }).el),
    h("div", { class: "hist" }, svg), h("div", { class: "ends" }, h("span", {}, sci(e0)),
      zero !== null && !near ? h("span", { class: "zero", style: { left: `${100 * zero}%` } }, "0") : "", h("span", {}, sci(e1))));
  };

  const about = (v, t) => {
    const total = store.get("model")?.summary?.bytes_total || 1;
    const place = store.get("placement")?.placement?.device?.[v.name];
    const facts = [["Shape", shape(t?.shape || v.shape)], ["Type", v.qtype],
      ["Size", `${bytes(t?.n_bytes, 2)}, ${pct((100 * (t?.n_bytes || 0)) / total, 2)} of the model`],
      ["Parameters", params(t?.n_params)],
      ["Role", t ? `${t.component.replaceAll("_", " ")}${t.layer !== null ? `, layer ${t.layer}` : ""}` : "–"],
      ...(place ? [["Place", PLACE[place]]] : [])];
    return [h("h2", { class: "look-section" }, v.name), h("dl", { class: "look-facts" }, facts.flatMap(([a, b]) => [h("dt", {}, a), h("dd", {}, b)]))];
  };

  let shown = null;
  const render = (v, t) => {
    shown = { v, t };
    if (!v.available) {
      root.replaceChildren(...about(v, t), h("p", { class: "look-muted" }, v.reason || "There is nothing to show."));
      return;
    }
    const st = v.stats;
    root.replaceChildren(...about(v, t),
      h("section", {}, h("div", { class: "title-row" }, h("h2", { class: "look-section" }, "Map"),
        tabs("What a cell shows", [["absmax", "Largest", "The largest value in each cell, whatever its sign"], ["mean", "Mean", "The mean in each cell: violet below zero, green above"]], reduce,
          (k) => { reduce = k; load(current); }).el), map(v)),
      spread(v),
      h("dl", { class: "stats" }, [
        ["mean", sci(st.mean)], ["std", sci(st.std)], ["min", sci(st.min)], ["max", sci(st.max)],
        ["max |w|", sci(st.absmax)], ["rms", sci(st.rms)],
        ["near zero", pct(100 * st.near_zero_frac, 2)], ["beyond 6σ", pct(100 * st.outlier_frac, 3)],
      ].map(([k, x]) => h("div", {}, h("dt", {}, k), h("dd", {}, x)))));
  };

  const load = async (name) => {
    const same = name === current;
    current = name;
    if (!name) { shown = null; return empty(); }
    const id = ++reqId;
    const t = (store.get("tensorIndex") || new Map()).get(name);
    // another view of the same tensor replaces the first one when it is ready
    if (!same || !shown) {
      root.scrollTop = 0;
      root.replaceChildren(h("h2", { class: "look-section" }, name),
        h("p", { class: "look-muted" }, t && t.n_bytes > 64 * 2 ** 20 ? `Reading ${bytes(t.n_bytes)}…` : "Reading…"));
    }
    try {
      const v = await api.get(`/api/model/tensor?name=${encodeURIComponent(name)}&reduce=${reduce}`);
      if (id === reqId) render(v, t);
    } catch (e) {
      if (id === reqId) { shown = null; root.replaceChildren(h("h2", { class: "look-section" }, name), h("p", { class: "look-error" }, e.message)); }
    }
  };
  store.on("selectedTensor", (name) => { if (name !== current || !name) load(name); });
  store.on("model", () => { if (!store.get("selectedTensor")) empty(); });
  const again = () => { if (shown) render(shown.v, shown.t); };
  store.on("theme", again, { immediate: false });
  store.on("placement", again, { immediate: false });
}

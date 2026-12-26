// The last minutes: the samples kept in the page, how far back one looks, and
// the line under the pointer, at the same moment in every drawing.
import { store } from "../store.js";
import { h, hideTip, showTip } from "../ui.js";
import { clock } from "../format.js";
import { series } from "./data.js";

const KEPT_S = 900;
let rows = [];
let windowS = 300;
const drawings = [];  // { plot, line, draw(view), say(row) }

// The part of the past that is drawn. Until there is a full window, what exists is stretched.
function view() {
  const now = rows.length ? rows[rows.length - 1].t : Date.now() / 1000;
  const from = Math.max(now - windowS, Math.min(rows.length ? rows[0].t : now - windowS, now - 30));
  let i = rows.length;
  while (i > 0 && rows[i - 1].t >= from) i--;
  return { rows: rows.slice(Math.max(0, i - 1)), from, now, x: (t) => Math.max(0, (t - from) / (now - from)) };
}

export function redraw() {
  const v = view();
  for (const d of drawings) d.draw(v);
}

export function look(seconds) { windowS = seconds; redraw(); }

// `plot` is the element whose width is the time.
export function drawing(plot, draw, say) {
  const line = h("div", { class: "at", hidden: true });
  plot.append(line);
  drawings.push({ line, draw });
  plot.addEventListener("mousemove", (e) => {
    const box = plot.getBoundingClientRect();
    const v = view();
    const t = v.from + ((e.clientX - box.left) / box.width) * (v.now - v.from);
    let near = null;
    for (const r of v.rows) if (!near || Math.abs(r.t - t) < Math.abs(near.t - t)) near = r;
    if (!near) return;
    for (const d of drawings) { d.line.hidden = false; d.line.style.left = `${100 * v.x(near.t)}%`; }
    showTip(e.clientX, e.clientY, [h("div", {}, say(near)), h("div", {}, clock(near.t))]);
  });
  plot.addEventListener("mouseleave", () => { hideTip(); for (const d of drawings) d.line.hidden = true; });
  draw(view());
}

// One path per stretch of known values; `floor` closes it into a surface. When
// there are more samples than one can see, each point is the mean of a few.
export function path(v, field, W, Y, floor = null) {
  const step = Math.ceil((3 * v.rows.length) / Math.max(W, 900));
  let d = "", first = null, last = null;
  const end = () => { if (floor !== null && first !== null) d += `L${last} ${floor}L${first} ${floor}Z`; first = null; };
  for (let i = 0; i < v.rows.length; i += step) {
    const few = v.rows.slice(i, i + step);
    const values = few.map((r) => r[field]).filter((x) => x !== null && x !== undefined);
    if (values.length < few.length) { end(); continue; }
    const x = (v.x(few[few.length - 1].t) * W).toFixed(1);
    d += `${first === null ? "M" : "L"}${x} ${Y(values.reduce((a, b) => a + b, 0) / few.length).toFixed(1)}`;
    if (first === null) first = x;
    last = x;
  }
  end();
  return d;
}

export function mount() {
  store.on("history", (hist) => { rows = (hist || []).map(series); redraw(); });
  store.on("sample", (sample) => {
    rows.push(series(sample));
    while (rows.length && rows[0].t < sample.t - KEPT_S) rows.shift();
    redraw();
  });
}

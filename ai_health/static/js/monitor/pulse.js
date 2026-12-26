// The speed over the last minutes: the one thing drawn large.
import { h, s } from "../ui.js";
import { ago, num, rate } from "../format.js";
import { drawing, path, redraw } from "./past.js";

const TOPS = [10, 20, 40, 50, 100, 150, 200, 300, 400, 500, 800, 1000, 1500, 2000, 3000, 5000, 10000];

export function mount(root) {
  const plot = h("div", { class: "plot" });
  const svg = s("svg", { role: "img", "aria-label": "Tokens a second over the last minutes" });
  const grid = s("path", { class: "grid" });
  const line = s("path", { class: "speed" });
  const idle = s("g");
  svg.append(grid, idle, line);
  plot.append(svg);
  const scale = h("div", { class: "scale", "aria-hidden": "true" });
  const from = h("span");
  root.append(plot, scale, h("div", { class: "when" }, from, h("span", {}, "now")));

  drawing(plot, (v) => {
    root.hidden = !v.rows.some((r) => r.gen !== null);
    const W = plot.clientWidth, H = plot.clientHeight;
    if (!W || !H) return;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    const most = Math.max(...v.rows.map((r) => r.gen ?? 0));
    const top = TOPS.find((x) => x >= most) || most;
    const Y = (value) => H - 1.5 - (value / top) * (H - 9);
    grid.setAttribute("d", [0, .5, 1].map((f) => `M0 ${Math.round(Y(f * top)) + .5}H${W}`).join(""));
    line.setAttribute("d", path(v, "gen", W, Y));
    scale.replaceChildren(...[0, .5, 1].map((f) => h("span", { style: { top: `${Y(f * top)}px` } }, num(f * top))));
    from.textContent = ago(v.now - v.from);
    // the word "idle" on every stretch wide enough for it
    const words = [];
    let start = null;
    v.rows.forEach((r, i) => {
      if (r.gen === 0 && start === null) start = r.t;
      const over = r.gen !== 0 || i === v.rows.length - 1;
      if (start !== null && over) {
        const a = v.x(start) * W, b = v.x(r.t) * W;
        if (b - a > 64) words.push(s("text", { x: (a + b) / 2, y: Y(0) - 9, "text-anchor": "middle" }, "idle"));
        start = null;
      }
    });
    idle.replaceChildren(...words);
  }, (r) => (r.gen === null ? "No speed known" : r.gen === 0 ? "Idle" : `${rate(r.gen)} tokens a second`));
  new ResizeObserver(redraw).observe(plot);
}

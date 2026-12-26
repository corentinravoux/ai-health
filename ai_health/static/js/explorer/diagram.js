// The drawing of the model, data going up: tokens, embedding, the layer that is
// chosen, final norm, output, next token. Every filled shape is a real tensor
// of the file, wider when it is larger; on the card it is full, on the
// processor it is light.
import { store } from "../store.js";
import { h, hideTip, s, showTip, sign } from "../ui.js";
import { bytes, num, shape } from "../format.js";
import { PLACE } from "./words.js";

const LEAST = 400;       // under this width the drawing gets smaller instead
const RAIL = 30;         // the line that crosses all the layers
const LEFT = 64;         // where the parts of a layer start
const CHIP = 50;         // height of a tensor with two lines
const PILL = 30;         // and with one
const ROLE_LABEL = {
  attn_q: "Q", attn_k: "K", attn_v: "V", attn_qkv: "QKV", attn_output: "O",
  attn_q_a: "Q↓", attn_q_b: "Q↑", attn_kv_a_mqa: "KV↓", attn_kv_b: "KV↑", attn_k_b: "K↑", attn_v_b: "V↑",
  attn_q_norm: "q-norm", attn_k_norm: "k-norm", attn_sinks: "sinks",
  ffn_gate: "gate", ffn_up: "up", ffn_down: "down",
  ffn_gate_inp: "router", exp_probs_b: "bias",
  ffn_gate_exps: "gate", ffn_up_exps: "up", ffn_down_exps: "down", ffn_gate_up_exps: "gate and up",
  ffn_gate_shexp: "gate", ffn_up_shexp: "up", ffn_down_shexp: "down", ffn_gate_inp_shexp: "gate",
};


const pen = document.createElement("canvas").getContext("2d");
function wide(text, cls) {
  const css = getComputedStyle(document.documentElement);
  const v = (name) => css.getPropertyValue(`--look-${name}`);
  pen.font = cls === "small" ? `400 ${v("text-small")} ${v("font")}` : `600 ${v("text-body")} ${v("font")}`;
  return pen.measureText(text).width;
}
function cut(text, room) {  // into lines that are not wider than `room`
  const lines = [""];
  for (const w of text.split(" ")) {
    const longer = lines.at(-1) ? `${lines.at(-1)} ${w}` : w;
    if (lines.at(-1) && wide(longer, "small") > room) lines.push(w); else lines[lines.length - 1] = longer;
  }
  return lines;
}

export function mount(root) {
  const svg = s("svg", { role: "group", "aria-label": "Drawing of the model" });
  const legend = h("ul", { class: "kinds" });
  const size = h("span", { class: "numbers size" });
  const tool = (name, label, f) => h("button", { class: "look-tool", title: label, "aria-label": label, onclick: f }, sign(name));
  const view = h("div", { class: "view" }, svg);
  root.append(h("div", { class: "title-row" }, legend,
    h("div", { class: "zoom" }, tool("less", "Smaller", () => zoom(0.8)), size, tool("more", "Larger", () => zoom(1.25)),
      h("button", { class: "look-tab", title: "The whole width again", onclick: () => fit() }, "Fit"))), view);

  // One unit of the drawing is one pixel at 100 %. (x, y) is the corner one sees.
  let W = LEAST, H = 800, x = 0, y = 0, k = 1, moved = false;
  const room = () => ({ w: view.clientWidth || LEAST, h: view.clientHeight || 400 });
  const apply = () => {
    const r = room();
    svg.setAttribute("viewBox", `${x} ${y} ${r.w / k} ${r.h / k}`);
    size.textContent = `${Math.round(100 * k)}\u00a0%`;
  };
  const inside = () => {  // half of the window always shows the drawing
    const v = room().h / k;
    y = Math.max(-v / 2, Math.min(y, H - v / 2));
  };
  const fit = () => {
    const r = room();
    k = Math.min(1, r.w / W);
    x = 0;
    y = Math.min(0, (H - r.h / k) / 2);
    moved = false;
    apply();
  };
  const zoom = (f, px = room().w / 2, py = room().h / 2) => {
    const to = Math.min(4, Math.max(0.3, k * f));
    x += px / k - px / to;
    y += py / k - py / to;
    k = to;
    moved = true;
    apply();
  };
  svg.addEventListener("wheel", (e) => {
    e.preventDefault();
    if (!e.ctrlKey && !e.metaKey) {  // the wheel alone scrolls, with Ctrl it zooms
      y += e.deltaY / k;
      inside();
      moved = true;
      return apply();
    }
    const r = svg.getBoundingClientRect();
    zoom(e.deltaY > 0 ? 1 / 1.12 : 1.12, e.clientX - r.left, e.clientY - r.top);
  }, { passive: false });
  let drag = null;
  svg.addEventListener("pointerdown", (e) => {
    if (e.target.closest(".chip")) return;
    drag = { px: e.clientX, py: e.clientY, x, y };
    svg.setPointerCapture(e.pointerId);
    svg.classList.add("held");
  });
  svg.addEventListener("pointermove", (e) => {
    if (!drag) return;
    x = drag.x - (e.clientX - drag.px) / k;
    y = drag.y - (e.clientY - drag.py) / k;
    moved = true;
    apply();
  });
  const drop = () => { drag = null; svg.classList.remove("held"); };
  svg.addEventListener("pointerup", drop);
  svg.addEventListener("pointercancel", drop);

  let lastPath = null;
  const render = () => {
    const arch = store.get("model");
    if (!arch || !view.clientWidth) return;
    const place = store.get("placement")?.placement;
    const L = Math.max(0, Math.min(store.get("layer") ?? 0, arch.layers.length - 1));
    const sel = store.get("selectedTensor");
    const focused = svg.contains(document.activeElement) ? document.activeElement.dataset.name : null;
    W = Math.max(LEAST, view.clientWidth);
    const out = draw(arch, L, store.get("tensorIndex") || new Map(), place?.device || null, sel, place?.output_device, W);
    svg.replaceChildren(...out.nodes);
    H = out.height;
    if (focused) svg.querySelector(`.chip[data-name="${CSS.escape(focused)}"]`)?.focus();
    legend.replaceChildren(...(place ? [h("li", {}, h("i", { class: "w" }), "on the card"), h("li", {}, h("i", { class: "s" }), "on the processor")]
      : [h("li", { class: "look-muted" }, "Data goes up. Click a part to see its numbers.")]));
    if (arch.path !== lastPath || !moved) { const keep = arch.path === lastPath ? y : 0; lastPath = arch.path; fit(); if (keep > 0) { y = keep; inside(); apply(); } } else apply();
  };
  for (const key of ["model", "placement", "layer", "selectedTensor"]) store.on(key, render, { immediate: false });
  new ResizeObserver(render).observe(view);
  document.fonts?.ready.then(render);

  svg.addEventListener("mousemove", (e) => {
    const c = e.target.closest(".chip");
    if (!c) return hideTip();
    const t = (store.get("tensorIndex") || new Map()).get(c.dataset.name);
    showTip(e.clientX, e.clientY, [h("div", {}, c.dataset.name),
      t ? h("div", {}, `${shape(t.shape)}, ${t.qtype}, ${bytes(t.n_bytes)}`) : "",
      c.dataset.dev ? h("div", {}, PLACE[c.dataset.dev]) : ""]);
  });
  svg.addEventListener("mouseleave", hideTip);
  const choose = (e) => {
    const c = e.target.closest(".chip");
    if (c) store.set("selectedTensor", c.dataset.name);
    return c;
  };
  svg.addEventListener("click", choose);
  svg.addEventListener("keydown", (e) => { if ((e.key === "Enter" || e.key === " ") && choose(e)) e.preventDefault(); });
  svg.addEventListener("focusin", (e) => {  // what the keyboard reaches must be seen
    const c = e.target.closest(".chip"), v = room().h / k;
    if (!c || !c.matches(":focus-visible")) return;
    const top = Number(c.dataset.y);
    if (top < y + 8 || top + CHIP > y + v - 8) { y = top - v / 2; inside(); moved = true; apply(); }
  });
}

// ---------------------------------------------------------------------------
function draw(arch, L, idx, device, sel, outputDevice, W) {
  const layer = arch.layers[L] || { groups: {} };
  const hp = arch.hparams;
  const RIGHT = W - 18;
  const names = (gid) => layer.groups[gid]?.tensors || [];
  const most = Math.max(1, ...[...idx.values()].map((t) => t.n_bytes));

  const text = (x, y, str, cls = "small", anchor = null) => s("text", { class: cls, x, y, "text-anchor": anchor }, str);
  const wire = (d, cls = "wire") => s("path", { class: cls, d });
  const nameFor = (gid, role) => names(gid).find((n) => n.includes(`.${role}.`) || n.endsWith(`.${role}`));

  // A tensor: { w, h, at(x, y) }. Its width grows with the logarithm of its size.
  const chip = (name, label, { max = 156, dev = null, flat = false } = {}) => {
    const t = idx.get(name);
    const size = t ? `${t.qtype} ${bytes(t.n_bytes)}` : "";
    const f = t ? Math.log2(1 + t.n_bytes) / Math.log2(1 + most) : 0;
    const least = Math.ceil(flat ? wide(label) : Math.max(wide(label), wide(size, "small"))) + 22;
    const w = flat ? least : Math.max(least, Math.round(84 + (max - 84) * f * f));
    const hgt = flat ? PILL : CHIP;
    const where = dev || device?.[name] || null;
    return { least, w, h: hgt, at: (x, y, w) => s("g", { class: `chip${sel === name ? " on" : ""}`, "data-name": name, "data-dev": where, "data-y": Math.round(y),
      tabindex: 0, role: "button", "aria-label": [label, size, where && PLACE[where]].filter(Boolean).join(", "), "aria-pressed": String(sel === name) },
    s("rect", { x, y, width: w, height: hgt, rx: 7 }),
    s("text", { class: "label", x: x + 11, y: y + 20 }, label),
    flat ? "" : s("text", { class: "small", x: x + 11, y: y + 39 }, size)) };
  };
  const put = (c, x, y) => c.at(x, y, c.w);
  // Chips side by side: narrower when there is no room, then on more lines.
  const line = (all, x0, x1, gap = 8) => {
    const sum = (key) => all.reduce((a, c) => a + c[key], 0);
    const room = x1 - x0 - (all.length - 1) * gap;
    const f = sum("w") > room ? Math.max(0, (room - sum("least")) / Math.max(1, sum("w") - sum("least"))) : 1;
    const chips = all.map((c) => ({ ...c, w: Math.floor(c.least + (c.w - c.least) * f) }));
    const rows = [[]];
    let x = x0;
    for (const c of chips) {
      if (x > x0 && x + c.w > x1) { rows.push([]); x = x0; }
      rows.at(-1).push({ ...c, x });
      x += c.w + gap;
    }
    return { h: rows.length * (CHIP + gap) - gap, rows,
      at: (y) => rows.flatMap((r, i) => r.map((c) => put(c, c.x, y + i * (CHIP + gap)))) };
  };
  const title = (x, y, name, sub, room) => {
    const lines = sub ? cut(sub, room) : [];
    return { h: 20 + lines.length * 18, nodes: [text(x, y + 15, name, "strong"), ...lines.map((l, i) => text(x, y + 34 + i * 18, l))] };
  };
  const X = LEFT + 14, X1 = RIGHT - 14;  // inside a part

  // Each part returns { h, nodes(y) }: a quiet surface with its tensors on it.
  const surface = (y, hgt) => s("rect", { class: "part", x: LEFT, y, width: RIGHT - LEFT, height: hgt, rx: 10 });

  function attention() {
    const roles = ["attn_q", "attn_k", "attn_v", "attn_qkv", "attn_q_a", "attn_q_b", "attn_kv_a_mqa", "attn_kv_b", "attn_k_b", "attn_v_b", "attn_q_norm", "attn_k_norm"];
    const chips = roles.map((r) => [r, nameFor("attention", r)]).filter(([, n]) => n).map(([r, n]) => chip(n, ROLE_LABEL[r]));
    const tops = ["attn_sinks", "attn_output"].map((r) => [r, nameFor("attention", r)]).filter(([, n]) => n).map(([r, n]) => chip(n, r === "attn_output" ? "O" : "sinks"));
    const topW = tops.reduce((a, c) => a + c.w + 8, 0);
    const nH = hp.n_head || 0, nKV = hp.n_head_kv || nH;
    const sub = !nH ? "" : nKV < nH ? `${nH} query heads share ${nKV} key and value heads, ${hp.head_dim} wide` : `${nH} heads, ${hp.head_dim} wide`;
    const drawn = Math.min(nH, 64), share = nKV ? nH / nKV : 1;
    const group = (i) => Math.floor(Math.floor((i * nH) / drawn) / share);
    const groups = drawn ? group(drawn - 1) + 1 : 0;
    const extra = share > 1 ? Math.min(5, 80 / groups) : 0;
    const bw = drawn ? Math.min(18, (X1 - X - (groups - 1) * extra) / drawn - 2) : 0;
    const row = line(chips, X, X1);
    const head = title(X, 12, "Attention", sub, X1 - X - topW - 12);
    const yHeads = Math.max(head.h + 12, CHIP + 12) + 16;
    const note = !drawn ? "" : [nH > drawn ? `${drawn} of the ${nH} heads are drawn.` : "", share > 1 ? "A group shares one key and value head." : ""].filter(Boolean).join(" ");
    const yChips = yHeads + (drawn ? 24 + (note ? 24 : 8) : 0) + 14;
    return { h: yChips + row.h + 14, nodes: (y) => {
      const out = [surface(y, yChips + row.h + 14), ...title(X, y + 12, "Attention", sub, X1 - X - topW - 12).nodes];
      let x = X1;
      const o = tops.at(-1);
      if (o && drawn) out.push(wire(`M${X1 - o.w / 2} ${y + yHeads - 4}V${y + 12 + CHIP}`, "wire thin"));
      if (drawn) for (const c of row.rows[0]) out.push(wire(`M${c.x + c.w / 2} ${y + yChips}V${y + yHeads + (note ? 46 : 28)}`, "wire thin"));
      for (const c of [...tops].reverse()) { x -= c.w; out.push(put(c, x, y + 12)); x -= 8; }
      for (let i = 0; i < drawn; i++) out.push(s("rect", { class: "head", x: X + i * (bw + 2) + group(i) * extra, y: y + yHeads, width: bw, height: 24, rx: 2 }));
      if (note) out.push(text(X, y + yHeads + 41, note));
      return [...out, ...row.at(y + yChips)];
    } };
  }

  function feedForward() {
    const gate = nameFor("ffn", "ffn_gate"), up = nameFor("ffn", "ffn_up"), down = nameFor("ffn", "ffn_down");
    const row = line([gate && chip(gate, "gate"), up && chip(up, "up")].filter(Boolean), X, X1);
    const d = down && chip(down, "down");
    const sub = hp.n_ff ? `${num(hp.n_embd)} to ${num(hp.n_ff)}, and back` : "";
    const name = gate ? "Feed-forward, SwiGLU" : "Feed-forward";
    const hgt = 12 + CHIP + 18 + 22 + 18 + row.h + 14;
    return { h: hgt, nodes: (y) => {
      const out = [surface(y, hgt), ...title(X, y + 12, name, sub, X1 - X - (d ? d.w + 12 : 0)).nodes];
      const first = row.rows[0], yRow = y + hgt - 14 - row.h, cy = y + 12 + CHIP + 18 + 11;
      const cx = first?.length ? (first[0].x + first.at(-1).x + first.at(-1).w) / 2 : X + 40;
      for (const c of first || []) out.push(wire(`M${c.x + c.w / 2} ${yRow}V${cy}H${cx}`, "wire thin"));
      if (d) { out.push(wire(`M${cx} ${cy}H${X1 - d.w / 2}V${y + 12 + CHIP}`, "wire thin"), put(d, X1 - d.w, y + 12)); }
      out.push(s("circle", { class: "node", cx, cy, r: 11 }), wire(gate ? `M${cx - 4} ${cy - 4}l8 8M${cx + 4} ${cy - 4}l-8 8` : `M${cx - 5} ${cy + 3}h4l5 -7`, "inside"));
      const does = gate ? "SiLU(gate) × up" : "activation";
      const room = !d || cx + 24 + wide(does, "small") < X1 - d.w / 2;  // else the line to "down" would cross it
      out.push(room ? text(cx + 18, cy - 5, does) : text(cx - 18, cy - 5, does, "small", "end"));
      return [...out, ...row.at(yRow)];
    } };
  }

  function experts() {
    const E = hp.n_expert || 0, K = hp.n_expert_used || 0;
    const router = nameFor("moe_router", "ffn_gate_inp");
    const each = ["ffn_gate_exps", "ffn_up_exps", "ffn_gate_up_exps", "ffn_down_exps"].map((r) => [r, nameFor("moe_experts", r)]).filter(([, n]) => n).map(([r, n]) => chip(n, ROLE_LABEL[r]));
    const shared = ["ffn_gate_shexp", "ffn_up_shexp", "ffn_down_shexp"].map((r) => [r, nameFor("moe_shared", r)]).filter(([, n]) => n).map(([r, n]) => chip(n, ROLE_LABEL[r]));
    const r = router && chip(router, "router");
    const gx = X + (r ? r.w + 28 : 0), room = X1 - gx;
    const cols = Math.max(1, Math.min(32, E, Math.floor(room / 11), Math.max(8, Math.ceil(Math.sqrt(E * 4))))), rows = Math.ceil(E / cols);
    const cell = Math.min(16, room / cols - 3), gridH = rows * (cell + 3) - 3;
    const row = line(each, X, X1), also = line(shared, X, X1);
    const head = title(X, 12, "Experts", `${E} experts, ${K} of them for each token${shared.length ? ", and one for all" : ""}`, X1 - X);
    const yGrid = 12 + head.h + 12, note = cut(`The router sends a token to ${K} of them, for example these.`, room);
    const yEach = yGrid + Math.max(gridH + 6 + note.length * 18, r ? CHIP : 0) + 32;
    const yShared = yEach + row.h + 32;
    const hgt = (shared.length ? yShared + also.h : yEach + row.h) + 14;
    return { h: hgt, nodes: (y) => {
      const out = [surface(y, hgt), ...title(X, y + 12, "Experts", `${E} experts, ${K} of them for each token${shared.length ? ", and one for all" : ""}`, X1 - X).nodes];
      const step = Math.max(1, Math.floor(E / (K || 1)));
      for (let i = 0; i < E; i++) {
        // the active ones are only an example: spread over the grid
        const used = K && (i + (i / step | 0) * 5) % step === (step >> 1) && Math.floor(i / step) < K;
        out.push(s("rect", { class: `expert${used ? " used" : ""}`, x: gx + (i % cols) * (cell + 3), y: y + yGrid + Math.floor(i / cols) * (cell + 3), width: cell, height: cell, rx: 2 }));
      }
      note.forEach((l, i) => out.push(text(gx, y + yGrid + gridH + 20 + i * 18, l)));
      if (r) out.push(wire(`M${X + r.w} ${y + yGrid + CHIP / 2}H${gx - 7}m-5 -5l5 5l-5 5`, "wire thin"), put(r, X, y + yGrid));
      out.push(text(X, y + yEach - 9, "The weights of all the experts together"), ...row.at(y + yEach));
      if (shared.length) out.push(text(X, y + yShared - 9, "The expert that sees every token"), ...also.at(y + yShared));
      return out;
    } };
  }

  function plain(gids, name, sub) {
    const row = line(gids.flatMap(names).map((n) => chip(n, n.replace(/^blk\.\d+\./, "").replace(/\.weight$/, ""), { max: 130 })), X, X1);
    const head = title(X, 12, name, sub, X1 - X);
    const hgt = 12 + head.h + 12 + row.h + 14;
    return { h: hgt, nodes: (y) => [surface(y, hgt), ...title(X, y + 12, name, sub, X1 - X).nodes, ...row.at(y + 12 + head.h + 12)] };
  }

  // From top (the next token) to bottom (the words that came in).
  const under = [], over = [];
  let y = 0;
  over.push(text(2, y + 15, hp.vocab ? `The next token, among ${num(hp.vocab)}` : "The next token", "strong"));
  y += 24;
  const railTop = y;
  y += 20;
  const out = arch.head.find((x) => x.id === "output");
  if (out?.tensors.length) {
    const c = chip(out.tensors[0], "Output head", { max: 220, dev: out.tied && device ? outputDevice : null });
    over.push(put(c, 2, y), ...cut(out.tied ? "the embedding, used a second time" : "one score for each token", W - c.w - 20).map((l, i) => text(c.w + 14, y + 21 + i * 18, l)));
    y += c.h + 14;
  }
  const norm = arch.head.find((x) => x.id === "output_norm");
  if (norm) { const c = chip(norm.tensors[0], "Final norm", { flat: true }); over.push(put(c, 2, y)); y += c.h + 14; }
  y += 6;

  if (!arch.layers.length) {
    over.push(...cut("This file has no layers that repeat (it may be a part for images or sound). Its tensors are in the list.", W - LEFT - 10).map((l, i) => text(LEFT, y + 14 + i * 18, l)));
    y += 60;
  } else {
    const top = y;
    const n = arch.layers.length;
    const again = arch.block.hybrid ? `the ${n} layers are not all alike` : `there are ${n} like this one`;
    over.push(text(LEFT, y + 27, `Layer ${layer.index}`, "strong"));
    if (wide(`Layer ${layer.index}`) + wide(again, "small") + 30 < RIGHT - LEFT) over.push(text(RIGHT, y + 27, again, "small", "end"));
    y += 44;
    const cx = LEFT + 26;
    const has = (gid) => names(gid).length > 0;
    const label = (gid, name) => arch.block.groups.find((g) => g.id === gid)?.label || name;
    // one turn: out of the line, through a norm and the part, and added back to it
    const turn = (part, before, after) => {
      if (!part && !before && !after) return;
      const plus = y + 10;
      y = plus + 22;
      const wires = [];
      if (after) { const c = chip(names(after)[0], label(after, "Norm"), { flat: true }); over.push(put(c, LEFT, y)); y += PILL; wires.push(y); y += 14; }
      if (part) { over.push(...part.nodes(y)); y += part.h; }
      if (before) { if (part) { wires.push(y); y += 14; } const c = chip(names(before)[0], label(before, "Norm"), { flat: true }); over.push(put(c, LEFT, y)); y += PILL; }
      const from = y + 14;
      under.push(wire(`M${RAIL} ${from}H${cx - 7}q7 0 7 -7V${y}`), wire(`M${cx} ${plus + 22}V${plus + 7}q0 -7 -7 -7H${RAIL + 10}`), ...wires.map((w) => wire(`M${cx} ${w}v14`)));
      over.push(s("circle", { class: "node", cx: RAIL, cy: plus, r: 10 }), wire(`M${RAIL - 4.5} ${plus}h9M${RAIL} ${plus - 4.5}v9`, "inside"));
      y = from + 16;
    };
    turn(has("moe_experts") ? experts() : has("ffn") ? feedForward() : null, has("ffn_norm") && "ffn_norm", has("ffn_post_norm") && "ffn_post_norm");
    turn(layer.mixer === "ssm" ? plain(["attention", "ssm"], has("attention") ? "Linear attention, state space" : "State space", "It keeps a memory of fixed size: no conversation to store.")
      : has("attention") ? attention() : null, has("attn_norm") && "attn_norm", has("attn_post_norm") && "attn_post_norm");
    if (has("other")) { const p = plain(["other"], "Other tensors of this layer", ""); over.push(...p.nodes(y)); y += p.h + 16; }
    under.unshift(s("rect", { class: "frame", x: 1, y: top, width: W - 2, height: y - top, rx: 12 }));
    y += 20;
  }

  const emb = arch.stem.find((x) => x.id === "token_embd");
  let railBottom = y;
  if (emb) {
    const c = chip(emb.tensors[0], "Embedding", { max: 220 });
    over.push(put(c, 2, y), ...cut(`each token becomes ${num(hp.n_embd)} numbers`, W - c.w - 20).map((l, i) => text(c.w + 14, y + 21 + i * 18, l)));
    y += c.h;
    railBottom = y + 22;
    y += 24;
  }
  over.push(text(2, y + 16, "The words of the conversation", "strong"));
  under.push(wire(`M${RAIL} ${railBottom}V${railTop + 2}m-6 7l6 -7l6 7`, "rail"));
  return { nodes: [...under, ...over], height: y + 28 };
}

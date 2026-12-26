// Small DOM helpers shared by the pages.
export function h(tag, attrs = {}, ...children) {
  return fill(document.createElement(tag), attrs, children);
}

export const svgNS = "http://www.w3.org/2000/svg";
export function s(tag, attrs = {}, ...children) {
  return fill(document.createElementNS(svgNS, tag), attrs, children);
}

function fill(el, attrs, children) {
  for (const [k, v] of Object.entries(attrs || {})) {
    if (v === null || v === undefined || v === false) continue;
    if (k === "style" && typeof v === "object") {
      for (const [prop, val] of Object.entries(v)) el.style.setProperty(prop, val);
    } else if (k.startsWith("on") && typeof v === "function") el.addEventListener(k.slice(2), v);
    else el.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined || c === false || c === "") continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const SIGNS = {
  bad: ["M10 2.5a7.5 7.5 0 1 0 0 15 7.5 7.5 0 0 0 0-15z", "M10 6v4.6M10 13.6v.1"],
  warning: ["M10 3 2.5 16.5h15z", "M10 8v3.8M10 14v.1"],
  open: ["m7.5 5 5 5-5 5"],
  less: ["M5 10h10"],
  more: ["M5 10h10M10 5v10"],
};
export function sign(name) {
  return s("svg", { class: "sign", viewBox: "0 0 20 20", "aria-hidden": "true" }, SIGNS[name].map((d) => s("path", { d })));
}

// Words with `commands` between back quotes.
export function words(text) {
  return String(text).split("`").map((part, i) => (i % 2 ? h("code", {}, part) : part));
}

// A choice between a few words: tabs that say which one is on.
export function tabs(label, choices, chosen, onchoose) {
  const el = h("div", { class: "look-tabs", role: "group", "aria-label": label });
  const mark = (value) => {
    for (const b of el.children) {
      const on = b.dataset.value === String(value);
      b.classList.toggle("on", on);
      b.setAttribute("aria-pressed", String(on));
    }
  };
  for (const [value, text, title] of choices) {
    el.append(h("button", { class: "look-tab", "data-value": value, title, onclick: () => { mark(value); onchoose(value); } }, text));
  }
  mark(chosen);
  return { el, mark };
}

let toastTimer = null;
export function toast(message, { error = false, ms = 3500 } = {}) {
  const el = document.getElementById("toast");
  el.replaceChildren(h("span", { class: error ? "bad" : null }, message));
  el.hidden = false;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => { el.hidden = true; }, error ? ms * 2 : ms);
}

let tip = null;
export function showTip(x, y, content) {
  if (!tip) { tip = h("div", { class: "look-tip", role: "tooltip" }); document.body.append(tip); }
  tip.replaceChildren(...[content].flat().filter(Boolean));
  tip.hidden = false;
  const pad = 14;
  const r = tip.getBoundingClientRect();
  tip.style.left = `${x + pad + r.width > innerWidth - 8 ? Math.max(8, x - pad - r.width) : x + pad}px`;
  tip.style.top = `${Math.min(y + pad, innerHeight - r.height - 8)}px`;
}
export function hideTip() { if (tip) tip.hidden = true; }

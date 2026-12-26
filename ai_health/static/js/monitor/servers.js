// Each llama-server in words: how full its conversations are, where its layers
// are, how it was started. One server is spread around the drawings of the page;
// several have one block each, under their name.
import { store } from "../store.js";
import { h } from "../ui.js";
import { capital, clock, modelName, num, rate, word } from "../format.js";

// The flags as they are typed, from the short list the sampler makes.
const FLAG = { ngl: "-ngl", ctx: "-c", "cpu-moe": "--cpu-moe", "n-cpu-moe": "--n-cpu-moe", "n-cpu-ffn": "--n-cpu-ffn",
  ot: "-ot", fa: "-fa", threads: "-t", parallel: "-np" };
function command(s) {
  return (s.flags || []).flatMap(([k, v]) => {
    if (k === "metrics") return v === "on" ? ["--metrics"] : [];
    if (k === "kv") { const [a, b] = v.split("/"); return [`-ctk ${a}`, `-ctv ${b}`]; }
    if (k === "kv-offload") return ["--no-kv-offload"];
    if (k === "cpu-moe") return [FLAG[k]];
    if (k === "ctx" && !/^\d/.test(v)) return [];
    return [`${FLAG[k] || k} ${k === "ngl" ? v.replace(/ \(.*/, "") : v}`];
  }).join(" ");
}

// Where the layers are. The output counts as one more layer after the last:
// layer i is on the card from i = n + 1 - ngl.
function where(s) {
  const a = s.args, n = s.n_layer;
  if (!a) return "";
  const parts = [];
  if (a.ngl === "auto") parts.push(a.fit ? "as many layers on the card as llama.cpp could fit" : "all its layers on the card");
  else if (a.ngl === 0) return "runs on the processor alone";
  else if (a.ngl === "all" || a.ngl < 0) parts.push("all its layers on the card");
  else if (!n) parts.push(`up to ${a.ngl} layers on the card`);
  else {
    const on = Math.min(n, Math.max(0, a.ngl - 1));
    parts.push(on === n ? `its ${n} layers on the card` : `${on} of its ${n} layers on the card, the others on the processor`);
  }
  if (a.cpu_moe) parts.push("all its experts on the processor");
  if (a.n_cpu_moe) parts.push(`the experts of the first ${word(a.n_cpu_moe)} layers on the processor`);
  if (a.n_cpu_ffn) parts.push(`the feed-forward part of the first ${word(a.n_cpu_ffn)} layers on the processor`);
  if ((a.overrides || []).some(([, to]) => to.toUpperCase().startsWith("CPU"))) parts.push("what -ot names on the processor");
  return `has ${parts.join(", ")}`;
}

const says = (x) => x === "ok";
const locked = (s) => s.auth && !says(s.metrics_status) && !says(s.slots_status);

function sentence(s) {
  const t = s.throughput || {};
  const quant = /[-.]((?:UD-)?(?:I?Q\d\w*|B?F16|F32))(?:-\d{5}-of-\d{5})?\.gguf$/i.exec(s.model || "")?.[1];
  const facts = [where(s), t.prompt_tps != null ? `reads ${rate(t.prompt_tps)} tokens a second` : ""].filter(Boolean);
  const first = facts.length ? `${modelName(s.name)}${quant ? ` (${quant})` : ""} ${facts.join(facts[0].includes(",") ? ", and " : " and ")}.` : "";
  const asks = [];
  if (t.requests_processing != null) {
    const n = t.requests_processing;
    asks.push(n ? `${capital(word(n))} request${n > 1 ? "s are" : " is"} running` : "No request is running");
    if (t.requests_deferred != null && n + t.requests_deferred) asks.push(t.requests_deferred ? `${word(t.requests_deferred)} waiting` : "none is waiting");
  }
  const free = (s.slots || []).filter((x) => !x.busy && !x.n_prompt).length;
  const more = free && s.slots.length > 1 ? ` Room for ${word(free)} more conversation${free > 1 ? "s" : ""}.` : "";
  return [first, asks.length ? ` ${asks.join(", ")}.` : "", more].join("");
}

function started(s) {
  const flags = command(s);
  const by = s.role === "router-child" ? "Started by the router" : "Started";
  let speed = "";
  if (s.health === "unreachable") speed = `. It does not answer on port ${s.port}`;
  else if (s.health === "loading") speed = ". It is still loading";
  else if (locked(s)) speed = " and a key";
  else if (says(s.metrics_status)) speed = ". The speed of a finished answer is exact";
  else if (s.metrics_status === "disabled") speed = s.args ? ["; add ", h("code", {}, "--metrics"), " for the exact speed of each answer"] : "";
  if (!s.args) return [`No process of this computer: watched at ${s.host}, port ${s.port}`, speed, "."];
  return [by, flags ? [" with ", h("code", {}, flags)] : "", speed, "."].flat();
}

function talks(s, many) {
  const t = s.throughput || {};
  const slots = s.slots || [];
  const used = slots.filter((x) => x.busy || x.n_prompt);
  return (used.length ? used : slots.slice(0, 1)).map((x, i) => {
    const full = x.n_prompt != null ? x.n_prompt + (x.n_decoded || 0) : null;
    const known = full != null && x.n_ctx;
    const notes = [];
    if (x.busy && x.n_decoded) notes.push(`${num(x.n_decoded)} tokens written so far`);
    if (i === 0 && t.tokens_last_min) notes.push(`${num(t.tokens_last_min)} in the last minute`);
    return h("div", { class: "talk" },
      h("div", {}, h("b", {}, used.length > 1 || many && x.id ? `Conversation ${x.id + 1}` : "Conversation"),
        h("span", { class: "look-muted" }, notes.join(", ")),
        h("span", { class: "numbers" }, known ? `${num(full)} of ${num(x.n_ctx)} tokens` : x.n_ctx ? `room for ${num(x.n_ctx)} tokens` : "")),
      h("div", { class: "look-gauge" }, h("div", { style: { width: known ? `${Math.min(100, (100 * full) / x.n_ctx)}%` : "0" } })));
  });
}

// What is said is written again each second, but the block of a server and its
// button stay (one per process), so that the keyboard and a click are not lost.
const blocks = new Map();
const keyOf = (s) => (s.pid != null ? `pid:${s.pid}` : `ext:${s.host}:${s.port}`);

function block(s) {
  const key = keyOf(s);
  let b = blocks.get(key);
  if (!b) {
    b = { s, talk: h("div", { class: "talks" }), title: h("h2", { class: "look-section" }), state: h("span", { class: "look-muted" }), text: h("div") };
    b.button = h("button", { class: "look-button", onclick: () => store.set("exploreRequest", { path: b.s.model, pid: b.s.pid }) }, "Inside the model");
    b.head = h("div", { class: "whose" }, b.title, b.state);
    b.say = h("div", { class: "say" }, b.text, b.button);
    b.el = h("section", { class: "server" }, b.head, b.say);
    blocks.set(key, b);
  }
  b.s = s;
  return b;
}

export function mount(top, root) {
  const gone = h("div", { class: "gone" });
  store.on("sample", (sample) => {
    const servers = sample.servers || [];
    const many = servers.length > 1;
    const now = servers.map(block);
    for (const k of blocks.keys()) if (!servers.some((s) => keyOf(s) === k)) blocks.delete(k);
    for (const b of now) {
      const s = b.s, t = s.throughput || {};
      b.head.hidden = !many;
      b.title.textContent = modelName(s.name);
      b.title.title = s.model || "";
      b.state.textContent = [`port ${s.port}`, s.health === "unreachable" ? "no answer" : s.health === "loading" ? "loading"
        : t.busy ? `${rate(t.gen_tps)} tokens a second` : t.gen_tps != null ? `idle, ${rate(t.gen_tps)} tokens a second before` : "idle"].join(", ");
      b.text.replaceChildren(h("div", { title: s.model }, sentence(s)), h("div", {}, started(s)));
      b.button.hidden = !s.model;
      b.talk.replaceChildren(...talks(s, many));
      b.talk.hidden = !b.talk.childElementCount;
      const place = many ? b.el : top;
      if (b.talk.parentNode !== place) place.insertBefore(b.talk, many ? b.say : null);
    }
    for (const el of [...top.children]) if (many || !now.some((b) => b.talk === el)) el.remove();
    top.hidden = !top.childElementCount;
    gone.replaceChildren(...(sample.stopped || []).map((g) => h("div", { class: "look-muted", title: g.model },
      `${modelName(g.name)}, on port ${g.port}, stopped at ${clock(g.stopped_at)}${g.pid ? ` (process ${g.pid})` : ""}.`)));
    // insert without moving the blocks that are already in place
    const want = [...now.map((b) => b.el), ...(gone.childElementCount ? [gone] : [])];
    want.forEach((el, i) => { if (root.children[i] !== el) root.insertBefore(el, root.children[i] || null); });
    while (root.children.length > want.length) root.lastChild.remove();
    root.hidden = !want.length;
  });
}

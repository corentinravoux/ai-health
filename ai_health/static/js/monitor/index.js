// The page "Now": how fast the model answers, and why it is slow.
import { store } from "../store.js";
import { h, tabs } from "../ui.js";
import { modelName, rate, word } from "../format.js";
import { throughput } from "./data.js";
import * as needs from "./needs.js";
import * as past from "./past.js";
import * as processes from "./processes.js";
import * as pulse from "./pulse.js";
import * as servers from "./servers.js";
import * as warnings from "./warnings.js";

// What one came to read: [the title, what stands beside it].
function headline(sample) {
  const list = sample.servers || [];
  const tp = throughput(sample);
  if (!list.length) {
    const other = (sample.processes || [])[0];
    return other ? [`${other.name} is running`, "only llama-server says how fast it answers"] : ["Nothing is running", ""];
  }
  const s = list[0];
  const one = list.length === 1;
  const name = modelName(s.name);
  const place = s.name === `${s.host}:${s.port}` ? "" : ` on port ${s.port}`;
  if (tp.busy) {
    const who = one ? `${name}, writing${place}`
      : `${tp.busy < list.length ? `${word(tp.busy)} of ` : ""}${word(list.length)} models are writing`;
    return [tp.gen == null ? "Writing" : `${rate(tp.gen)} tokens a second`, who];
  }
  if (tp.source === "none") {
    if (!one) return [`${word(list.length)} models are running`, "none says its speed"].map((x, i) => (i ? x : x[0].toUpperCase() + x.slice(1)));
    if (s.health === "loading") return [`${name} is loading`, `port ${s.port}`];
    if (s.health === "unreachable") return [`${name} does not answer`, `port ${s.port}`];
    return [`${name} is running`, `port ${s.port}, its speed is not known`];
  }
  const before = tp.last != null ? `${rate(tp.last)} tokens a second before, ` : "";
  return ["Idle", `${before}${one ? `${name}${place}` : `${word(list.length)} models ready`}`];
}

export function mount(root) {
  const title = h("h1", { class: "look-title" }, "Now");
  const note = h("span", { class: "look-muted" });
  const time = tabs("How far back", [[60, "1 min"], [300, "5 min"], [900, "15 min"]], 300, (s) => past.look(s));
  const trouble = h("ul", { class: "look-trouble", hidden: true });
  const empty = h("div", { class: "look-empty", hidden: true },
    h("p", {}, "Start a server: it appears here within a second. With ", h("code", {}, "--metrics"), " its speed is exact."),
    h("code", { class: "look-code" }, "~/Software/llama.cpp/build/bin/llama-server \\\n  -m ~/models/model.gguf -ngl 99 -c 8192 --metrics"));
  const line = h("div", { class: "pulse", hidden: true });
  const talks = h("div", { class: "talks", hidden: true });
  const rows = h("div", { class: "needs" });
  const models = h("div", { class: "servers", hidden: true });
  const table = h("table", { class: "look-table", hidden: true });
  root.append(h("header", { class: "look-head" }, title, note, h("div", { class: "look-actions" }, time.el)),
    trouble, empty, line, talks, rows, models, table);

  past.mount();
  pulse.mount(line);
  needs.mount(rows);
  warnings.mount(trouble);
  servers.mount(talks, models);
  processes.mount(table);
  store.on("sample", (sample) => {
    [title.textContent, note.textContent] = headline(sample);
    title.title = title.textContent;
    empty.hidden = (sample.servers || []).length > 0 || (sample.processes || []).length > 0;
  });
  store.on("mode", (m) => { if (m === "monitor") requestAnimationFrame(past.redraw); }, { immediate: false });
}

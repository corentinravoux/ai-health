// The name of the model, what one says of it in a line, and what can be done.
import { store } from "../store.js";
import { h, tabs } from "../ui.js";
import { bytes, num, params } from "../format.js";

export function mount(root, { onShow, onClose }) {
  store.on("model", (arch) => {
    if (!arch) return;
    const sm = arch.summary, hp = arch.hparams;
    const n = arch.layers.length;
    const total = sm.bytes_total || 1;
    const types = sm.by_qtype.filter((q) => q.bytes / total >= 0.005).slice(0, 6);
    const kinds = types.map((q) => `${q.qtype} ${Math.round((100 * q.bytes) / total)}\u00a0%`).join(", ");
    const fact = (name, value) => h("span", {}, h("span", { class: "look-muted" }, name), value);
    onShow("diagram");
    root.replaceChildren(
      h("header", { class: "look-head" },
        h("h1", { class: "look-title", title: arch.path }, arch.name),
        h("span", { class: "look-muted" }, `${arch.arch}${arch.block.hybrid ? ", hybrid" : ""}, ${params(sm.params_total)} parameters`),
        h("div", { class: "look-actions" },
          tabs("What to show", [["diagram", "Drawing"], ["details", "Details"]], "diagram", onShow).el,
          h("button", { class: "look-button", onclick: onClose }, "Open another…"))),
      h("div", { class: "facts" },
        fact("Layers", `${n}${hp.n_expert ? `, ${hp.n_expert} experts` : ""}`),
        fact("On disk", bytes(arch.file_bytes, 2)),
        fact("Bits a parameter", sm.bits_per_weight ? sm.bits_per_weight.toFixed(2) : "–"),
        fact("Context", `${num(hp.ctx_train)} tokens, ${bytes(sm.kv_bytes_per_token_f16, 0)} each`),
        fact("Types", kinds)));
  });
}

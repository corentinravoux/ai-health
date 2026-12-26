// The second view of a model: its parameters by part, its bytes by type, where
// the file is, all that the file says of itself, and other programs to open it.
import { api } from "../api.js";
import { store } from "../store.js";
import { h, toast } from "../ui.js";
import { bytes, params, pct } from "../format.js";

const PART = { embedding: "Embedding", attention: "Attention", ffn: "Feed-forward", moe_experts: "Experts",
  moe_shared: "Shared expert", moe_router: "Router", ssm: "State space", norm: "Norms", output: "Output head",
  vision: "Vision or sound", other: "Other" };

function bars(title, rows) {
  const most = Math.max(...rows.map((r) => r.share), 1e-9);
  return h("section", {}, h("h2", { class: "look-section" }, title), h("div", { class: "bars" }, ...rows.flatMap((r) => [
    h("span", {}, r.name),
    h("div", { class: "look-gauge" }, h("div", { style: { width: `${(100 * r.share) / most}%` } })),
    h("span", { class: "numbers" }, r.size), h("span", { class: "numbers look-muted" }, pct(100 * r.share, 1))])));
}

function metadata(arch) {
  const search = h("input", { type: "search", placeholder: "Search", "aria-label": "Search in what the file says" });
  const body = h("tbody");
  const entries = Object.entries(arch.metadata || {}).map(([k, v]) => [k, Array.isArray(v) ? `[${v.join(", ")}]` : String(v)]);
  const fill = () => {
    const q = search.value.trim().toLowerCase();
    const rows = entries.filter(([k, v]) => !q || k.toLowerCase().includes(q) || v.toLowerCase().includes(q));
    body.replaceChildren(...(rows.length ? rows.map(([k, v]) => h("tr", {}, h("td", {}, k.replace(/[._]/g, "$&\u200b")), h("td", {}, v)))
      : [h("tr", {}, h("td", { class: "look-muted", colspan: 2 }, "Nothing with these letters."))]));
  };
  search.addEventListener("input", fill);
  fill();
  return h("section", {},
    h("div", { class: "title-row" }, h("h2", { class: "look-section" }, "What the file says"), h("label", { class: "look-field look-search small" }, search)),
    h("table", { class: "look-table said" }, body));
}

export function mount(root) {
  store.on("model", async (arch) => {
    if (!arch) return root.replaceChildren();
    const sm = arch.summary, total = sm.bytes_total || 1;
    const others = h("div", { class: "row" });
    root.replaceChildren(
      h("div", { class: "left" },
        bars("Parameters by part", sm.by_component.map((c) => ({ name: PART[c.component] || c.component, share: c.share, size: params(c.params) }))),
        bars("Bytes by type", sm.by_qtype.map((q) => ({ name: q.qtype, share: q.bytes / total, size: bytes(q.bytes) }))),
        h("section", {}, h("h2", { class: "look-section" }, "File"), h("div", { class: "look-code path" }, arch.path), others)),
      metadata(arch));
    let viewers = {};
    try { viewers = await api.get("/api/viewers"); } catch { /* optional */ }
    const launch = (tool) => api.post("/api/viewers/launch", { tool })
      .then((r) => toast(r.message)).catch((e) => toast(e.message, { error: true }));
    if (viewers.netron) others.append(h("button", { class: "look-button", onclick: () => launch("netron") }, "Open in Netron"));
    if (viewers.model_explorer) others.append(h("button", { class: "look-button", onclick: () => launch("model_explorer") }, "Open in Model Explorer"));
    others.hidden = !others.childElementCount;
  });
}

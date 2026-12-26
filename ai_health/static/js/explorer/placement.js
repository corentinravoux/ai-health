// What lands on the card: choose a running server, or type flags, and see where
// every tensor goes and whether it fits.
import { api } from "../api.js";
import { store } from "../store.js";
import { h } from "../ui.js";
import { bytes, gb, modelName } from "../format.js";

export function mount(root) {
  const select = h("select", { class: "look-field small", "aria-label": "Whose flags" });
  const flags = h("input", { class: "look-field small", type: "text", placeholder: "-ngl 99 -c 8192 --n-cpu-moe 4", "aria-label": "llama.cpp flags", spellcheck: "false" });
  const clear = h("button", { class: "look-link", hidden: true }, "Clear");
  const fits = h("div", { class: "fits" });
  const result = h("div", { class: "result" });
  root.append(h("div", { class: "row" }, h("b", {}, "On the card with"), select, flags, fits, clear), result);
  let lastServers = null;
  let timer = null;
  let seq = 0;  // only the latest request may update the overlay

  const run = async () => {
    const v = select.value;
    flags.hidden = v !== "flags";
    if (!v || v === "none") { seq++; store.set("placement", null); result.replaceChildren(); fits.replaceChildren(); return; }
    const body = v === "flags" ? { flags: flags.value } : { pid: Number(v) };
    const id = ++seq;
    try {
      const r = await api.post("/api/model/placement", body);
      if (id === seq) store.set("placement", r);
    } catch (e) {
      if (id === seq) fits.replaceChildren(h("div", { class: "look-error" }, e.message.replace(/^\w+Error: /, "")));
    }
  };
  select.addEventListener("change", run);
  flags.addEventListener("input", () => { clearTimeout(timer); timer = setTimeout(run, 300); });
  clear.onclick = () => { select.value = "none"; run(); };

  const fillServers = (sample) => {
    const servers = (sample?.servers || []).filter((s) => s.pid && s.args);
    const key = servers.map((s) => s.pid).join(",");
    if (key === lastServers) return;
    lastServers = key;
    const cur = select.value;
    select.replaceChildren(h("option", { value: "none" }, "choose…"),
      ...servers.map((s) => h("option", { value: String(s.pid) }, `port ${s.port}, ${modelName(s.model)}`)),
      h("option", { value: "flags" }, "flags I type"));
    if ([...select.options].some((o) => o.value === cur)) select.value = cur;
    else if (cur && cur !== "none" && cur !== "flags") {
      // the server this came from has stopped: show no placement
      select.value = "none";
      run();
    }
  };
  store.on("sample", fillServers);
  store.on("placementRequest", (req) => {
    if (!req) return;
    fillServers(store.get("sample"));
    if (req.pid && [...select.options].some((o) => o.value === String(req.pid))) select.value = String(req.pid);
    else { select.value = "flags"; flags.value = req.flags || ""; }
    run();
  }, { immediate: false });
  store.on("model", () => { if (select.value !== "none") run(); }, { immediate: false });

  store.on("placement", (r) => {
    clear.hidden = !r;
    if (!r) { flags.hidden = select.value !== "flags"; return; }
    const v = r.vram, p = r.placement;
    const most = Math.max(v.capacity || 0, v.total) || 1;
    const part = (cls, b, title) => h("div", { class: cls, title, style: { width: `${(100 * b) / most}%` } });
    const over = v.capacity ? v.total - v.capacity : null;
    const kind = (cls, name, b) => h("li", {}, h("i", { class: cls }), name, h("b", {}, bytes(b)));
    fits.replaceChildren(
      h("div", { class: "look-gauge" }, part("w", v.weights, "Weights"), part("c", v.kv_cache, "Conversation"), part("s", v.compute_buffer, "Working room"),
        over > 0 ? h("div", { class: "end", style: { left: `${(100 * v.capacity) / most}%` } }) : ""),
      over === null ? "" : h("b", { class: over > 0 ? "bad" : null }, over > 0 ? `Does not fit, ${bytes(over)} too much` : `Fits, ${bytes(-over)} to spare`));
    const how = result.querySelector("details")?.open;
    result.replaceChildren(
      h("ul", { class: "kinds" },
        kind("w", "weights", v.weights), kind("c", "conversation", v.kv_cache), kind("s", "working room", v.compute_buffer),
        v.capacity ? h("li", {}, "the card has", h("b", {}, `${gb(v.capacity, 0)} GB`)) : "",
        h("li", {}, "on the processor", h("b", {}, bytes(p.cpu_weight_bytes))),
        p.estimated ? h("li", { class: "look-muted", title: "It depends on --fit, or on what is free on the card when the model starts; worked out from what is free now." }, "an estimate") : ""),
      h("details", { class: "look-more", open: how }, h("summary", {}, "How it is worked out"),
        h("ul", { class: "rules look-muted" }, h("li", {}, r.source === "flags" ? "From the flags typed here" : `From the flags of process ${r.source.replace("pid ", "")}`),
          [...p.rules, ...v.notes].map((x) => h("li", {}, x)))));
  });
  run();
}

// The page "Inside the model": choose a file, then its drawing, the list of its
// tensors on the left, the numbers of one tensor on the right.
import { api } from "../api.js";
import { store } from "../store.js";
import { h, toast } from "../ui.js";
import { basename } from "../format.js";
import * as details from "./details.js";
import * as diagram from "./diagram.js";
import * as inspector from "./inspector.js";
import * as layerstrip from "./layerstrip.js";
import * as openScreen from "./open.js";
import * as placement from "./placement.js";
import * as summary from "./summary.js";
import * as tensortree from "./tensortree.js";

export function mount(root) {
  const start = h("div", { class: "start" });
  const sum = h("div", { class: "sum" });
  const tree = h("aside", { class: "tensors", "aria-label": "Tensors" });
  const dia = h("div", { class: "drawing" });
  const strip = h("div", { class: "layers" });
  const place = h("div", { class: "place" });
  const insp = h("aside", { class: "weights", "aria-label": "Weights" });
  const parts = h("div", { class: "parts" }, tree, h("section", { class: "middle" }, dia, strip), insp, place);
  const more = h("div", { class: "details", hidden: true });
  const work = h("div", { class: "work", hidden: true }, sum, parts, more);
  root.append(start, work);

  const show = (open) => {
    start.hidden = open;
    work.hidden = !open;
  };

  // One open-and-fetch at a time: the server holds a single current model, so
  // overlapping opens could pair one model's architecture with another's
  // tensors. A request superseded while it waited in line is dropped.
  let openGen = 0;
  let openChain = Promise.resolve();
  const open = (path) => {
    const gen = ++openGen;
    const run = openChain.then(() => (gen === openGen ? load(path) : undefined));
    openChain = run.catch(() => {});
    return run;
  };
  const load = async (path) => {
    const arch = await api.post("/api/model/open", { path });
    const tensors = await api.get("/api/model/tensors");
    store.set("tensors", tensors);
    store.set("tensorIndex", new Map(tensors.map((t) => [t.name, t])));
    store.set("selectedTensor", null);
    store.set("layer", 0);
    store.set("placement", null);
    show(true);
    store.set("model", arch);
  };
  const opener = openScreen.mount(start, { onOpen: open });
  summary.mount(sum, {
    onShow: (what) => { parts.hidden = what !== "diagram"; more.hidden = what === "diagram"; },
    onClose: async () => {
      await api.post("/api/model/close").catch(() => {});
      show(false);
      store.set("model", null);
      opener.refresh();
    },
  });
  details.mount(more);
  tensortree.mount(tree);
  placement.mount(place);
  diagram.mount(dia);
  layerstrip.mount(strip);
  inspector.mount(insp);

  // the button "Inside the model" of a server, on the page "Now"
  store.on("exploreRequest", async (req) => {
    if (!req) return;
    document.querySelector('[data-mode-btn="explorer"]').click();
    try {
      if (store.get("model")?.path !== req.path) await open(req.path);
      store.set("placementRequest", { pid: req.pid });
    } catch (e) {
      toast(`${basename(req.path)} cannot be opened: ${e.message}`, { error: true });
    }
  }, { immediate: false });

  // a model opened with --open is already loaded server-side
  api.get("/api/model/architecture").then(async (arch) => {
    const tensors = await api.get("/api/model/tensors");
    store.set("tensors", tensors);
    store.set("tensorIndex", new Map(tensors.map((t) => [t.name, t])));
    store.set("layer", 0);
    show(true);
    store.set("model", arch);
  }).catch(() => { /* nothing open yet */ });
}

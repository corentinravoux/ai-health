// What is wrong, the worst first, each with what to do. What is only worth
// knowing (level "info") is said in the sentence about the model.
import { store } from "../store.js";
import { h, sign, words } from "../ui.js";

export function mount(root) {
  let said = "";
  store.on("sample", (sample) => {
    const ws = (sample.warnings || []).filter((w) => w.level !== "info");
    const key = JSON.stringify(ws);
    if (key === said) return;
    said = key;
    root.hidden = ws.length === 0;
    root.replaceChildren(...ws.map((w) => h("li", { class: w.level === "danger" ? "bad-one" : "warning", role: w.level === "danger" ? "alert" : null },
      sign(w.level === "danger" ? "bad" : "warning"),
      h("div", {}, words(w.text), w.hint ? h("small", {}, words(w.hint)) : ""))));
  });
}

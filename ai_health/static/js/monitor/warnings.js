// Warnings, most severe first, each with what to do about it.
import { store } from "../store.js";
import { h } from "../ui.js";

// Barlow draws "--" as one long dash: what is to be typed takes the font of the numbers.
const options = (text) => text.split(/((?<!\S|\()--?[a-z][\w-]*|(?<=\()--?[a-z][\w-]*)/).map((part) =>
  part.startsWith("-") ? h("span", { class: "num" }, part) : part);

export function mount(root) {
  store.on("sample", (sample) => {
    const ws = sample.warnings || [];
    root.hidden = ws.length === 0;
    root.replaceChildren(...ws.map((w) => h("div", { class: "warning", "data-level": w.level, role: w.level === "danger" ? "alert" : null },
      h("i"), h("div", {}, w.text), w.hint ? h("div", { class: "hint" }, ...options(w.hint)) : "")));
  });
}

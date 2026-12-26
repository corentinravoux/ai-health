// No model is open: give a GGUF file (path, system dialog, drop, recent, found).
import { api } from "../api.js";
import { h } from "../ui.js";
import { basename, bytes, capital } from "../format.js";

export function mount(root, { onOpen }) {
  const input = h("input", { class: "look-field", type: "text", placeholder: "/home/you/models/model.gguf", "aria-label": "Path of a .gguf file", spellcheck: "false" });
  const status = h("p", { class: "status", role: "status", hidden: true });
  const recent = h("div");
  const found = h("div");
  const pickBtn = h("button", { class: "look-button", hidden: true }, "Choose a file…");
  const openBtn = h("button", { class: "look-button main" }, "Open");
  root.append(
    h("header", { class: "look-head" }, h("h1", { class: "look-title" }, "Which model?")),
    h("p", { class: "lead" }, "See how a model is built, look at the numbers in each of its tensors, and learn what fits on the graphics card."),
    h("div", { class: "row" }, input, openBtn, pickBtn),
    h("p", { class: "look-muted" }, "Or drop a .gguf file on this page. Only its first part is read; the numbers come one tensor at a time, when you ask for them."),
    status,
    h("div", { class: "files" },
      h("section", {}, h("h2", { class: "look-section" }, "Recent"), recent),
      h("section", {}, h("h2", { class: "look-section" }, "Found on this computer"), found)));

  const say = (...what) => { status.hidden = false; status.replaceChildren(...what); };
  const go = async (path) => {
    if (!path) return;
    say(h("span", { class: "look-muted" }, `Reading ${basename(path)}…`));
    try {
      await onOpen(path);
      status.hidden = true;
      input.classList.remove("wrong");
    } catch (e) {
      say(h("span", { class: "bad" }, capital(e.message)));
      input.classList.add("wrong");
    }
  };
  openBtn.onclick = () => go(input.value.trim());
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") go(input.value.trim()); });
  input.addEventListener("input", () => input.classList.remove("wrong"));

  const enablePicker = () => {
    if (window.pywebview?.api?.pick_gguf) {
      pickBtn.hidden = false;
      pickBtn.onclick = async () => { const p = await window.pywebview.api.pick_gguf(); if (p) { input.value = p; go(p); } };
    }
  };
  enablePicker();
  addEventListener("pywebviewready", enablePicker);
  window.aiHealthDropped = (p) => { input.value = p; go(p); };
  root.addEventListener("dragover", (e) => { e.preventDefault(); root.classList.add("over"); });
  root.addEventListener("dragleave", (e) => { if (!root.contains(e.relatedTarget)) root.classList.remove("over"); });
  root.addEventListener("drop", (e) => {
    e.preventDefault();
    root.classList.remove("over");
    // In the desktop window the native handler reports the real path; a plain
    // browser does not expose it, so ask for the path instead.
    setTimeout(() => { if (!input.value) say("A browser does not tell where a dropped file is. Paste its path instead."); }, 300);
  });

  const list = (el, items, none) => {
    el.replaceChildren(...(items.length ? items.map((f) => h("button", { class: "file", onclick: () => go(f.path), title: f.path, disabled: f.exists === false },
      h("span", {}, basename(f.path)), h("span", { class: "numbers" }, f.exists === false ? "no longer there" : bytes(f.bytes))))
      : [h("p", { class: "look-muted" }, none)]));
  };
  const refresh = async () => {
    try {
      const f = await api.get("/api/model/files");
      list(recent, f.recent, "The models you open appear here.");
      list(found, f.found, `No .gguf file in ${f.search_dirs.slice(0, 2).join(" or ")}.`);
    } catch (e) {
      list(recent, [], e.message);
    }
  };
  refresh();
  return { refresh };
}

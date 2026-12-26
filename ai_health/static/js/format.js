// Numbers as the pages write them. Unknown is always "–". A GB is 1024³ bytes,
// as graphics cards and memory are sold; between a number and its unit, a space
// that never breaks.
const DASH = "–";
const NB = "\u00a0";
const known = (x) => x !== null && x !== undefined && Number.isFinite(x);

export function bytes(n, digits = 1) {
  if (!known(n)) return DASH;
  if (n === 0) return "0";
  const units = ["B", "KB", "MB", "GB", "TB"];
  let i = 0;
  let v = Math.abs(n);
  while (v >= 1000 && i < units.length - 1) { v /= 1024; i++; }
  return `${(n < 0 ? -v : v).toFixed(i === 0 || v >= 100 ? 0 : digits)}${NB}${units[i]}`;
}
export function gb(n, digits = 1) { return known(n) ? (n / 2 ** 30).toFixed(digits) : DASH; }
export function rate(x) { return known(x) ? (x >= 10 ? num(x) : x.toFixed(1)) : DASH; }
export function pct(x, digits = 0) { return known(x) ? `${x.toFixed(digits)}${NB}%` : DASH; }
export function num(n) {
  if (!known(n)) return DASH;
  return Math.round(n).toString().replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}
export function params(n) {
  if (!known(n)) return DASH;
  if (n >= 1e9) return `${(n / 1e9).toFixed(n >= 1e10 ? 1 : 2)} billion`;
  if (n >= 1e6) return `${(n / 1e6).toFixed(1)} million`;
  return num(n);
}
export function sci(x) {
  if (!known(x)) return DASH;
  const a = Math.abs(x);
  const s = a !== 0 && (a < 1e-3 || a >= 1e4) ? x.toExponential(2) : x.toFixed(a < 0.1 ? 4 : 3);
  return s.replace("-", "−");
}
export function shape(s) { return Array.isArray(s) ? s.map(num).join(" × ") : DASH; }
export function basename(p) { return p ? String(p).split("/").pop() : DASH; }

const WORDS = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
export function word(n) { return WORDS[n] ?? num(n); }
export function capital(s) { return s.charAt(0).toUpperCase() + s.slice(1); }
export function clock(t, seconds = true) {
  return new Date(t * 1000).toLocaleTimeString("en-GB", { hour: "2-digit", minute: "2-digit", ...(seconds ? { second: "2-digit" } : {}) });
}
export function ago(s) {
  if (s < 55) return `${Math.round(s)} seconds ago`;
  const m = Math.max(1, Math.round(s / 60));
  const w = { 1: "one", 5: "five", 15: "fifteen" }[m] || word(m);
  return `${w} minute${m > 1 ? "s" : ""} ago`;
}

// "Qwen3-4B-Q4_K_M.gguf" -> "Qwen3 4B"; the type of the numbers is said elsewhere.
export function modelName(file) {
  if (!file) return DASH;
  if (/^[\w.[\]:-]+:\d+$/.test(file)) return file;  // a server known only by its address
  const s = basename(file).replace(/\.gguf$/i, "").replace(/-\d{5}-of-\d{5}$/, "")
    .replace(/[-.](?:UD-)?(?:I?Q\d\w*|B?F16|F32)$/i, "");
  return s.replace(/[-_]+/g, " ").trim() || file;
}
export { DASH, known };

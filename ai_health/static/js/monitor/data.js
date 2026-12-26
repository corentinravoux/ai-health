// Derive the numbers the page shows from a raw sample.
export function gpu0(sample) {
  return sample?.gpu?.devices?.[0] || null;
}

// Aggregate throughput over all servers: summed while generating.
export function throughput(sample) {
  const servers = sample?.servers || [];
  let gen = null, busy = 0, source = "none";
  for (const s of servers) {
    const t = s.throughput || {};
    if (t.source && t.source !== "none") source = t.source;
    if (t.busy) {
      busy++;
      if (t.gen_tps != null) gen = (gen || 0) + t.gen_tps;
    }
  }
  // the speed of the last answer, said when idle
  let last = null;
  for (const s of servers) if (s.throughput?.gen_tps != null) last = (last || 0) + s.throughput.gen_tps;
  return { gen, busy, source, last, n: servers.length };
}

// What holds the memory of the card, llama.cpp first. The bytes come from this
// card's own list; the list over all cards only gives names and who is llama.cpp.
export function holders(sample) {
  const g = gpu0(sample);
  if (!g) return [];
  const info = new Map((sample.vram_holders || []).map((x) => [x.pid, x]));
  const out = [];
  let known = 0;
  for (const p of g.processes || []) {
    if (!p.used_bytes) continue;
    known += p.used_bytes;
    const x = info.get(p.pid) || {};
    out.push({ pid: p.pid, name: x.name || `process ${p.pid}`, bytes: p.used_bytes, kind: x.is_llama ? "llama" : "other" });
  }
  out.sort((a, b) => (a.kind === b.kind ? b.bytes - a.bytes : a.kind === "llama" ? -1 : 1));
  if (g.mem_used > known) out.push({ name: "Driver, and what has no name", bytes: g.mem_used - known, kind: "driver" });
  return out;
}

export function series(sample) {
  const g = gpu0(sample);
  const sys = sample?.system || {};
  const tp = throughput(sample);
  return {
    t: sample.t,
    gen: tp.n === 0 || tp.source === "none" ? null : tp.busy ? (tp.gen ?? 0) : 0,
    gpu: g ? g.util_gpu : null,
    cpu: sys.cpu_percent ?? null,
    vram: g ? g.mem_used : null,
    model: g ? holders(sample).reduce((a, x) => a + (x.kind === "llama" ? x.bytes : 0), 0) : null,
    ram: sys.ram_used ?? null,
    swap: sys.swap_used ?? null,
  };
}

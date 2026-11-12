// Checks the browser network against PyTorch on recorded positions: every input, the move chances, the forecasts and
// the deal scores (node web/test.mjs [f32|f16]).
import { readFileSync } from "node:fs";
const PLAY = "/Users/veenaummadisetty/Desktop/veena-u.github.io/public/embeds/catan/play/";
const net = await import(PLAY + "net.js");
const precision = process.argv[2] || "f32";
const T = net.boardTables(JSON.parse(readFileSync(PLAY + "tables.json")));
const f32 = b64 => new Float32Array(Uint8Array.from(Buffer.from(b64, "base64")).buffer);
for (const name of ["2p", "4p"]) {
  const manifest = JSON.parse(readFileSync(PLAY + `weights-${name}.json`));
  const raw = precision === "f32" ? readFileSync(new URL(`./tests/weights-${name}-f32.bin`, import.meta.url)) : readFileSync(PLAY + `weights-${name}.bin`);
  const W = net.loadWeights(manifest, raw.buffer.slice(raw.byteOffset, raw.byteOffset + raw.byteLength), precision);
  const G = JSON.parse(readFileSync(new URL(`./tests/golden-${name}.json`, import.meta.url)));
  const obs = Buffer.from(G.obs, "base64"), masks = Buffer.from(G.masks, "base64"), B = 387;
  const ref = Object.fromEntries(["hexes", "vertices", "edges", "globals", "players", "resources", "logProbs", "values", "summary", "stop", "cards"].map(k => [k, f32(G[k])]));
  const worst = {}, note = (k, a, b) => { const d = Math.abs(a - b); if (!(worst[k] >= d)) worst[k] = d; };
  let argmaxSame = 0, legalChecked = 0, maxProbDiff = 0;
  const n = Math.min(G.n, 120);
  for (let i = 0; i < n; i++) {
    const o = obs.subarray(i * B, (i + 1) * B), mask = Array.from(masks.subarray(i * 257, (i + 1) * 257), Boolean);
    const d = net.decode(o, T);
    [["hexes", d.hexes], ["vertices", d.vertices], ["edges", d.edges], ["globals", [d.globals]], ["players", net.players(o, d.P)],
     ["resources", net.resources(o, d.P, T, d.terrain, d.tokens)]].forEach(([k, rows]) => {
      const fl = rows.flat(), per = fl.length;
      fl.forEach((v, j) => note(k, v, ref[k][i * per + j]));
      if (fl.length * G.n !== ref[k].length) worst[k + " size"] = `${fl.length} vs ${ref[k].length / G.n}`;
    });
    const out = net.forward(W, T, o, mask);
    let bj = -1, bt = -1;
    for (let a = 0; a < 257; a++) if (mask[a]) {
      const r = ref.logProbs[i * 257 + a]; note("logProbs", out.logProbs[a], r);
      maxProbDiff = Math.max(maxProbDiff, Math.abs(Math.exp(out.logProbs[a]) - Math.exp(r)));
      if (bj < 0 || out.logProbs[a] > out.logProbs[bj]) bj = a;
      if (bt < 0 || r > ref.logProbs[i * 257 + bt]) bt = a;
    }
    argmaxSame += bj === bt; legalChecked++;
    out.values.forEach((v, s) => note("values", v, ref.values[i * 4 + s]));
    out.summary.forEach((v, j) => note("summary", v, ref.summary[i * 128 + j]));
    const counts = G.counts.slice(i * 5, i * 5 + 5), hand = Array.from(o.subarray(222, 227));
    const ds = net.dealScores(W, out.summary, out.goods, G.counter[i], counts, hand);
    note("stop", ds.stop, ref.stop[i]);
    ds.cards.forEach((v, j) => note("cards", v, ref.cards[i * 10 + j]));
  }
  console.log(name, precision, `${n} positions`, Object.fromEntries(Object.entries(worst).map(([k, v]) => [k, typeof v === "number" ? +v.toExponential(2) : v])),
              `top move agrees ${argmaxSame}/${legalChecked}, largest chance difference ${(100 * maxProbDiff).toFixed(3)}%`);
}

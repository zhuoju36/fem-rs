// WASM 侧性能基准：与 native 共用同一套模型生成器与求解器，逐项对比。
//
//   node scripts/bench-wasm.mjs            # 直接法
//   node scripts/bench-wasm.mjs --iterative # AMG-PCG（默认光滑聚合粗化）
//
// 输出 CSV，并打印进程峰值 RSS（包含 wasm 线性内存）。

import { benchEx } from "../crates/fem-wasm/pkg/femrs.js";

const ITERATIVE = process.argv.includes("--iterative");
const COARSENING = process.argv.includes("--rs") ? "rs" : "sa";

const SUITES = [
  ["truss-chain", [1000, 10000, 100000]],
  ["truss-grid", [20, 50, 100, 150]],
  ["frame-grid", [20, 50, 100, 150]],
  ["frame3d-grid", [10, 20, 30, 40]],
];

const tag = ITERATIVE ? `iter-${COARSENING}` : "direct";
console.log(`# solver=${tag}`);
console.log(
  [
    "kind".padEnd(14),
    "n".padStart(7),
    "dofs".padStart(9),
    "nnz".padStart(10),
    "asm(ms)".padStart(10),
    "num(ms)".padStart(11),
    "tot(ms)".padStart(11),
    "iters".padStart(7),
    "rss(MB)".padStart(9),
  ].join("")
);

const rows = [];
for (const [kind, sizes] of SUITES) {
  for (const n of sizes) {
    const t0 = performance.now();
    let line;
    try {
      line = benchEx(kind, n, ITERATIVE, COARSENING);
    } catch (e) {
      console.log(
        kind.padEnd(14),
        String(n).padStart(7),
        "失败:",
        String(e).slice(0, 90)
      );
      rows.push({ kind, n, error: String(e).slice(0, 120) });
      continue;
    }
    const wall = performance.now() - t0;
    const f = line.split(",");
    const rss = process.memoryUsage().rss / 1048576;
    console.log(
      [
        f[0].padEnd(14),
        f[1].padStart(7),
        f[2].padStart(9),
        f[3].padStart(10),
        f[5].padStart(10),
        f[7].padStart(11),
        f[9].padStart(11),
        String(f[10]).padStart(7),
        rss.toFixed(0).padStart(9),
      ].join("")
    );
    rows.push({
      kind,
      n,
      dofs: +f[2],
      nnz: +f[3],
      asm: +f[5],
      num: +f[7],
      total: +f[9],
      iters: +f[10],
      rss,
      wall,
    });
  }
}

console.log("\n--- JSON ---");
console.log(JSON.stringify({ solver: tag, rows }));

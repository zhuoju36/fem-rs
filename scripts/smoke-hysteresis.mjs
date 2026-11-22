// **集中塑性铰滞回（循环加载）的 wasm 端到端冒烟测试**（node）。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-hysteresis.mjs
//
// 覆盖：
//   1. `solveNonlinearIncremental`（暖启动）能从上一构形出发逐点驱动**等幅
//      三角波**位移控制，跑通 2 个完整循环；
//   2. 每半循环的峰值侧向力相同（稳定滞回环，无额外硬化/软化）；
//   3. 每个完整循环的耗散能（∮V·dδ 的数值积分）为正、逐循环稳定，且与
//      解析 `4·My·θ_p,max` 同量级；
//   4. 卸载到 δ = 0 时仍有残余侧向力（真正的滞回，不是原路返回）。
//
// 说明：本脚本用采样点的梯形积分估计 ∮V·dδ，采样密度（每半循环 400 点）
// 带来 ~1e-3 量级的积分误差；精确到 1e-6 的能量核对在 Rust 测试
// `crates/fem-core/tests/frame3d_hysteresis.rs` 里完成（那里能读到每个铰的
// 精确累计塑性耗散能 `HingeState::plastic_work`）。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;
function ok(name, pass, detail = "") {
  console.log(`${pass ? "ok  " : "FAIL"} ${name}${detail ? "：" + detail : ""}`);
  if (!pass) failures++;
}
function checkRel(name, actual, expected, tol) {
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);
  ok(
    name,
    rel <= tol,
    `实际 ${actual.toExponential(9)}，期望 ${expected.toExponential(9)}，相对误差 ${rel.toExponential(2)}`,
  );
}

// ---------------------------------------------------------------------------
// 公共参数：单根悬臂柱（柱底固定、柱顶横向位移控制）
// ---------------------------------------------------------------------------
const E = 200e9;
const NU = 0.3;
const A = 0.012;
const IY = 1.2e-4;
const IZ = 1.2e-4;
const JJ = 2.0e-4;
const G = E / (2 * (1 + NU));
const AS = (5 / 6) * A;
const H = 4.0;
const MY = 1.0e5;
const ALPHA = 0.02;

const hingeStiffness = (l) => {
  const phi = (12 * E * IZ) / (G * AS * l * l);
  return ((4 + phi) * E * IZ) / (l * (1 + phi));
};
const elasticTip = (p, l) => (p * l ** 3) / (3 * E * IZ) + (p * l) / (G * AS);

// 峰值弯矩 = 1.5 My 对应的柱顶位移（双线性骨架：弹性 + θ_p·H）
const KE = hingeStiffness(H);
const P_PEAK = (1.5 * MY) / H;
const THETA_P_SK = (1.5 * MY - MY) / (ALPHA * KE);
const DMAX = elasticTip(P_PEAK, H) + THETA_P_SK * H;

// 等幅三角波：初始加载 + 2 个完整循环（每半循环 n 个采样点）
const N = 400;
const targets = [];
for (let i = 1; i <= N; i++) targets.push((DMAX * i) / N); // 0 → +dmax
for (let i = 1; i <= N; i++) targets.push(DMAX * (1 - (2 * i) / N)); // +dmax → −dmax
for (let i = 1; i <= N; i++) targets.push(-DMAX + (2 * DMAX * i) / N); // −dmax → +dmax
for (let i = 1; i <= N; i++) targets.push(DMAX * (1 - (2 * i) / N)); // +dmax → −dmax
for (let i = 1; i <= N; i++) targets.push(-DMAX + (2 * DMAX * i) / N); // −dmax → +dmax

console.log("=== 集中塑性铰等幅循环（wasm solveNonlinearIncremental）===");
console.log(`  柱高 H = ${H} m，K_e = ${KE.toExponential(6)} N·m/rad`);
console.log(
  `  目标：峰值弯矩 1.5 My = ${(1.5 * MY).toExponential(3)} N·m，` +
    `柱顶位移幅值 δmax = ${DMAX.toExponential(6)} m`,
);

const m = new FemModel(6);
m.addNode(1, 0, 0, 0);
m.addNode(2, 0, 0, H);
// i 端局部 z 的塑性弯矩 = mz_i；其余给大值（永不屈服）
m.addFrame3DPlastic(1, 1, 2, E, A, IY, IZ, JJ, NU, 1e12, MY, 1e12, 1e12, ALPHA);
m.fixNode(1, [0, 1, 2, 3, 4, 5]);
m.prescribeNode(2, 0, 0.0);

// 逐点驱动：每次从上一收敛构形暖启动，只推进到下一个目标位移
const path = []; // [δ, V]，V = 指定位移自由度上的反力（侧向力）
for (const d of targets) {
  m.prescribeNode(2, 0, d);
  const r = m.solveNonlinearIncremental(1, 60, 1e-10);
  if (!r.converged) {
    failures++;
    console.log(`FAIL 载荷子步未收敛：δ = ${d}`);
    break;
  }
  path.push([d, r.reactions[6]]);
}

// ---------------------------------------------------------------------------
// 峰值力 / 耗散能
// ---------------------------------------------------------------------------
const peakOf = (s, e) => {
  let p = 0;
  for (let i = s; i <= e; i++) p = Math.max(p, Math.abs(path[i][1]));
  return p;
};
const areaOf = (s, e) => {
  let a = 0;
  for (let i = s + 1; i <= e; i++) {
    const [d0, v0] = path[i - 1];
    const [d1, v1] = path[i];
    a += 0.5 * (v0 + v1) * (d1 - d0);
  }
  return a;
};

// 半循环区间：seg k 覆盖 path[k*N-1 .. (k+1)*N-1]（k = 0..4）
const halfPeaks = [];
for (let k = 0; k <= 4; k++) {
  const s = Math.max(0, k * N - 1);
  const e = Math.min(path.length - 1, (k + 1) * N - 1);
  halfPeaks.push(peakOf(s, e));
}
console.log("\n每半循环峰值侧向力：");
for (let k = 1; k <= 4; k++) {
  console.log(
    `  半循环 ${k}：|V|max = ${halfPeaks[k].toExponential(9)} N` +
      `（M = ${(halfPeaks[k] * H).toExponential(6)} N·m = ${(
        (halfPeaks[k] * H) /
        MY
      ).toFixed(6)} My）`,
  );
}

// 稳态整循环：cycle 1 = seg1 + seg2，cycle 2 = seg3 + seg4
const w1 = areaOf(N - 1, 3 * N - 1);
const w2 = areaOf(3 * N - 1, 5 * N - 1);
const mPeak = halfPeaks[1] * H;
const thetaPMax = Math.max(0, (mPeak - MY) / (ALPHA * KE));
const wAnalytic = 4 * MY * thetaPMax;

console.log("\n每循环耗散能（∮V·dδ，梯形积分）：");
console.log(`  第 1 个循环：${w1.toExponential(9)} J`);
console.log(`  第 2 个循环：${w2.toExponential(9)} J`);
console.log(
  `  解析 4·My·θ_p,max = ${wAnalytic.toExponential(9)} J（θ_p,max = ${thetaPMax.toExponential(6)} rad）`,
);

checkRel("峰值侧向力 = 1.5 My / H", halfPeaks[1], P_PEAK, 1e-6);
for (let k = 2; k <= 4; k++) {
  checkRel(`半循环 ${k} 峰值 = 半循环 1（稳定）`, halfPeaks[k], halfPeaks[1], 1e-6);
}
checkRel("第 2 循环耗散能 = 第 1 循环（稳定）", w2, w1, 1e-3);
ok("耗散能为正", w1 > 0, `${w1.toExponential(6)} J`);
checkRel("耗散能与解析 4·My·θ_p,max 一致（采样积分 ~1e-3）", w1, wAnalytic, 1e-2);

// 卸载到 δ = 0 时的残余侧向力（滞回：不走原路返回）
const zeroIdx = N + Math.floor(N / 2) - 1; // 第 2 半循环中 δ = 0 的采样点
const residual = path[zeroIdx][1];
console.log(
  `\n卸载到 δ = ${path[zeroIdx][0].toExponential(3)} m 时残余侧向力 V = ${residual.toExponential(6)} N` +
    `（初始加载到同一 δ 时 V ≈ ${path[Math.floor(N / 2) - 1][1].toExponential(6)} N）`,
);
ok(
  "卸载到 δ=0 时有非零残余力（真实滞回环）",
  Math.abs(residual) > 1e-3 * Math.abs(P_PEAK),
  `${residual.toExponential(6)} N`,
);

console.log(
  failures === 0
    ? "\n全部通过：wasm 循环加载（滞回）路径可用。"
    : `\n${failures} 项失败。`,
);
if (failures !== 0) process.exit(1);

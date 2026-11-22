// 弧长法 wasm 冒烟测试（node）：**Williams 翻转架的完整路径**。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-arc-length.mjs
//
// 这个脚本验证的是"弧长法真的走完了载荷-位移曲线"，而不是"能算出一个数"：
//
//   1. **参考极限点**：用位移控制（prescribeNode + solveNonlinear）扫出 P_first；
//      这是 native 基准 `tests/nonlinear_benchmarks.rs` 的同一套做法；
//   2. **弧长法路径**：参考荷载 = P_first（λ=1 即极限点），solveArcLength 应
//      完整追踪：λ 上升 → 极限点 → **下降段**（λ 甚至反号）→ 二次上升；
//   3. **扁平化接口自洽**：pointCount / dofsPerPoint / loadFactors /
//      displacements / displacementNorms / arcLengths / negativePivots 的形状与
//      数值关系；末态 CSR 端力三件套；
//   4. **连续性**：相邻点的弧长增量有界（不"静默跳支"）；λ 在极限点后下降；
//   5. **与位移控制对拍**：弧长法的极限荷载与位移控制的 P_first 一致（<5%）；
//      极限点位移一致（<10%）。
//
// 几何/材料/约束与 native 的 `build_toggle_3d` 一致：半跨 1.5 m、矢高 0.15 m、
// 矩形截面 80×30 mm、E=200 GPa，3D 共旋梁柱单元、平面外自由度全固定。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;
function ok(name, pass, detail = "") {
  console.log(`${pass ? "ok  " : "FAIL"} ${name}${detail ? "：" + detail : ""}`);
  if (!pass) failures++;
}
const rel = (a, b) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-300);

// ============================================================================
// 建模：Williams 翻转架（3D 共旋单元，平面内 2D 行为）
// ============================================================================
const HALF_SPAN = 1.5;
const RISE = 0.15;
const E = 200e9;
const B = 0.08;
const D = 0.03;
const AREA = B * D;
const I = (B * D ** 3) / 12;
const N = 4; // 每半跨单元数（共 2N 个单元）

/** 节点表：0..N 左支座→顶点，N+1..2N 顶点→右支座（与 native toggle_nodes 一致）。 */
function nodes() {
  const list = [];
  for (let k = 0; k <= N; k++) {
    const f = k / N;
    list.push([-HALF_SPAN * (1 - f), RISE * f]);
  }
  for (let k = 1; k <= N; k++) {
    const f = k / N;
    list.push([HALF_SPAN * f, RISE * (1 - f)]);
  }
  return list;
}

/** 顶点节点号（1 基）与它在 ndf=6 下的竖向自由度下标。 */
const APEX_ID = N + 1;
const APEX_DOF = N * 6 + 1; // 位置 N（0 基）× 6 + comp 1

function buildToggle() {
  const m = new FemModel(6);
  const ns = nodes();
  ns.forEach(([x, y], i) => m.addNode(i + 1, x, y, 0));
  const right = ns.length; // 右支座节点号（1 基）
  let eid = 1;
  for (let k = 0; k < ns.length - 1; k++) {
    // addFrame3DCorotational(id, n1, n2, e, a, iy, iz, j)
    m.addFrame3DCorotational(eid++, k + 1, k + 2, E, AREA, I, I, I);
  }
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);
  m.fixNode(right, [0, 1, 2, 3, 4, 5]);
  m.fixNode(APEX_ID, [0, 2, 3, 4]); // 对称 + 平面外
  for (let id = 2; id <= right - 1; id++) {
    if (id === APEX_ID) continue;
    m.fixNode(id, [2, 3, 4]);
  }
  return m;
}

// ============================================================================
// 1. 位移控制扫出 P_first（与 native 基准同做法：逐点 prescribeNode）
// ============================================================================
function sweepFirstLimit() {
  const W_MAX = 0.12; // 极限点约在 0.04 m
  const SAMPLES = 240;
  let pFirst = -Infinity;
  let uFirst = 0;
  const path = [];
  for (let k = 1; k <= SAMPLES; k++) {
    const w = (W_MAX * k) / SAMPLES;
    const m = buildToggle();
    m.prescribeNode(APEX_ID, 1, -w);
    const r = m.solveNonlinear(1, 40, 1e-10);
    if (!r.converged) continue;
    // 指定自由度上的所需外荷载（向下为正）= −反力
    const p = -r.reactions[APEX_DOF];
    path.push([w, p]);
    if (p > pFirst) {
      pFirst = p;
      uFirst = w;
    }
  }
  return { pFirst, uFirst, path };
}

// ============================================================================
// 2. 弧长法：完整路径
// ============================================================================
console.log("=== Williams 翻转架（3D 共旋，8 单元）弧长法 ===");
const ref = sweepFirstLimit();
ok(
  "1. 位移控制扫出参考极限点",
  Number.isFinite(ref.pFirst) && ref.pFirst > 0,
  `P_first = ${ref.pFirst.toExponential(6)} N @ u = ${ref.uFirst.toFixed(5)} m（${ref.path.length} 个采样）`
);

const m = buildToggle();
m.addLoad(APEX_ID, 1, -ref.pFirst); // 参考荷载：λ=1 即极限点
const t0 = Date.now();
const r = m.solveArcLength(120, 50, 1e-10, 0.05);
const ms = Date.now() - t0;

const P = Array.from(r.loadFactors);
const U = Array.from(r.displacements);
const NORM = Array.from(r.displacementNorms);
const NP = Array.from(r.negativePivots);
const IT = Array.from(r.pointIterations);
const DS = Array.from(r.arcLengths);
const ndof = r.dofsPerPoint;
const np = r.pointCount;

console.log(
  `  弧长法：converged=${r.converged} steps=${r.steps} points=${np} iters=${r.iterations} ` +
    `ψ=${r.arcScale.toExponential(4)} Δs₀=${r.initialRadius.toExponential(4)} ` +
    `failed=${r.failedAttempts} retried=${r.retriedSteps} ${ms} ms`
);
if (r.failure !== undefined) console.log(`  failure: ${r.failure}`);

// ---- 3. API 形状 ----
ok(
  "3. 路径数组形状自洽",
  r.converged &&
    np === r.steps + 1 &&
    P.length === np &&
    NORM.length === np &&
    NP.length === np &&
    IT.length === np &&
    DS.length === r.steps &&
    U.length === np * ndof,
  `points=${np}，dofsPerPoint=${ndof}，displacements=${U.length}，arcLengths=${DS.length}`
);
ok(
  "3. 初始点 = 未变形状态（λ=0、u=0）",
  P[0] === 0 && NORM[0] === 0 && U.slice(0, ndof).every((v) => v === 0),
  `λ₀=${P[0]}，‖u₀‖=${NORM[0]}`
);
// 末态完整结果 = 路径最后一行
{
  const fd = Array.from(r.finalDisplacements);
  const lastRow = U.slice((np - 1) * ndof);
  let maxDiff = 0;
  for (let i = 0; i < ndof; i++) maxDiff = Math.max(maxDiff, Math.abs(fd[i] - lastRow[i]));
  ok("3. finalDisplacements = 路径末行", maxDiff === 0, `max|Δ| = ${maxDiff}`);
}
// 末态 CSR 端力
{
  const ids = Array.from(r.elementIds);
  const off = Array.from(r.elementForceOffsets);
  const vals = Array.from(r.elementForces);
  const okShape =
    ids.length === 2 * N &&
    off.length === 2 * N + 1 &&
    off[0] === 0 &&
    off[2 * N] === vals.length &&
    ids.every((_, i) => off[i + 1] - off[i] === 12);
  ok("3. 末态端力 CSR 三件套自洽", okShape, `ids=${ids.length}，values=${vals.length}`);
}

// ---- 4. 路径形状：极限点 → 下降段 → 二次上升 ----
const apexDisp = (k) => -U[k * ndof + APEX_DOF]; // 向下为正
// 首个局部极大（λ 的峰）
let peak = 0;
for (let k = 1; k < np; k++) {
  const up = P[k] > P[k - 1];
  const down = k + 1 < np && P[k + 1] < P[k];
  if (up && down) {
    peak = k;
    break;
  }
}
ok("4. 找到载荷极限点（离散点）", peak > 0, `第 ${peak} 点：λ=${P[peak].toFixed(6)}，u=${apexDisp(peak).toFixed(5)} m`);
// 三点二次插值（与 native 测试同口径）
function limitEstimate(k) {
  if (k <= 0 || k + 1 >= np) return [P[k], apexDisp(k)];
  const u0 = apexDisp(k - 1), u1 = apexDisp(k), u2 = apexDisp(k + 1);
  const l0 = P[k - 1], l1 = P[k], l2 = P[k + 1];
  const d01 = u1 - u0, d12 = u2 - u1, d02 = u2 - u0;
  if (Math.abs(d01) < 1e-300 || Math.abs(d12) < 1e-300 || Math.abs(d02) < 1e-300) return [l1, u1];
  const a = ((l2 - l1) / d12 - (l1 - l0) / d01) / d02;
  if (!(a < 0)) return [l1, u1];
  const b = (l1 - l0) / d01 - a * (u0 + u1);
  const us = -b / (2 * a);
  const c = l0 - a * u0 * u0 - b * u0;
  const ls = a * us * us + b * us + c;
  if (!Number.isFinite(ls) || us < u0 || us > u2) return [l1, u1];
  return [ls, us];
}
const [lamPeak, uPeak] = limitEstimate(peak);

ok(
  "4. 弧长法极限点 = 位移控制的 P_first（<5%）",
  rel(lamPeak * ref.pFirst, ref.pFirst) < 0.05,
  `λ*=${lamPeak.toFixed(6)}，P=${(lamPeak * ref.pFirst).toExponential(6)} N vs ${ref.pFirst.toExponential(6)} N`
);
ok(
  "4. 极限点位移与位移控制一致（<10%）",
  rel(uPeak, ref.uFirst) < 0.1,
  `u*=${uPeak.toFixed(6)} m vs ${ref.uFirst.toFixed(6)} m`
);

let lamMinAfter = Infinity, kMin = peak;
for (let k = peak + 1; k < np; k++) {
  if (P[k] < lamMinAfter) {
    lamMinAfter = P[k];
    kMin = k;
  }
}
ok(
  "4. 极限点之后 λ 显著下降（下降段）",
  lamMinAfter < 0.5,
  `λ 从 ${P[peak].toFixed(5)} 降到 ${lamMinAfter.toFixed(5)}（${(100 * lamMinAfter).toFixed(1)}% P_first）`
);
ok(
  "4. λ 越过 0（远分支在极限点后先卸载）",
  lamMinAfter < 0,
  `λ_min = ${lamMinAfter.toFixed(5)}`
);
// u=0.2 m 处 λ 必须远低于峰值
{
  let best = kMin, bestD = Infinity;
  for (let k = peak + 1; k < np; k++) {
    const d = Math.abs(apexDisp(k) - 0.2);
    if (d < bestD) {
      bestD = d;
      best = k;
    }
  }
  ok(
    "4. u=0.2 m 处 λ < 0.2·λ_peak（与 native 基准同判据）",
    P[best] < 0.2 * P[peak],
    `u=${apexDisp(best).toFixed(4)} m 处 λ=${P[best].toFixed(4)}（峰值 ${P[peak].toFixed(4)}）`
  );
}
// 二次上升：下降段之后必须重新上升
{
  let lamMaxAfter = -Infinity;
  for (let k = kMin; k < np; k++) lamMaxAfter = Math.max(lamMaxAfter, P[k]);
  ok(
    "4. 下降段之后二次上升",
    lamMaxAfter > 2 * Math.abs(lamMinAfter),
    `λ_max(尾段) = ${lamMaxAfter.toFixed(4)} vs λ_min = ${lamMinAfter.toFixed(4)}`
  );
}

// ---- 5. 连续性：不静默跳支 ----
{
  let maxRatio = 0;
  let prevInc = 0;
  let bad = 0;
  let minAch = Infinity;
  let maxAch = 0;
  for (let k = 1; k < np; k++) {
    let du2 = 0;
    for (let i = 0; i < ndof; i++) {
      const d = U[k * ndof + i] - U[(k - 1) * ndof + i];
      du2 += d * d;
    }
    const dlam = P[k] - P[k - 1];
    const inc = Math.sqrt(du2 + r.arcScale * r.arcScale * dlam * dlam);
    const ach = inc / DS[k - 1];
    minAch = Math.min(minAch, ach);
    maxAch = Math.max(maxAch, ach);
    if (!(ach > 0.05 && ach < 2)) bad++;
    if (k >= 2 && prevInc > 0) maxRatio = Math.max(maxRatio, inc / prevInc);
    prevInc = inc;
  }
  ok(
    "5. 每个路径点都落在弧长球面上（达成率 ∈ [0.05, 2]）",
    bad === 0,
    `达成率 ∈ [${minAch.toFixed(3)}, ${maxAch.toFixed(3)}]`
  );
  ok("5. 相邻步长比 ≤ 4（没有一步跳到远处）", maxRatio <= 4, `max ratio = ${maxRatio.toFixed(3)}`);
}

// ---- 6. 稳定性诊断与跨 wasm 边界的尺寸 ----
ok(
  "6. negativePivots 长度 = pointCount（复用现有诊断）",
  NP.length === np && NP.every((v) => Number.isInteger(v) && v >= 0),
  `长度=${NP.length}`
);
ok(
  "6. 极限点后出现负主元（切线刚度不定）",
  NP.slice(peak + 1).some((v) => v > 0),
  `峰值后 negativePivots 最大 ${Math.max(...NP.slice(peak + 1))}`
);
ok("6. instabilityDetected 已置位", r.instabilityDetected === true, `${r.instabilityDetected}`);
ok(
  "6. 路径是扁平 Float64Array（不是小数组）",
  r.displacements instanceof Float64Array &&
    r.loadFactors instanceof Float64Array &&
    r.displacementNorms instanceof Float64Array,
  `displacements.length = ${U.length}（= ${np} × ${ndof}）`
);

// 采样打印
console.log("\n  采样（k, λ, u_apex m, ‖u‖, iters, negativePivots）：");
for (let k = 0; k < np; k += Math.max(1, Math.floor(np / 12))) {
  console.log(
    `   ${String(k).padStart(4)}  λ=${P[k].toFixed(6).padStart(11)}  u=${apexDisp(k).toFixed(6).padStart(10)}  ` +
      `‖u‖=${NORM[k].toExponential(3)}  it=${String(IT[k]).padStart(2)}  np=${NP[k]}`
  );
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
process.exit(failures === 0 ? 0 : 1);

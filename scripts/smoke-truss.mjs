// addTruss 空间维数语义 / ndf>3 模型的 wasm 端到端冒烟测试（Node）。
//
// 构建：
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
// 运行：
//   node scripts/smoke-truss.mjs
//
// 背景：旧版 addTruss 把**模型 ndf** 当作 Truss 的空间维数传入。ndf=6 时内核
// `Truss::tangent` 的 `dx = [f64; 3]` 在 i=3 越界 panic。修复后 wasm 只取
// `min(ndf, 3)` 个平动分量（与 addTrussCorotational 一致），ndim 的语义是
// **空间维数** 1/2/3（不是 ndf）。
//
// 断言：
//   1. ndf=6：桁架轴向刚度 u = PL/(EA)（1e-12），转角自由度被剔除（nSystemDofs=6）；
//   2. ndf=6：斜向 3D 桁架 u_x = P·L/(E·A·c_x²)；
//   3. ndf=2：2D 桁架行为不变（1e-12）；
//   4. ndf=3：3D 桁架行为不变（1e-12）；
//   5. 混合模型 frame3d + 交叉支撑：支撑端力只有轴力（沿杆轴、两端反号、与
//      N=EA·ε 自洽），框架柱仍有弯矩，整体反力平衡；
//   6. 错误路径：ndf=0 → INVALID_MODEL（不再 panic）；
//   7. ndf=6 的 addTrussCorotational 不 panic（同口径 min(ndf,3) 的回归）。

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
    `实际 ${actual.toExponential(9)}，期望 ${expected.toExponential(9)}，相对误差 ${rel.toExponential(2)}`
  );
}

function expectError(name, fn, code) {
  try {
    fn();
    ok(name, false, `应抛 ${code}，实际没有抛错`);
  } catch (e) {
    const msg = String(e.message ?? e);
    ok(name, msg.includes(code), msg.slice(0, 110));
  }
}

// 按单元号从扁平端力中取该单元的端力
function forcesOf(r, id) {
  const ids = r.elementIds;
  const off = r.elementForceOffsets;
  const f = r.elementForces;
  for (let i = 0; i < ids.length; i++) {
    if (ids[i] === id) return f.slice(off[i], off[i + 1]);
  }
  throw new Error(`缺少单元 ${id} 的端力`);
}

// ---- 1. ndf = 6（frame3d 体系）里的轴向桁架：u = PL/(EA) ----
{
  const [E, A, L, P] = [200e9, 0.01, 5.0, 1000.0];
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addTruss(1, 1, 2, E, A);
  m.fixNode(1, [0, 1, 2]);
  m.fixNode(2, [1, 2]);
  m.addLoad(2, 0, P);

  const r = m.solveStatic();
  checkRel("6DOF 轴向桁架 u = PL/(EA)", r.displacements[6], (P * L) / (E * A), 1e-12);
  checkRel("6DOF 支座反力 R_x = −P", r.reactions[0], -P, 1e-12);
  ok("6DOF 转角自由度被剔除（nSystemDofs = 6）", r.nSystemDofs === 6, `实际 ${r.nSystemDofs}`);
  ok(
    "6DOF 转角位移恒为 0",
    [3, 4, 5, 9, 10, 11].every((i) => r.displacements[i] === 0)
  );
}

// ---- 2. ndf = 6：斜向 3D 桁架，几何用满 x/y/z 三个坐标 ----
{
  const [E, A, P] = [200e9, 0.01, 1000.0];
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 3, 4, 12);
  m.addTruss(1, 1, 2, E, A);
  m.fixNode(1, [0, 1, 2]);
  m.fixNode(2, [1, 2]);
  m.addLoad(2, 0, P);

  const L = Math.sqrt(3 * 3 + 4 * 4 + 12 * 12); // 13
  const cx = 3 / L;
  const expected = (P * L) / (E * A * cx * cx);
  const r = m.solveStatic();
  checkRel("6DOF 斜向 3D 桁架 u_x", r.displacements[6], expected, 1e-12);
}

// ---- 3. ndf = 2：2D 桁架行为不变 ----
{
  const [E, A, L, P] = [200e9, 0.01, 5.0, 1000.0];
  const m = new FemModel(2);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addTruss(1, 1, 2, E, A);
  m.fixNode(1, [0, 1]);
  m.fixNode(2, [1]);
  m.addLoad(2, 0, P);

  const r = m.solveStatic();
  checkRel("2D 桁架 u = PL/(EA)", r.displacements[2], (P * L) / (E * A), 1e-12);
}

// ---- 4. ndf = 3：3D 桁架行为不变 ----
{
  const [E, A, L, P] = [200e9, 0.01, 5.0, 1000.0];
  const m = new FemModel(3);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 0, 0, L);
  m.addTruss(1, 1, 2, E, A);
  m.fixNode(1, [0, 1, 2]);
  m.fixNode(2, [0, 1]);
  m.addLoad(2, 2, P);

  const r = m.solveStatic();
  checkRel("3D 桁架 u = PL/(EA)", r.displacements[5], (P * L) / (E * A), 1e-12);
}

// ---- 5. 混合模型：门式刚架（frame3d）+ 交叉支撑（truss） ----
{
  const E = 2.1e11;
  const A_COL = 0.01;
  const I = 8e-5;
  const J = 1e-4;
  const A_BRACE = 1e-3;
  const P = 1000.0;

  function portal(braced) {
    const m = new FemModel(6);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 0, 0, 4);
    m.addNode(3, 6, 0, 4);
    m.addNode(4, 6, 0, 0);
    // addFrame3D(id, n1, n2, e, a, iy, iz, j, hinge1, hinge2, …)
    m.addFrame3D(1, 1, 2, E, A_COL, I, I, J, false, false);
    m.addFrame3D(2, 2, 3, E, A_COL, I, I, J, false, false);
    m.addFrame3D(3, 4, 3, E, A_COL, I, I, J, false, false);
    if (braced) {
      m.addTruss(4, 1, 3, E, A_BRACE);
      m.addTruss(5, 4, 2, E, A_BRACE);
    }
    for (const base of [1, 4]) m.fixNode(base, [0, 1, 2, 3, 4, 5]);
    m.addLoad(2, 0, P);
    return m;
  }

  const rb = portal(true).solveStatic();
  const r0 = portal(false).solveStatic();
  const uTop = (r) => r.displacements[1 * 6]; // 节点 2 的 u_x
  ok(
    "交叉支撑显著减小侧移",
    Math.abs(uTop(rb)) < 0.2 * Math.abs(uTop(r0)),
    `braced = ${uTop(rb).toExponential(6)}，bare = ${uTop(r0).toExponential(6)}`
  );

  // 支撑端力：6 元组（2 节点 × 3 平动），方向沿杆轴、两端反号、与 N=EAε 自洽
  const spec = [
    [4, 0, 2, [6, 0, 4]],
    [5, 3, 1, [-6, 0, 4]],
  ];
  for (const [id, p1, p2, d] of spec) {
    const f = forcesOf(rb, id);
    ok(`支撑 ${id} 端力宽度 = 6（无转角分量）`, f.length === 6, `实际 ${f.length}`);
    const L = Math.hypot(...d);
    const c = d.map((v) => v / L);
    const f1 = [f[0], f[1], f[2]];
    const f2 = [f[3], f[4], f[5]];
    const f1n = Math.hypot(...f1);
    ok(`支撑 ${id} 有可观轴力`, f1n > 1.0, `|f1| = ${f1n.toExponential(6)}`);
    for (let k = 0; k < 3; k++) {
      checkRel(`支撑 ${id} 两端力反号 [${k}]`, f1[k], -f2[k], 1e-12);
    }
    const cross = [
      f1[1] * c[2] - f1[2] * c[1],
      f1[2] * c[0] - f1[0] * c[2],
      f1[0] * c[1] - f1[1] * c[0],
    ];
    const cn = Math.hypot(...cross);
    ok(
      `支撑 ${id} 端力沿杆轴（无弯矩/横向力）`,
      cn / f1n < 1e-10,
      `|f×c|/|f| = ${(cn / f1n).toExponential(2)}`
    );
    const u = rb.displacements;
    let elong = 0;
    for (let k = 0; k < 3; k++) elong += c[k] * (u[p2 * 6 + k] - u[p1 * 6 + k]);
    const N = (E * A_BRACE) / L * elong;
    for (let k = 0; k < 3; k++) {
      const expected = -N * c[k];
      ok(
        `支撑 ${id} 端力与 N=EAε 自洽 [${k}]`,
        Math.abs(f1[k] - expected) <= 1e-9 * Math.max(f1n, 1.0),
        `f1 = ${f1[k].toExponential(6)}，N·c = ${expected.toExponential(6)}`
      );
    }
  }

  // 框架柱仍有端弯矩（混合模型两种单元都在工作）
  const col = forcesOf(rb, 1);
  ok(
    "框架柱端弯矩非零",
    [...col.slice(3, 6), ...col.slice(9, 12)].some((v) => Math.abs(v) > 1e-3),
    `M = [${col.slice(3, 6).map((v) => v.toExponential(2))}]`
  );

  // 整体平衡：ΣRx = −P
  let sumRx = 0;
  for (let n = 0; n < 4; n++) sumRx += rb.reactions[n * 6];
  checkRel("混合模型 ΣRx = −P", sumRx, -P, 1e-9);
}

// ---- 6. 错误路径：ndf = 0 → INVALID_MODEL（而不是 wasm 侧 panic） ----
{
  const m = new FemModel(0);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 1, 0, 0);
  expectError("ndf=0 的 addTruss 报 INVALID_MODEL", () => m.addTruss(1, 1, 2, 1, 1), "INVALID_MODEL");
}

// ---- 7. ndf = 6 的共旋桁架（同口径 min(ndf,3)）不再 panic ----
{
  const [E, A, L, P] = [200e9, 0.01, 5.0, 100.0];
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addTrussCorotational(1, 1, 2, E, A);
  m.fixNode(1, [0, 1, 2]);
  m.fixNode(2, [1, 2]);
  m.addLoad(2, 0, P);
  let r;
  let err = null;
  try {
    r = m.solveNonlinear(2, 50, 1e-10);
  } catch (e) {
    err = String(e.message ?? e);
  }
  if (err) {
    ok("6DOF 共旋桁架求解不 panic", false, err.slice(0, 110));
  } else {
    // 小应变下仍近似 u ≈ PL/(EA)
    checkRel("6DOF 共旋桁架 u ≈ PL/(EA)", r.displacements[6], (P * L) / (E * A), 1e-4);
  }
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
process.exit(failures === 0 ? 0 : 1);

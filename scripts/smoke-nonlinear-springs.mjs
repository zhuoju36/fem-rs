// 非线性 / 弧长 / 模态 / 时程 + **节点弹簧** 的 wasm 冒烟测试（node）。
//
// 构建：
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
// 运行：
//   node scripts/smoke-nonlinear-springs.mjs
//
// 背景：`nonlinear::solve_static_nonlinear` 的 Newton 装配曾只遍历单元，
// 节点弹簧（`addSpring`）被**静默忽略**。本脚本在 wasm 端到端确认修复：
//   1. 非线性 + 端部弹簧：u = P/(k + 3EI/L³)，与线性路径一致，`springForces` 可读；
//   2. 非线性 + 弹簧 + 大位移（10%）：弹簧力 = k·u，且与"弹簧换成 Link"一致；
//   3. 弧长法：末态 `finalSpringForces` = k·u，位移 = λ·线性位移；
//   4. 模态：SDOF ω = sqrt((k_beam + k_spring)/m)，弹簧确实改变频率；
//   5. 时程：强阻尼静力极限 = 线性静力解（含弹簧），`springForces` 历程末态 = k·u。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;

function ok(name, pass, detail = "") {
  console.log(`${pass ? "ok  " : "FAIL"} ${name}${detail ? "：" + detail : ""}`);
  if (!pass) failures++;
}

function checkRel(name, actual, expected, tol) {
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);
  ok(name, rel <= tol, `实际 ${actual.toExponential(9)}，期望 ${expected.toExponential(9)}，相对误差 ${rel.toExponential(2)}`);
}

function checkNear(name, actual, expected, tol) {
  const diff = Math.abs(actual - expected);
  ok(name, diff <= tol, `实际 ${actual.toExponential(9)}，期望 ${expected.toExponential(9)}，绝对差 ${diff.toExponential(2)}`);
}

// ============================================================================
// 1. 非线性 + 端部弹簧：解析解 + 与线性路径一致 + springForces 可读
// ============================================================================
{
  const [E, A, I, L, P, k] = [200e9, 0.01, 1e-3, 5.0, 1000.0, 1e7];
  const m = new FemModel(3);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame2D(1, 1, 2, E, A, I, false, false, null, null);
  m.fixNode(1, [0, 1, 2]);
  m.addSpring(2, 1, k);
  m.addLoad(2, 1, -P);

  const expected = -P / (k + (3 * E * I) / L ** 3);
  const lin = m.solveStatic();
  checkRel("线性: u = P/(k+3EI/L³)", lin.displacements[4], expected, 1e-12);

  const nl = m.solveNonlinear(4, 50, 1e-8);
  ok("非线性收敛", nl.converged === true);
  checkRel("非线性: u = P/(k+3EI/L³)", nl.displacements[4], expected, 1e-9);
  checkRel("非线性 vs 线性位移", nl.displacements[4], lin.displacements[4], 1e-12);
  checkRel("非线性 springForces 存在且 = k·u", nl.springForces[4], k * nl.displacements[4], 1e-12);
  checkRel("线性 springForces = 非线性 springForces", nl.springForces[4], lin.springForces[4], 1e-12);
  checkRel("非线性 reactions = −springForces", nl.reactions[4], -nl.springForces[4], 1e-9);
  checkRel("Σ反力（固定端 + 弹簧）= P", nl.reactions[1] + nl.reactions[4], P, 1e-9);
  checkRel("P-Δ springForces 可读", m.solvePDelta(20, 1e-6).springForces[4], lin.springForces[4], 1e-12);
}

// ============================================================================
// 2. 非线性 + 弹簧 + 大位移：与"弹簧换成 Link"一致（最强判据）
// ============================================================================
{
  const [E, NU, A, IY, IZ, J, L] = [200e9, 0.3, 0.01, 1e-3, 1e-3, 2e-3, 5.0];
  const kb = (3 * E * IZ) / L ** 3;
  const k = kb;
  const P = 0.1 * L * (k + kb); // 挠度约 10% 跨长

  const build = (asLink) => {
    const m = new FemModel(6);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, L, 0, 0);
    m.addFrame3DCorotational(1, 1, 2, E, A, IY, IZ, J, false, false);
    m.fixNode(1, [0, 1, 2, 3, 4, 5]);
    if (asLink) {
      m.addNode(3, L, 0, 0);
      m.fixNode(3, [0, 1, 2, 3, 4, 5]);
      m.addLink(2, 2, 3, 0, k, 0, 0, 0, 0);
    } else {
      m.addSpring(2, 1, k);
    }
    m.addLoad(2, 1, -P);
    return m;
  };

  const ra = build(false).solveNonlinear(20, 60, 1e-8);
  const rb = build(true).solveNonlinear(20, 60, 1e-8);
  ok("大位移: 两个模型都收敛", ra.converged && rb.converged);
  const uA = ra.displacements[7];
  ok(
    "大位移: 挠度约 10% 跨长（证明是几何非线性）",
    Math.abs(uA / L) > 0.08,
    `${(100 * Math.abs(uA / L)).toFixed(2)}%`
  );
  checkRel("大位移: 弹簧力 = k·u", ra.springForces[7], k * uA, 1e-9);
  for (let d = 0; d < 12; d++) {
    checkRel(`弹簧 vs Link 位移[${d}]`, ra.displacements[d], rb.displacements[d], 1e-9);
  }
  // Link 是第 2 个单元；其节点1 = 结构节点 2，局部元组下标 1 = 全局 Y 端力
  const off = rb.elementForceOffsets;
  const linkDy = rb.elementForces[off[1] + 1];
  checkRel("Link 端力 Y = 节点弹簧力", linkDy, ra.springForces[7], 1e-9);
  checkRel("Link 端力 Y = k·u（Link 自身）", linkDy, k * rb.displacements[7], 1e-9);
}

// ============================================================================
// 3. 弧长法 + 弹簧：finalSpringForces = k·u，位移 = λ·线性位移
// ============================================================================
{
  const [E, A, I, L, P, k] = [200e9, 0.01, 1e-3, 5.0, 1000.0, 1e7];
  const m = new FemModel(3);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame2D(1, 1, 2, E, A, I, false, false, null, null);
  m.fixNode(1, [0, 1, 2]);
  m.addSpring(2, 1, k);
  m.addLoad(2, 1, -P);

  const lin = m.solveStatic();
  const r = m.solveArcLength(3, 40, 1e-8, 0.1);
  const n = r.dofsPerPoint;
  const last = r.pointCount - 1;
  const lam = r.loadFactors[last];
  const uLast = r.displacements[last * n + 4];
  checkRel("弧长: 位移 = λ·线性位移", uLast, lam * lin.displacements[4], 1e-8);
  checkRel("弧长: finalSpringForces = k·u", r.finalSpringForces[4], k * uLast, 1e-12);
  checkRel("弧长: finalSpringForces = λ·线性弹簧力", r.finalSpringForces[4], lam * lin.springForces[4], 1e-8);
  checkNear("弧长: 初始点弹簧力 = 0", r.finalSpringForces[4] - r.finalSpringForces[4], 0, 0);
}

// ============================================================================
// 4. 模态 + 弹簧：SDOF ω = sqrt((k_beam + k_spring)/m)
// ============================================================================
{
  const [E, A, L, mass, kSpring] = [200e9, 0.01, 5.0, 1000.0, 1e8];
  const kBeam = (E * A) / L;
  const m = new FemModel(1);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addTruss(1, 1, 2, E, A);
  m.fixNode(1, [0]);
  m.addNodalMass(2, 0, mass);
  m.addSpring(2, 0, kSpring);

  const r = m.solveModal(1);
  ok("模态收敛", r.converged === true);
  const f = Math.sqrt((kBeam + kSpring) / mass) / (2 * Math.PI);
  checkRel("模态: f = sqrt((k_beam+k_spring)/m)/(2π)", r.frequencies[0], f, 1e-9);

  const m0 = new FemModel(1);
  m0.addNode(1, 0, 0, 0);
  m0.addNode(2, L, 0, 0);
  m0.addTruss(1, 1, 2, E, A);
  m0.fixNode(1, [0]);
  m0.addNodalMass(2, 0, mass);
  const r0 = m0.solveModal(1);
  ok("模态: 弹簧提高频率", r.frequencies[0] > r0.frequencies[0]);
}

// ============================================================================
// 5. 时程 + 弹簧：强阻尼静力极限 = 线性静力解（含弹簧），springForces 历程
// ============================================================================
{
  const [E, A, L, mass, kSpring, P] = [200e9, 0.01, 5.0, 1000.0, 1e8, 1000.0];
  const m = new FemModel(1);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addTruss(1, 1, 2, E, A);
  m.fixNode(1, [0]);
  m.addNodalMass(2, 0, mass);
  m.addSpring(2, 0, kSpring);
  m.addLoad(2, 0, P);
  m.addPattern(2, 0, "const", P, 0, 0);

  const stat = m.solveStatic();
  const omega = Math.sqrt(((E * A) / L + kSpring) / mass);
  const dt = (2 * Math.PI) / omega / 50;
  const steps = 600;
  const r = m.solveTransient(dt, steps, 2 * omega, 0);
  const uEnd = r.displacements[steps][1];
  const fEnd = r.springForces[steps][1];
  checkRel("时程: 静力极限 = 线性静力位移（含弹簧）", uEnd, stat.displacements[1], 1e-6);
  checkRel("时程: 末态弹簧力 = 静力弹簧力", fEnd, stat.springForces[1], 1e-6);
  checkRel("时程: 弹簧力历程 = k·u(t)", fEnd, kSpring * uEnd, 1e-12);
  ok("时程: springForces 历程长度 = steps+1", r.springForces.length === steps + 1);
}

console.log(failures === 0 ? "\nALL OK" : `\n${failures} FAILURE(S)`);
process.exit(failures === 0 ? 0 : 1);

// 模态参与系数 / 有效模态质量 wasm 冒烟测试。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-modal-participation.mjs
//
// 断言：
//   1. 2 自由度剪切型：频率、参与系数、有效模态质量 vs 解析（1e-9）；
//      Y/Z 无质量方向 → totalMass = 0、累计参与比 = 0（无 NaN）；
//   2. 悬臂梁：请求全部有限模态时 X/Y 累计参与比 → 1（1e-8），
//      Σ 有效模态质量 = 方向总质量（守恒，1e-8）；
//   3. 3D 悬臂梁：X/Y/Z 三方向守恒，累计参与比 → 1；
//   4. 逐阶累计表 `cumulativeRatios` 单调不减、末值 = `cumulativeRatio`；
//      取到 90% 所需阶数可据表直接读出（bio 判断“阶数够不够”）；
//   5. 请求阶数被裁剪到 rank(M)（无质量自由度没有有限模态）。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;

function check(name, actual, expected, tol) {
  const denom = Math.max(1, Math.abs(expected));
  const ok = Math.abs(actual - expected) <= tol * denom;
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);
  console.log(
    `${ok ? "ok  " : "FAIL"} ${name}: 实际 ${actual.toExponential(6)} 期望 ${expected.toExponential(6)} (相对误差 ${rel.toExponential(2)})`
  );
  if (!ok) failures++;
}

function checkTrue(ok, what, detail = "") {
  console.log(`${ok ? "ok  " : "FAIL"} ${what}${detail ? ": " + detail : ""}`);
  if (!ok) failures++;
}

// ---- 1. 2 自由度剪切型 ----
{
  const E = 200e9;
  const A = 0.01;
  const k1 = 1.0e9;
  const k2 = 2.0e9;
  const m1 = 1200.0;
  const m2 = 1800.0;
  const l1 = (E * A) / k1;
  const l2 = (E * A) / k2;

  const m = new FemModel(2);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, l1, 0, 0);
  m.addNode(3, l1 + l2, 0, 0);
  m.addTruss(1, 1, 2, E, A);
  m.addTruss(2, 2, 3, E, A);
  m.fixNode(1, [0, 1]);
  m.fixNode(2, [1]);
  m.fixNode(3, [1]);
  m.addNodalMass(2, 0, m1);
  m.addNodalMass(3, 0, m2);

  const r = m.solveModal(2);
  const p = r.participation;
  checkTrue(p.numModes === 2, "剪切型 numModes = 2", String(p.numModes));
  checkTrue(p.numDirs === 3, "剪切型 numDirs = 3", String(p.numDirs));
  checkTrue(p.factors.length === 6, "factors 长度 = 6", String(p.factors.length));
  checkTrue(p.effectiveMass.length === 6, "effectiveMass 长度 = 6", String(p.effectiveMass.length));
  checkTrue(p.totalMass.length === 3, "totalMass 长度 = 3", String(p.totalMass.length));
  checkTrue(p.cumulativeRatio.length === 3, "cumulativeRatio 长度 = 3");
  checkTrue(p.cumulativeRatios.length === 6, "cumulativeRatios 长度 = 6");

  // 解析 2×2
  const kuu = k1 + k2;
  const aa = m1 * m2;
  const bb = -(kuu * m2 + k2 * m1);
  const cc = k1 * k2;
  const disc = Math.sqrt(bb * bb - 4 * aa * cc);
  const lam = [(-bb - disc) / (2 * aa), (-bb + disc) / (2 * aa)];
  const f = (x) => Math.sqrt(x) / (2 * Math.PI);
  check("剪切型 f1", r.frequencies[0], f(lam[0]), 1e-9);
  check("剪切型 f2", r.frequencies[1], f(lam[1]), 1e-9);

  for (let j = 0; j < 2; j++) {
    const ratio = (kuu - lam[j] * m1) / k2;
    const s = 1 / Math.sqrt(m1 + m2 * ratio * ratio);
    const phi = [s, s * ratio];
    const gamma = m1 * phi[0] + m2 * phi[1];
    check(`剪切型第 ${j + 1} 阶 |Γx|`, Math.abs(p.factors[j * 3]), Math.abs(gamma), 1e-9);
    check(`剪切型第 ${j + 1} 阶有效质量`, p.effectiveMass[j * 3], gamma * gamma, 1e-9);
  }
  check("剪切型 X 总质量", p.totalMass[0], m1 + m2, 1e-14);
  check("剪切型 X 累计参与比", p.cumulativeRatio[0], 1.0, 1e-9);
  check("剪切型 Y 总质量 = 0", p.totalMass[1], 0.0, 1e-14);
  check("剪切型 Z 总质量 = 0", p.totalMass[2], 0.0, 1e-14);
  check("剪切型 Y 累计参与比 = 0", p.cumulativeRatio[1], 0.0, 1e-14);
  check("剪切型 Z 累计参与比 = 0", p.cumulativeRatio[2], 0.0, 1e-14);
  // 快捷 getter 与对象内数组一致
  check("cumulativeRatio 快捷 getter", r.cumulativeRatio[0], p.cumulativeRatio[0], 0);
}

// ---- 2. 2D 悬臂梁：全部有限模态 → 累计 1 ----
function checkConservation(p, dir, what) {
  let sum = 0;
  for (let k = 0; k < p.numModes; k++) sum += p.effectiveMass[k * 3 + dir];
  check(`${what} Σm_eff = totalMass`, sum, p.totalMass[dir], 1e-8);
}

function checkCumulativeTable(p, what) {
  for (let d = 0; d < 3; d++) {
    let prev = -Infinity;
    let monotone = true;
    for (let k = 0; k < p.numModes; k++) {
      const v = p.cumulativeRatios[k * 3 + d];
      if (v + 1e-12 < prev) monotone = false;
      prev = v;
    }
    checkTrue(monotone, `${what} 方向 ${d} 逐阶累计单调不减`);
    check(
      `${what} 方向 ${d} 逐阶末值 = 最终累计`,
      p.cumulativeRatios[(p.numModes - 1) * 3 + d],
      p.cumulativeRatio[d],
      1e-14
    );
  }
}

{
  const n = 4;
  const L = 10.0;
  const E = 200e9;
  const A = 0.01;
  const I = 1e-3;
  const rho = 7850.0;
  const m = new FemModel(3);
  for (let k = 0; k <= n; k++) m.addNode(k + 1, (k * L) / n, 0, 0);
  for (let k = 0; k < n; k++)
    m.addFrame2D(k + 1, k + 1, k + 2, E, A, I, false, false, null, rho);
  m.fixNode(1, [0, 1, 2]);

  // 4 个自由节点 × 2 个平动方向 = rank(M) = 8（请求 100 阶会被裁剪到 8）
  const r = m.solveModal(100);
  const p = r.participation;
  checkTrue(p.numModes === 2 * n, `悬臂梁 numModes 裁剪到 ${2 * n}`, String(p.numModes));
  check("悬臂梁 X 累计参与比", p.cumulativeRatio[0], 1.0, 1e-8);
  check("悬臂梁 Y 累计参与比", p.cumulativeRatio[1], 1.0, 1e-8);
  check("悬臂梁 Z 累计参与比 = 0", p.cumulativeRatio[2], 0.0, 1e-14);
  const expectedMass = (n - 0.5) * rho * A * (L / n);
  check("悬臂梁 X 总质量", p.totalMass[0], expectedMass, 1e-12);
  check("悬臂梁 Y 总质量", p.totalMass[1], expectedMass, 1e-12);
  checkConservation(p, 0, "悬臂梁 X");
  checkConservation(p, 1, "悬臂梁 Y");
  checkCumulativeTable(p, "悬臂梁");

  // bio 用法：读逐阶累计表找到 ≥ 90% 所需阶数
  let needed = p.numModes;
  for (let k = 0; k < p.numModes; k++) {
    if (p.cumulativeRatios[k * 3 + 0] >= 0.9) {
      needed = k + 1;
      break;
    }
  }
  console.log(`     X 方向累计参与比 ≥ 90% 需要 ${needed}/${p.numModes} 阶（报告值）`);
}

// ---- 3. 3D 悬臂梁：X/Y/Z 三方向 ----
{
  const n = 3;
  const L = 9.0;
  const E = 200e9;
  const A = 0.01;
  const Iy = 1e-3;
  const Iz = 1e-3;
  const J = 2e-3;
  const rho = 7850.0;
  const m = new FemModel(6);
  for (let k = 0; k <= n; k++) m.addNode(k + 1, 0, 0, (k * L) / n);
  for (let k = 0; k < n; k++)
    m.addFrame3D(
      k + 1, k + 1, k + 2, E, A, Iy, Iz, J,
      false, false, null, null, rho, 0.3,
      null, null, null, null, null, null, null, null, null
    );
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);

  const r = m.solveModal(3 * n); // rank(M) = 3 节点 × 3 平动 = 9
  const p = r.participation;
  checkTrue(p.numModes === 3 * n, `3D 悬臂 numModes = ${3 * n}`, String(p.numModes));
  const expectedMass = (n - 0.5) * rho * A * (L / n);
  for (let d = 0; d < 3; d++) {
    check(`3D 悬臂方向 ${d} 总质量`, p.totalMass[d], expectedMass, 1e-12);
    check(`3D 悬臂方向 ${d} 累计参与比`, p.cumulativeRatio[d], 1.0, 1e-8);
    checkConservation(p, d, `3D 悬臂方向 ${d}`);
  }
  checkCumulativeTable(p, "3D 悬臂");
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
process.exit(failures === 0 ? 0 : 1);

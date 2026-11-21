// 端力导出的 wasm 冒烟测试。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-element-forces.mjs
//
// 断言：
//   1. 悬臂梁（2D）根部端力 M = PL、V = P、N = 0（符号见内核 ElementForces 文档）；
//   2. 3D 悬臂扭转：固定端 T = −T、自由端 T = +T；
//   3. 扁平形状自洽：offsets 长度 = 单元数+1，首 0 尾 = 端力总长，ids 与单元一一对应。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;

function check(name, actual, expected, tol) {
  const ok = Math.abs(actual - expected) <= tol * Math.max(1, Math.abs(expected));
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-30);
  console.log(
    `${ok ? "ok  " : "FAIL"} ${name}: 实际 ${actual.toExponential(6)} 期望 ${expected.toExponential(6)} (相对误差 ${rel.toExponential(2)})`
  );
  if (!ok) failures++;
}

function checkShape(r, nElements, expectedWidth, what) {
  const off = r.elementForceOffsets;
  const ids = r.elementIds;
  const f = r.elementForces;
  const okLen = off.length === nElements + 1;
  const okFirst = off[0] === 0;
  const okLast = off[off.length - 1] === f.length;
  const okWidth = expectedWidth == null || off[1] - off[0] === expectedWidth;
  console.log(
    `${okLen && okFirst && okLast && okWidth ? "ok  " : "FAIL"} ${what} 形状: ` +
      `units=${ids.length}, offsets=${off.length}, forces=${f.length}, width=${off[1] - off[0]}`
  );
  if (!(okLen && okFirst && okLast && okWidth)) failures++;
  return f;
}

// ---- 1. 2D 悬臂梁端部集中力 ----
{
  const [E, A, I, L, P] = [200e9, 0.01, 1e-3, 5.0, 1000.0];
  const m = new FemModel(3);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame2D(1, 1, 2, E, A, I, false, false, null, null);
  m.fixNode(1, [0, 1, 2]);
  m.addLoad(2, 1, -P);

  const r = m.solveStatic();
  const f = checkShape(r, 1, 6, "2D 悬臂");
  // 局部 6 元组 [N1,V1,M1,N2,V2,M2]
  check("V1 (根部剪力端力)", f[1], P, 1e-10);
  check("M1 (根部弯矩端力)", f[2], P * L, 1e-10);
  check("N1 (轴力端力)", f[0], 0, 1e-10);
  check("V2 (自由端端力)", f[4], -P, 1e-10);
  check("M2 (自由端弯矩端力)", f[5], 0, 1e-10);
}

// ---- 2. 3D 悬臂扭转 ----
{
  const [E, A, Iy, Iz, J, L, T] = [200e9, 0.01, 1e-3, 2e-3, 1e-4, 5.0, 500.0];
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  // addFrame3D(id, n1, n2, e, a, iy, iz, j, hinge1, hinge2, udlY, udlZ, density, nu, asY, asZ)
  m.addFrame3D(7, 1, 2, E, A, Iy, Iz, J, false, false, null, null, null, 0.3, null, null);
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);
  m.addLoad(2, 3, T);

  const r = m.solveStatic();
  const f = checkShape(r, 1, 12, "3D 扭转");
  check("T1 (固定端扭矩端力)", f[3], -T, 1e-10);
  check("T2 (自由端扭矩端力)", f[9], T, 1e-10);
  check("N1 (轴力端力)", f[0], 0, 1e-10);
  // 单元编号按 addFrame3D 传入的 id
  const okId = r.elementIds[0] === 7;
  console.log(`${okId ? "ok  " : "FAIL"} elementIds = [${Array.from(r.elementIds)}]`);
  if (!okId) failures++;
}

if (failures > 0) {
  console.error(`\n${failures} 项断言失败`);
  process.exit(1);
}
console.log("\n全部通过");

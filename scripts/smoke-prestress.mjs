// **初始应变（预应力）+ 只受拉索单元（Cable）的 wasm 端到端冒烟测试**（Node）。
//
// 构建：
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
// 运行：
//   node scripts/smoke-prestress.mjs
//
// 覆盖：
//   1. Truss 固定-固定杆 `setElementInitialStrain(ε0<0)` → 轴力 N = −EA·ε0（拉）、
//      反力自平衡；
//   2. `addTrussStrain` 别名与 `setElementInitialStrain` 逐位一致；
//   3. Frame3D 固定杆初应变 → N = −EA·ε0；
//   4. 初应变 + 温度**共存**：N = −EA(α·Δt + ε0)，等于两工况之和；
//   5. 零初应变逐位不变（位移与端力 `Object.is` 对拍）；
//   6. 索的**线性化**行为与同参数 Truss（纯轴向）一致；
//   7. 索的**单向性**（非线性、位移控制）：受拉 R = EA(ε−ε0)，受压 R ≡ 0；
//   8. 索的**松弛-张紧切换**（力控制 + 并联弹簧）：N=0 处切换，松弛分支线性；
//   9. 索的**几何非线性**：δ/L₀ = 5% 时反力/轴力与闭式解对拍；
//  10. `addCable` / `setElementInitialStrain` 的错误边界（不静默）。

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

function checkZero(name, actual, scale, tol) {
  ok(
    name,
    Math.abs(actual) <= tol * Math.max(Math.abs(scale), 1e-300),
    `实际 ${actual.toExponential(9)}，应 ≈ 0（量级 ${scale.toExponential(3)}）`
  );
}

function checkBitEq(name, a, b) {
  let bad = -1;
  for (let i = 0; i < a.length; i++) {
    const x = typeof a[i] === "number" ? a[i] : Number(a[i]);
    const y = typeof b[i] === "number" ? b[i] : Number(b[i]);
    if (!Object.is(x, y)) {
      bad = i;
      break;
    }
  }
  ok(
    name,
    bad < 0,
    bad < 0 ? `${a.length} 项逐位一致` : `第 ${bad} 项不同：${a[bad]} vs ${b[bad]}`
  );
}

function expectError(name, fn, code) {
  try {
    fn();
    ok(name, false, `应抛 ${code}，实际没有抛错`);
  } catch (e) {
    const msg = String(e.message ?? e);
    ok(name, msg.includes(code), msg.slice(0, 120));
  }
}

function forcesOf(r, id) {
  const ids = r.elementIds;
  const off = r.elementForceOffsets;
  const f = r.elementForces;
  for (let i = 0; i < ids.length; i++) {
    if (ids[i] === id) return f.slice(off[i], off[i + 1]);
  }
  throw new Error(`缺少单元 ${id} 的端力`);
}

// ---------------------------------------------------------------------------
// 1. Truss 固定-固定杆初应变：N = −EA·ε0（ε0<0 ⇒ 拉），反力自平衡
// ---------------------------------------------------------------------------
{
  const [E, A, L, eps0] = [200e9, 0.01, 5.0, -1e-3];
  const N = -E * A * eps0; // +2e6（拉）
  const m = new FemModel(2);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addTruss(1, 1, 2, E, A);
  m.fixNode(1, [0, 1]);
  m.fixNode(2, [0, 1]);
  m.setElementInitialStrain(1, eps0);

  const r = m.solveStatic();
  const f = forcesOf(r, 1); // 2D 桁架：[u1,v1,u2,v2]，节点2 x = f[2] = +N
  checkRel("truss 初应变 轴力 N = −EA·ε0", f[2], N, 1e-12);
  checkRel("truss 初应变 R1 = −N", r.reactions[0], -N, 1e-12);
  checkRel("truss 初应变 R2 = +N", r.reactions[2], N, 1e-12);
  checkZero("truss 初应变 ΣR = 0", r.reactions[0] + r.reactions[2], N, 1e-12);
  ok(
    "truss 固定端位移为 0",
    r.displacements.every((u) => u === 0),
    `[${Array.from(r.displacements).slice(0, 4)}]`
  );
}

// ---------------------------------------------------------------------------
// 2. addTrussStrain 别名 ↔ setElementInitialStrain（逐位一致）
// ---------------------------------------------------------------------------
{
  const [E, A, L, eps0] = [200e9, 0.01, 5.0, -1e-3];
  const build = (alias) => {
    const m = new FemModel(2);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, L, 0, 0);
    m.addTruss(1, 1, 2, E, A);
    m.fixNode(1, [0, 1]);
    m.fixNode(2, [1]);
    m.addLoad(2, 0, 1000);
    if (alias) m.addTrussStrain(1, eps0);
    else m.setElementInitialStrain(1, eps0);
    return m.solveStatic();
  };
  const a = build(false);
  const b = build(true);
  checkBitEq("addTrussStrain 别名位移逐位一致", a.displacements, b.displacements);
  checkBitEq("addTrussStrain 别名端力逐位一致", a.elementForces, b.elementForces);
}

// ---------------------------------------------------------------------------
// 3. Frame3D 固定杆初应变
// ---------------------------------------------------------------------------
{
  const [E, A, L, eps0] = [200e9, 0.01, 4.0, -1e-3];
  const N = -E * A * eps0;
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame3D(1, 1, 2, E, A, 1e-4, 1e-4, 1e-4, false, false);
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);
  m.fixNode(2, [0, 1, 2, 3, 4, 5]);
  m.setElementInitialStrain(1, eps0);

  const r = m.solveStatic();
  const f = forcesOf(r, 1); // 12 元组：N = −local[0] = +local[6]
  checkRel("frame3d 初应变 轴力 N = −EA·ε0", -f[0], N, 1e-12);
  checkRel("frame3d 初应变 local[6] = N", f[6], N, 1e-12);
  checkZero("frame3d 初应变 ΣR_x", r.reactions[0] + r.reactions[6], N, 1e-12);
}

// ---------------------------------------------------------------------------
// 4. 初应变 + 温度共存：N = −EA(α·Δt + ε0)
// ---------------------------------------------------------------------------
{
  const [E, A, L, alpha, dt, eps0] = [200e9, 0.01, 4.0, 1.2e-5, 40.0, -3e-4];
  const build = (th, pr) => {
    const m = new FemModel(6);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, L, 0, 0);
    m.addFrame3D(1, 1, 2, E, A, 1e-4, 1e-4, 1e-4, false, false);
    m.fixNode(1, [0, 1, 2, 3, 4, 5]);
    m.fixNode(2, [0, 1, 2, 3, 4, 5]);
    if (th) m.setElementTemperature(1, dt, 0, alpha);
    if (pr) m.setElementInitialStrain(1, eps0);
    return m.solveStatic();
  };
  const combined = build(true, true);
  const thermal = build(true, false);
  const pres = build(false, true);
  const nCombined = -forcesOf(combined, 1)[0];
  const nSum = -forcesOf(thermal, 1)[0] + -forcesOf(pres, 1)[0];
  checkRel(
    "初应变 + 温度 N = −EA(αΔt + ε0)",
    nCombined,
    -E * A * (alpha * dt + eps0),
    1e-12
  );
  checkRel("初应变 + 温度 = 两工况之和", nCombined, nSum, 1e-12);
}

// ---------------------------------------------------------------------------
// 5. 零初应变逐位不变
// ---------------------------------------------------------------------------
{
  const [E, A, L] = [200e9, 0.01, 5.0];
  const build = (set) => {
    const m = new FemModel(6);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, L, 0, 0);
    m.addFrame3D(1, 1, 2, E, A, 1e-4, 2e-4, 1e-4, false, false);
    m.fixNode(1, [0, 1, 2, 3, 4, 5]);
    m.addLoad(2, 1, -1000);
    if (set) m.setElementInitialStrain(1, 0.0);
    return m.solveStatic();
  };
  const a = build(false);
  const b = build(true);
  checkBitEq("零初应变位移逐位一致", a.displacements, b.displacements);
  checkBitEq("零初应变端力逐位一致", a.elementForces, b.elementForces);
}

// ---------------------------------------------------------------------------
// 6. 索的线性化行为 ↔ 同参数 Truss（纯轴向）
// ---------------------------------------------------------------------------
{
  const [E, A, L, eps0, P] = [2e11, 1e-4, 3.0, -1e-3, 1000.0];
  const build = (cable) => {
    const m = new FemModel(1);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, L, 0, 0);
    if (cable) m.addCable(1, 1, 2, E, A, eps0);
    else {
      m.addTruss(1, 1, 2, E, A);
      m.setElementInitialStrain(1, eps0);
    }
    m.fixNode(1, [0]);
    m.addLoad(2, 0, P);
    return m.solveStatic();
  };
  const cable = build(true);
  const truss = build(false);
  checkRel(
    "索线性化 u = u_truss",
    cable.displacements[1],
    truss.displacements[1],
    1e-12
  );
  checkRel(
    "索线性化端力 = truss 端力",
    forcesOf(cable, 1)[1],
    forcesOf(truss, 1)[1],
    1e-12
  );
}

// ---------------------------------------------------------------------------
// 7. 索的单向性（非线性、位移控制）：受拉有刚度、受压为零
// ---------------------------------------------------------------------------
{
  const [E, A, L, eps0] = [2e11, 1e-4, 2.0, -1e-3];
  const ea = E * A;
  const m = new FemModel(1);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addCable(1, 1, 2, E, A, eps0);
  m.fixNode(1, [0]);

  const at = (v) => {
    m.prescribeNode(2, 0, v);
    const r = m.solveNonlinear(5, 50, 1e-12);
    return { r, f: forcesOf(r, 1)[1], R: r.reactions[1] };
  };

  const taut = at(0.01);
  checkRel("索张紧 N = EA(v/L − ε0)", taut.f, ea * (0.01 / L - eps0), 1e-12);
  checkRel("索张紧 反力 = N", taut.R, taut.f, 1e-12);
  ok("索张紧 收敛", taut.r.converged === true, `steps=${taut.r.steps}`);

  const slack = at(-0.01);
  ok("索松弛 轴力精确为 0", slack.f === 0, `实际 ${slack.f}`);
  ok("索松弛 反力精确为 0", slack.R === 0, `实际 ${slack.R}`);

  const back = at(0.001);
  checkRel("卸载回张紧 反力恢复", back.R, ea * (0.001 / L - eps0), 1e-12);
}

// ---------------------------------------------------------------------------
// 8. 索的松弛-张紧切换（力控制 + 并联弹簧）
// ---------------------------------------------------------------------------
{
  const [Ec, Ac, Es, As, L, eps0] = [2e11, 1e-4, 2e11, 2e-4, 2.0, -1e-3];
  const eac = Ec * Ac;
  const eas = Es * As;
  const pSwitch = eas * eps0; // −4e4 N

  const m = new FemModel(1);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addCable(1, 1, 2, Ec, Ac, eps0);
  m.addTruss(2, 1, 2, Es, As);
  m.fixNode(1, [0]);

  const at = (P) => {
    m.setLoad(2, 0, P);
    const r = m.solveNonlinear(20, 50, 1e-12);
    return { r, nc: forcesOf(r, 1)[1], u: r.displacements[1] };
  };

  for (const P of [-2e4, -3.5e4]) {
    const { r, nc, u } = at(P);
    ok(`索张紧 P=${P} 收敛`, r.converged === true, `steps=${r.steps}`);
    checkRel(`索张紧 P=${P} N_c`, nc, (eac * (P - pSwitch)) / (eac + eas), 1e-9);
    checkRel(
      `索张紧 P=${P} u`,
      u,
      ((P + eac * eps0) * L) / (eac + eas),
      1e-9
    );
  }

  for (const P of [-5e4, -8e4]) {
    const { r, nc, u } = at(P);
    ok(`索松弛 P=${P} N_c ≡ 0`, nc === 0, `实际 ${nc}`);
    checkRel(`索松弛 P=${P} u = P·L/EA_s`, u, (P * L) / eas, 1e-9);
    ok(`索松弛 P=${P} 收敛`, r.converged === true, `steps=${r.steps}`);
  }

  // 最后一步：卸载回 P=0，索应重新张紧
  const { nc, u } = at(0);
  const nc0 = (eac * (0 - pSwitch)) / (eac + eas);
  const u0 = (eac * eps0 * L) / (eac + eas);
  checkRel("循环回 P=0 索力恢复", nc, nc0, 1e-9);
  checkRel("循环回 P=0 位移恢复", u, u0, 1e-9);
}

// ---------------------------------------------------------------------------
// 9. 索的几何非线性：δ/L₀ = 5%
// ---------------------------------------------------------------------------
{
  const [E, A, L] = [1.5e11, 1e-4, 10.0];
  const ea = E * A;
  const delta = 0.05 * L;
  const l = Math.hypot(L, delta);
  const N = ea * (l / L - 1.0);

  const m = new FemModel(2);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addCable(1, 1, 2, E, A);
  m.fixNode(1, [0, 1]);
  m.fixNode(2, [0]);
  m.prescribeNode(2, 1, delta);

  const r = m.solveNonlinear(1, 50, 1e-12);
  const f = forcesOf(r, 1); // [−N n_x, −N n_y, +N n_x, +N n_y]
  const nx = L / l;
  const ny = delta / l;
  checkRel("索大位移 N = EA(√(L²+δ²)/L − 1)", f[3] / ny, N, 1e-12);
  checkRel("索大位移 R_x = N·L/l", r.reactions[2], N * nx, 1e-12);
  checkRel("索大位移 R_y = N·δ/l", r.reactions[3], N * ny, 1e-12);
  checkRel("索大位移 反力方向 = 索轴方向", r.reactions[3] / r.reactions[2], ny / nx, 1e-12);
  ok(
    "索大位移 收敛",
    r.converged === true,
    `steps=${r.steps}, iterations=${Array.from(r.stepIterations)}`
  );
}

// ---------------------------------------------------------------------------
// 10. 错误边界（不静默）
// ---------------------------------------------------------------------------
{
  const m = new FemModel(2);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 1, 0, 0);
  expectError(
    "addCable E=0 → INVALID_MODEL",
    () => m.addCable(9, 1, 2, 0.0, 1e-4),
    "INVALID_MODEL"
  );
  expectError(
    "addCable A=0 → INVALID_MODEL",
    () => m.addCable(9, 1, 2, 2e11, 0.0),
    "INVALID_MODEL"
  );
  m.addCable(1, 1, 2, 2e11, 1e-4);
  expectError(
    "setElementInitialStrain 未知单元 → UNKNOWN_ELEMENT",
    () => m.setElementInitialStrain(99, -1e-3),
    "UNKNOWN_ELEMENT"
  );
  m.addTrussCorotational(2, 1, 2, 2e11, 1e-4);
  expectError(
    "共旋桁架不支持初应变 → NOT_IMPLEMENTED",
    () => m.setElementInitialStrain(2, -1e-3),
    "NOT_IMPLEMENTED"
  );
  expectError(
    "setElementInitialStrain NaN → INVALID_MODEL",
    () => m.setElementInitialStrain(1, NaN),
    "INVALID_MODEL"
  );
}

console.log(
  failures === 0
    ? "\n全部通过（预应力 + 索单元 wasm 冒烟）"
    : `\n${failures} 项失败`
);
process.exit(failures === 0 ? 0 : 1);

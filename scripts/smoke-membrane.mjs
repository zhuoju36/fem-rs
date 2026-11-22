// 壳单元**面内（膜）分布荷载**的 wasm 冒烟测试。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-membrane.mjs
//
// 断言：
//   1. 方板面内拉伸 vs **解析**：单元素在面内均布牵引 q（沿局部 e1）下的
//      离散精确解 u = C·q·L²/(E·t)（C 为有理系数，符号积分独立导出），1e-9；
//      并与手工一致节点力 f_i=(A/4)q 的模型对拍（位移 1e-12）；
//   2. 反力平衡：ΣR_x = −q·A（面内荷载进入 f_int，不多算也不少算）；
//   3. 面内 + 法向同时：位移 = 两次独立求解之和（1e-12）；
//   4. 方向：四边全固定板的面内牵引方向 = arctan(q2/q1)（1e-6）；
//   5. 零荷载：setShellMembraneLoad(0,0) 与不设逐位一致；覆盖为非零再清零也一致；
//   6. 错误码：非 shell4 → NOT_IMPLEMENTED；NaN/Infinity → INVALID_MODEL；
//      未知单元 → UNKNOWN_ELEMENT。
//
// 符号：q1 沿局部 e1（节点 1→2 边），q2 沿 e2 = e3×e1；正值沿局部正向。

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

function checkCode(fn, code, what) {
  try {
    fn();
    checkTrue(false, what, `没有抛错，期望 [${code}]`);
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    checkTrue(msg.includes(`[${code}]`), what, msg);
  }
}

const E = 200e9;
const nu = 0.3;
const t = 0.02;
const L = 1.0;

/** 单元素方板；`membrane` != null 时用单元属性，否则用 `manualLoad` 手工节点力。 */
function singleSquare({ membrane = null, manualLoad = null } = {}) {
  const m = new FemModel(6);
  m.addNode(1, 0.0, 0.0, 0.0);
  m.addNode(2, L, 0.0, 0.0);
  m.addNode(3, L, L, 0.0);
  m.addNode(4, 0.0, L, 0.0);
  m.addShell4(1, [1, 2, 3, 4], E, nu, t, 0.0, null);
  if (membrane) m.setShellMembraneLoad(1, membrane[0], membrane[1]);
  if (manualLoad) {
    for (const n of [1, 2, 3, 4]) {
      m.addLoad(n, 0, manualLoad[0]);
      m.addLoad(n, 1, manualLoad[1]);
    }
  }
  // 面内 3 个刚体模态（u1,v1,v2）+ 3 个非共线点的 w=0（消面外刚体模态）
  m.fixNode(1, [0, 1]);
  m.fixNode(2, [1]);
  m.fixNode(1, [2]);
  m.fixNode(2, [2]);
  m.fixNode(4, [2]);
  return m;
}

// ---- 1. 方板面内拉伸：离散精确解 vs 数值，并与手工节点力对拍 ----
{
  const q = 1000.0; // N/m²，沿 +e1
  const area = L * L;
  const m = singleSquare({ membrane: [q, 0.0] });
  const u = m.solveStatic().displacements;

  // 解析（离散精确解，符号积分导出）：u = C·q·L²/(E·t)
  const s = (q * L * L) / (E * t);
  const C = [
    [0.0, 0.0],
    [68.0 / 45.0, 0.0],
    [253.0 / 90.0, -209.0 / 180.0],
    [299.0 / 90.0, 31.0 / 36.0],
  ];
  for (let i = 0; i < 4; i++) {
    check(`面内拉伸 节点${i + 1} ux vs 解析`, u[6 * i], C[i][0] * s, 1e-9);
    check(`面内拉伸 节点${i + 1} uy vs 解析`, u[6 * i + 1], C[i][1] * s, 1e-9);
  }

  // 与手工一致节点力模型对拍（证明 wasm 绑定把两个分量传对了）
  const mm = singleSquare({ manualLoad: [(area / 4.0) * q, 0.0] });
  const um = mm.solveStatic().displacements;
  let maxDiff = 0;
  let scale = 0;
  for (let i = 0; i < u.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(u[i] - um[i]));
    scale = Math.max(scale, Math.abs(u[i]));
  }
  checkTrue(
    maxDiff <= 1e-12 * scale,
    "setShellMembraneLoad == 手工 f=A/4·q 节点力（位移）",
    `maxDiff=${maxDiff.toExponential(3)}, scale=${scale.toExponential(3)}`
  );

  // 反力平衡：ΣR_x = −q·A（只有面内 u_x 约束提供 x 反力）
  const R = m.solveStatic().reactions;
  let sumRx = 0;
  for (let i = 0; i < 4; i++) sumRx += R[6 * i];
  check("面内拉伸 ΣR_x = −q·A", sumRx, -q * area, 1e-9);
}

// ---- 2. 面内 + 法向同时：位移线性叠加 ----
{
  const q1 = 900.0;
  const q2 = -450.0;
  const p = -1200.0;
  const build = (pressure, membrane) => {
    const m = new FemModel(6);
    m.addNode(1, 0.0, 0.0, 0.0);
    m.addNode(2, 2.0, 0.0, 0.0);
    m.addNode(3, 2.0, 1.0, 0.0);
    m.addNode(4, 0.0, 1.0, 0.0);
    m.addShell4(1, [1, 2, 3, 4], E, nu, 0.1, 0.0, pressure);
    if (membrane) m.setShellMembraneLoad(1, membrane[0], membrane[1]);
    m.fixNode(1, [0, 1, 2, 3, 4, 5]);
    m.fixNode(4, [0, 1, 2, 3, 4, 5]);
    return m.solveStatic().displacements;
  };
  const up = build(p, null);
  const um = build(null, [q1, q2]);
  const ub = build(p, [q1, q2]);
  let maxDiff = 0;
  let scale = 0;
  for (let i = 0; i < ub.length; i++) {
    maxDiff = Math.max(maxDiff, Math.abs(ub[i] - (up[i] + um[i])));
    scale = Math.max(scale, Math.abs(ub[i]));
  }
  checkTrue(
    maxDiff <= 1e-12 * scale,
    "面内 + 法向：位移 = 分别施加之和（线性叠加）",
    `maxDiff=${maxDiff.toExponential(3)}, scale=${scale.toExponential(3)}`
  );
  checkTrue(
    up.some((v) => v !== 0) && um.some((v) => v !== 0),
    "两种荷载都产生了非零位移（叠加不是 0+0）"
  );
}

// ---- 3. 方向：四边全固定板的面内牵引方向 = arctan(q2/q1) ----
{
  const q1 = 3000.0;
  const q2 = 4000.0;
  const area = 2.0; // 2×1 矩形
  const m = new FemModel(6);
  m.addNode(1, 0.0, 0.0, 0.0);
  m.addNode(2, 2.0, 0.0, 0.0);
  m.addNode(3, 2.0, 1.0, 0.0);
  m.addNode(4, 0.0, 1.0, 0.0);
  m.addShell4(1, [1, 2, 3, 4], E, nu, 0.1, 0.0, null);
  m.setShellMembraneLoad(1, q1, q2);
  for (const n of [1, 2, 3, 4]) m.fixNode(n, [0, 1, 2, 3, 4, 5]);
  const R = m.solveStatic().reactions;
  const theta = Math.atan2(q2, q1);
  for (let i = 0; i < 4; i++) {
    const rx = R[6 * i];
    const ry = R[6 * i + 1];
    // 反力 = −f_equiv；荷载方向 = atan2(−ry, −rx)
    const got = Math.atan2(-ry, -rx);
    checkTrue(
      Math.abs(got - theta) < 1e-6,
      `固定板节点${i + 1} 面内牵引方向 = arctan(q2/q1)`,
      `got=${got.toFixed(9)}, want=${theta.toFixed(9)}`
    );
    check(`固定板节点${i + 1} 反力 x = −A/4·q1`, -rx, (area / 4.0) * q1, 1e-12);
    check(`固定板节点${i + 1} 反力 y = −A/4·q2`, -ry, (area / 4.0) * q2, 1e-12);
  }
}

// ---- 4. 零荷载 / 覆盖：逐位一致 ----
{
  const u0 = singleSquare().solveStatic().displacements;
  const u1 = singleSquare({ membrane: [0.0, 0.0] }).solveStatic().displacements;
  let same = u0.length === u1.length;
  for (let i = 0; same && i < u0.length; i++) same = Object.is(u0[i], u1[i]);
  checkTrue(same, "setShellMembraneLoad(0,0) 与不设逐位一致");

  // 先设非零、再清零：与不设逐位一致
  const m = singleSquare();
  m.setShellMembraneLoad(1, 123.0, -456.0);
  m.setShellMembraneLoad(1, 0.0, 0.0);
  const u2 = m.solveStatic().displacements;
  same = u0.length === u2.length;
  for (let i = 0; same && i < u0.length; i++) same = Object.is(u0[i], u2[i]);
  checkTrue(same, "非零覆盖为 (0,0) 后与不设逐位一致");

  // 重复调用覆盖：先 (999,999) 再 (q1,q2) == 直接 (q1,q2)
  const direct = singleSquare({ membrane: [1200.0, -800.0] }).solveStatic().displacements;
  const mm = singleSquare({ membrane: [999.0, 999.0] });
  mm.setShellMembraneLoad(1, 1200.0, -800.0);
  const covered = mm.solveStatic().displacements;
  same = direct.length === covered.length;
  for (let i = 0; same && i < direct.length; i++) same = Object.is(direct[i], covered[i]);
  checkTrue(same, "重复调用 setShellMembraneLoad 覆盖（逐位一致）");
}

// ---- 5. 错误码 ----
{
  // 非 shell4 → NOT_IMPLEMENTED
  const qm = new FemModel(2);
  qm.addNode(1, 0.0, 0.0, 0.0);
  qm.addNode(2, 1.0, 0.0, 0.0);
  qm.addNode(3, 1.0, 1.0, 0.0);
  qm.addNode(4, 0.0, 1.0, 0.0);
  qm.addQuad4(1, [1, 2, 3, 4], E, nu, 0.1, false);
  checkCode(
    () => qm.setShellMembraneLoad(1, 100.0, 200.0),
    "NOT_IMPLEMENTED",
    "非 shell4 → NOT_IMPLEMENTED"
  );

  const sm = singleSquare();
  checkCode(
    () => sm.setShellMembraneLoad(1, Number.NaN, 0.0),
    "INVALID_MODEL",
    "NaN → INVALID_MODEL"
  );
  checkCode(
    () => sm.setShellMembraneLoad(1, 0.0, Number.POSITIVE_INFINITY),
    "INVALID_MODEL",
    "Infinity → INVALID_MODEL"
  );
  checkCode(
    () => sm.setShellMembraneLoad(999, 1.0, 2.0),
    "UNKNOWN_ELEMENT",
    "未知单元 → UNKNOWN_ELEMENT"
  );
  // 合法调用不抛错
  let ok = true;
  try {
    sm.setShellMembraneLoad(1, -350.0, 250.0);
  } catch {
    ok = false;
  }
  checkTrue(ok, "合法膜荷载不抛错");
}

if (failures > 0) {
  console.error(`\n${failures} 项断言失败`);
  process.exit(1);
}
console.log("\n全部通过");

// 壳/膜**面内初始应变**（面应变荷载）的 wasm 冒烟测试。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-shell-initial-strain.mjs
//
// 断言：
//   1. **自由纯膜/壳**（`addMembrane4` / `addShell4` / `addShell3` / `addMembrane3`，含局部轴旋转）：
//      均匀 ε0 → 位移 u = ε0·x（局部系下一致应变模式，1e-12）；
//   2. **全固定膜/壳**（`addMembrane4` / `addShell4` / `addShell3` / `addMembrane3`）：
//      σ = −Dm·ε0（从 wasm 的 `elementForces` 反推，1e-9）；
//   3. `setElementInitialStrain2D` 拒绝 `NaN`/`Infinity`（ex/ey/gxy）/ 未知单元 / `plate4` / `plate3`；
//   4. 标量 `setElementInitialStrain` 对膜显式拒绝，并点名 2D 入口。
//
// 符号：+ε0 是**无应力应变**；受约束时 σ = Dm·(ε − ε0)。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

const E = 200e9;
const nu = 0.3;
const t = 0.1;

let failures = 0;

function check(name, actual, expected, tol) {
  const denom = Math.max(Math.abs(expected), 1e-300);
  const rel = Math.abs(actual - expected) / denom;
  const ok = rel <= tol;
  console.log(
    `${ok ? "ok  " : "FAIL"} ${name}: 实际 ${actual.toExponential(9)} 期望 ${expected.toExponential(9)} (相对误差 ${rel.toExponential(2)})`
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

/** 单元素单位正方形纯膜（局部基 = 全局 XY）。 */
function membrane({ ex = 0, ey = 0, gxy = 0, clamped = false } = {}) {
  const m = new FemModel(6);
  m.addNode(1, 0.0, 0.0, 0.0);
  m.addNode(2, 1.0, 0.0, 0.0);
  m.addNode(3, 1.0, 1.0, 0.0);
  m.addNode(4, 0.0, 1.0, 0.0);
  m.addMembrane4(1, [1, 2, 3, 4], E, nu, t, 0.0);
  m.setElementInitialStrain2D(1, ex, ey, gxy);
  if (clamped) {
    // 四边固定（所有 6 分量）；纯膜的 w/θ 本就由零刚度自动约束。
    for (const n of [1, 2, 3, 4]) m.fixNode(n, [0, 1, 2, 3, 4, 5]);
  } else {
    // 只约束 3 个面内刚体模态（平移 2 + 转动 1）。
    m.fixNode(1, [0, 1]);
    m.fixNode(2, [1]);
    // 面外刚体模态：三点 w=0（与既有 smoke-membrane.mjs 同一约束）。
    m.fixNode(1, [2]);
    m.fixNode(2, [2]);
    m.fixNode(4, [2]);
  }
  return m;
}

// ---- 1. 自由纯膜：u = ε0·x ----
{
  const [ex, ey] = [1.0e-3, -2.0e-4];
  const m = membrane({ ex, ey });
  const r = m.solveStatic();
  const u = r.displacements;
  check("自由膜 节点2 ux = εx0·L", u[6], ex, 1e-12);
  check("自由膜 节点3 ux = εx0·L", u[12], ex, 1e-12);
  check("自由膜 节点3 uy = εy0·L", u[13], ey, 1e-12);
  check("自由膜 节点4 uy = εy0·L", u[19], ey, 1e-12);
  console.log(
    `     位移：u(1,1) = (${u[12].toExponential(6)}, ${u[13].toExponential(6)}) m`
  );
}

// ---- 2. 四边固定纯膜：σ = −Dm·ε0（从 elementForces 反推） ----
{
  const [ex, ey] = [1.0e-3, -4.0e-4];
  const m = membrane({ ex, ey, clamped: true });
  const r = m.solveStatic();
  const f = r.elementForces; // 24 = 4 节点 × 6
  // 单位正方形 Q4、u = 0：f_int = −f_equiv；节点 1 的 x/y 端力 =
  // −t/2·σxx、−t/2·σyy（gxy = 0 时），故 σ = −2·f_int/t。
  const sigxx = (-2.0 * f[0]) / t;
  const sigyy = (-2.0 * f[1]) / t;
  const c = E / (1.0 - nu * nu);
  check("固定膜 σxx = −Dm·ε0（x）", sigxx, -c * (ex + nu * ey), 1e-9);
  check("固定膜 σyy = −Dm·ε0（y）", sigyy, -c * (ey + nu * ex), 1e-9);
  // 自平衡：ΣR = 0（均匀无应力应变的等效节点荷载自平衡）
  const R = r.reactions;
  const sumRx = R[0] + R[6] + R[12] + R[18];
  const sumRy = R[1] + R[7] + R[13] + R[19];
  checkTrue(
    Math.abs(sumRx) <= 1e-9 * Math.abs(sigxx * t),
    "固定膜 ΣRx = 0",
    `ΣRx=${sumRx.toExponential(3)}`
  );
  checkTrue(
    Math.abs(sumRy) <= 1e-9 * Math.abs(sigyy * t),
    "固定膜 ΣRy = 0",
    `ΣRy=${sumRy.toExponential(3)}`
  );
  console.log(
    `     应力：σ = (${sigxx.toExponential(6)}, ${sigyy.toExponential(6)}, 0) Pa`
  );
}

// ---- 3. addShell4 / addShell3 / addMembrane3（含局部轴旋转 30°） ----
function buildRotated2D({ kind, angle = 0, ex = 0, ey = 0, gxy = 0, clamped = false }) {
  const m = new FemModel(6);
  const c = Math.cos(angle);
  const s = Math.sin(angle);
  const rot = (x, y) => [c * x - s * y, s * x + c * y, 0.0];
  const isQuad = kind === "shell4" || kind === "membrane4";
  const coords = isQuad
    ? [rot(0, 0), rot(1, 0), rot(1, 1), rot(0, 1)]
    : [rot(0, 0), rot(1, 0), rot(0, 1)];
  coords.forEach(([x, y, z], idx) => m.addNode(idx + 1, x, y, z));
  const nodes = isQuad ? [1, 2, 3, 4] : [1, 2, 3];
  if (kind === "shell4") m.addShell4(1, nodes, E, nu, t, 0.0, null);
  else if (kind === "membrane4") m.addMembrane4(1, nodes, E, nu, t, 0.0);
  else if (kind === "shell3") m.addShell3(1, nodes, E, nu, t);
  else if (kind === "membrane3") m.addMembrane3(1, nodes, E, nu, t, 0.0);
  m.setElementInitialStrain2D(1, ex, ey, gxy);

  if (clamped) {
    for (const n of nodes) m.fixNode(n, [0, 1, 2, 3, 4, 5]);
  } else {
    // 消除面内 3 刚体模态 + 面外 3 刚体模态（不用 setNodeAxes，兼容纯膜 membrane3）
    m.fixNode(1, [0, 1, 2]);
    m.fixNode(2, [1, 2]);
    m.fixNode(isQuad ? 4 : 3, [2]);
  }
  return { m, c, s, isQuad };
}

for (const kind of ["shell4", "shell3", "membrane3"]) {
  const angle = Math.PI / 6; // 30° 旋转，验证局部 e1/e2 映射
  const [ex, ey, gxy] = [8.0e-4, -3.0e-4, 4.0e-4];
  // 3a. 自由膨胀：局部坐标系下轴向伸长 (ex, ey) 与工程剪应变 gxy 为刚体转动不变量
  {
    const { m, c, s, isQuad } = buildRotated2D({ kind, angle, ex, ey, gxy, clamped: false });
    const r = m.solveStatic();
    const u = r.displacements;
    const idxY = (isQuad ? 3 : 2) * 6;
    const epsE1 = c * u[6] + s * u[7];
    const epsE2 = -s * u[idxY] + c * u[idxY + 1];
    const gam12 = (-s * u[6] + c * u[7]) + (c * u[idxY] + s * u[idxY + 1]);
    check(`${kind} (30°) 自由膨胀 局部 ε_e1 = εx0`, epsE1, ex, 1e-11);
    check(`${kind} (30°) 自由膨胀 局部 ε_e2 = εy0`, epsE2, ey, 1e-11);
    check(`${kind} (30°) 自由膨胀 局部 γ_12 = γxy0`, gam12, gxy, 1e-11);
  }
  // 3b. 全固定应力：局部系下 σ = −Dm·ε0（含剪应变 γxy0）
  {
    const { m, c, s, isQuad } = buildRotated2D({ kind, angle, ex, ey, gxy, clamped: true });
    const r = m.solveStatic();
    const f = r.elementForces;
    const cm = E / (1.0 - nu * nu);
    const gm = E / (2.0 * (1.0 + nu));
    const sigxxExp = -cm * (ex + nu * ey);
    const sigyyExp = -cm * (ey + nu * ex);
    const tauxyExp = -gm * gxy;
    if (isQuad) {
      // 单元正方形四边固定（u=0）：f_int_local(node 2 at (1,0)) = t/2 * [σxx - τxy, -σyy + τxy] ?
      // 用 (f2 + f3)_e1 = t * σxx（x=1 边合力），(f3 + f4)_e2 = t * σyy（y=1 边合力），
      // 对纯剪 γxy0=gxy，先验证正应变和剪应变分开：
      const f2x_loc = c * f[6] + s * f[7];
      const f3x_loc = c * f[12] + s * f[13];
      const f3y_loc = -s * f[12] + c * f[13];
      const f4y_loc = -s * f[18] + c * f[19];
      check(`${kind} (30°) 固定 σxx`, (f2x_loc + f3x_loc) / t, sigxxExp, 1e-9);
      check(`${kind} (30°) 固定 σyy`, (f3y_loc + f4y_loc) / t, sigyyExp, 1e-9);
    } else {
      // 右直角三角形 (0,0)-(1,0)-(0,1)，A = 0.5：
      // 节点 2（∂N2/∂x=1, ∂N2/∂y=0）局部力 = A*t*[σxx, τxy]
      // 节点 3（∂N3/∂x=0, ∂N3/∂y=1）局部力 = A*t*[τxy, σyy]
      const area = 0.5;
      const f2x_loc = c * f[6] + s * f[7];
      const f2y_loc = -s * f[6] + c * f[7];
      const f3y_loc = -s * f[12] + c * f[13];
      check(`${kind} (30°) 固定 σxx`, f2x_loc / (area * t), sigxxExp, 1e-9);
      check(`${kind} (30°) 固定 τxy`, f2y_loc / (area * t), tauxyExp, 1e-9);
      check(`${kind} (30°) 固定 σyy`, f3y_loc / (area * t), sigyyExp, 1e-9);
    }
  }
}

// ---- 4. 错误码 ----
{
  checkCode(
    () => membrane({ ex: NaN }),
    "INVALID_MODEL",
    "setElementInitialStrain2D ex=NaN → INVALID_MODEL"
  );
  checkCode(
    () => membrane({ ey: Infinity }),
    "INVALID_MODEL",
    "setElementInitialStrain2D ey=Infinity → INVALID_MODEL"
  );
  checkCode(
    () => membrane({ gxy: -Infinity }),
    "INVALID_MODEL",
    "setElementInitialStrain2D gxy=-Infinity → INVALID_MODEL"
  );

  const m = new FemModel(6);
  m.addNode(1, 0.0, 0.0, 0.0);
  m.addNode(2, 1.0, 0.0, 0.0);
  m.addNode(3, 1.0, 1.0, 0.0);
  m.addNode(4, 0.0, 1.0, 0.0);
  m.addPlate4(1, [1, 2, 3, 4], E, nu, t, 0.0, null);
  m.addPlate3(2, [1, 2, 3], E, nu, t, 0.0, null);
  checkCode(
    () => m.setElementInitialStrain2D(1, 1e-3, 0.0, 0.0),
    "INVALID_MODEL",
    "plate4 面内初应变 → INVALID_MODEL"
  );
  checkCode(
    () => m.setElementInitialStrain2D(2, 1e-3, 0.0, 0.0),
    "INVALID_MODEL",
    "plate3 面内初应变 → INVALID_MODEL"
  );
  checkCode(
    () => m.setElementInitialStrain2D(99, 1e-3, 0.0, 0.0),
    "UNKNOWN_ELEMENT",
    "未知单元 99 → UNKNOWN_ELEMENT"
  );

  // 标量入口对膜拒绝，并点名 2D 入口
  const m2 = membrane({});
  checkCode(
    () => m2.setElementInitialStrain(1, 1e-3),
    "NOT_IMPLEMENTED",
    "membrane4 标量 ε0 → NOT_IMPLEMENTED"
  );
  try {
    m2.setElementInitialStrain(1, 1e-3);
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    checkTrue(
      msg.includes("setElementInitialStrain2D"),
      "标量入口错误消息点名 setElementInitialStrain2D",
      msg.trim()
    );
  }
}

if (failures > 0) {
  console.error(`\n${failures} 项失败`);
  process.exit(1);
}
console.log("\n全部通过");

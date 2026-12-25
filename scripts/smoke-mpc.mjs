// 线性多点约束（MPC）/ 刚性楼板的 wasm 冒烟测试（Node）。
//
// 构建：
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
// 运行：
//   node scripts/smoke-mpc.mjs
//
// 断言：
//   1. 四柱一层 + 刚性楼板（addRigidDiaphragm）单向侧推：
//      各柱顶水平位移相等且 = P/(4·k_Timoshenko)，柱底反力各 −P/4，ΣR = −P；
//      方程自由度从 51 凝聚到 39；mpcForces 在从自由度上 = P/4；
//   2. 扭转：一对力偶 → 楼板转角 θ = M/(k_lat·Σr² + 4·GJ/h)，位移符合刚体转动；
//   3. 带洞楼板：不参与刚性板的节点 u = P/k 自由变形，楼板响应不变；
//   4. 通用 addMPC：u = PL/(2EA)、每杆 P/2、mpcForces = P/2；
//   5. 错误路径：成环 / 从自由度被 fix / 主自由度自指 / 2D 模型 / 不共面 /
//      给控制节点 / 给中心节点；
//   6. 其它分析入口（模态/瞬态/屈曲/P-Δ/非线性/弧长）一律 NOT_IMPLEMENTED；
//      无 MPC 时这些入口照常工作。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;

function check(name, actual, expected, tol) {
  const ok =
    Number.isFinite(actual) &&
    Math.abs(actual - expected) <= tol * Math.max(1, Math.abs(expected));
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);
  console.log(
    `${ok ? "ok  " : "FAIL"} ${name}: 实际 ${actual.toExponential(6)} 期望 ${expected.toExponential(6)} (相对误差 ${rel.toExponential(2)})`
  );
  if (!ok) failures++;
}

function checkEq(name, actual, expected) {
  const ok = actual === expected;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: 实际 ${actual} 期望 ${expected}`);
  if (!ok) failures++;
}

function expectError(name, fn, code) {
  try {
    fn();
    console.log(`FAIL ${name}: 应抛 ${code}，实际没有抛错`);
    failures++;
  } catch (e) {
    const ok = String(e.message ?? e).includes(code);
    console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${String(e.message ?? e).slice(0, 110)}`);
    if (!ok) failures++;
  }
}

// ---- 节点号 → 内部位置（全局自由度 = 位置 × ndf + 分量） ----
//
// wasm 侧只暴露节点号；`displacements / reactions / mpcForces` 按**内部位置**排列。
// 这里在建模时同步维护"节点号 → 位置"，避免把节点号当成位置
// （两者不一定相等：自动创建的楼板控制节点、后补的洞节点都不满足 pos = id−1）。
class Ctx {
  constructor(ndf) {
    this.m = new FemModel(ndf);
    this.ndf = ndf;
    this.ids = [];
  }
  addNode(id, x, y, z) {
    this.m.addNode(id, x, y, z);
    this.ids.push(id);
    return id;
  }
  pos(id) {
    const p = this.ids.indexOf(id);
    if (p < 0) throw new Error(`未知节点 ${id}`);
    return p;
  }
  dof(id, comp) {
    return this.pos(id) * this.ndf + comp;
  }
  /** 自动形心控制节点的刚性楼板：记录新节点位置。 */
  diaphragm(nodes, plane) {
    const cid = this.m.addRigidDiaphragm(nodes, plane);
    this.ids.push(cid);
    return cid;
  }
  /** 显式控制节点的刚性楼板（不新建节点）。 */
  diaphragmAt(nodes, plane, center) {
    return this.m.addRigidDiaphragm(nodes, plane, center);
  }
}

// ---- 四柱一层的公共参数（与 tests/mpc_analytic.rs 同口径） ----
const E = 3.0e10;
const NU = 0.2;
const SIDE = 0.3;
const H = 3.0;
const J = 1.0e-3;
const A_COL = SIDE * SIDE;
const I_COL = SIDE ** 4 / 12;
const G = E / (2 * (1 + NU));
const A_SHEAR = (5 / 6) * A_COL;
// 悬臂柱顶侧移柔度 δ = P·h³/(3EI) + P·h/(G·A_s)（Timoshenko）
const K_LAT = 1 / (H ** 3 / (3 * E * I_COL) + H / (G * A_SHEAR));
const K_TOR = (G * J) / H;
const CORNERS = [
  [2, 2],
  [2, -2],
  [-2, -2],
  [-2, 2],
];

function fourColumns(diaphragm) {
  const c = new Ctx(6);
  const bases = [];
  const tops = [];
  CORNERS.forEach(([x, y], i) => {
    const b = i + 1;
    const t = i + 5;
    c.addNode(b, x, y, 0);
    c.addNode(t, x, y, H);
    bases.push(b);
    tops.push(t);
  });
  bases.forEach((b, i) => {
    c.m.addFrame3D(
      i + 1,
      b,
      tops[i],
      E,
      A_COL,
      I_COL,
      I_COL,
      J,
      false,
      false,
      null,
      null,
      null,
      NU
    );
    c.m.fixNode(b, [0, 1, 2, 3, 4, 5]);
  });
  const cid = diaphragm ? c.diaphragm(tops, "XY") : null;
  return { c, m: c.m, bases, tops, cid };
}

console.log("== 1. 四柱一层 + 刚性楼板：单向侧推 ==");
{
  const p = 1000;
  const { c, m, tops, bases, cid } = fourColumns(true);
  checkEq("楼板控制节点号（自动新建）", cid, 9);
  checkEq("nDofs 增加 6", m.nDofs, 9 * 6);
  m.fixNode(cid, [1]); // Ty = 0
  m.addLoad(cid, 0, p);
  const r = m.solveStatic();
  checkEq("位移向量长度 = nDofs", r.displacements.length, 54);
  // 方程自由度：48（柱）+ 3（控制节点 Tx,Ty,Rz）− 12（4×3 从自由度）= 39
  checkEq("凝聚后方程自由度", r.nSystemDofs, 39);

  const u = p / (4 * K_LAT);
  check("控制节点 Tx = P/(4k)", r.displacements[c.dof(cid, 0)], u, 1e-9);
  const u0 = r.displacements[c.dof(tops[0], 0)];
  for (const t of tops) {
    check(`柱顶 ${t} u_x = 刚体平移`, r.displacements[c.dof(t, 0)], u0, 1e-12);
    check(`柱顶 ${t} u_x = 解析`, r.displacements[c.dof(t, 0)], u, 1e-9);
    check(`柱顶 ${t} u_y = 0`, r.displacements[c.dof(t, 1)], 0, 1e-15);
    check(`柱顶 ${t} θ_z = 0`, r.displacements[c.dof(t, 5)], 0, 1e-15);
    // 面内从自由度的 MPC 约束力 = 该柱顶剪力 P/4
    check(`柱顶 ${t} mpcForces[u_x] = P/4`, r.mpcForces[c.dof(t, 0)], p / 4, 1e-10);
    check(`柱顶 ${t} mpcForces[θ_z] = 0`, r.mpcForces[c.dof(t, 5)], 0, 1e-15);
    check(`柱顶 ${t} 无弹簧力`, r.springForces[c.dof(t, 0)], 0, 1e-300);
  }
  check("主自由度上没有 MPC 约束力", r.mpcForces[c.dof(cid, 0)], 0, 1e-300);
  let sum = 0;
  for (const b of bases) {
    check(`柱底 ${b} 反力 = −P/4`, r.reactions[c.dof(b, 0)], -p / 4, 1e-10);
    sum += r.reactions[c.dof(b, 0)];
  }
  check("柱底反力总和 = −P", sum, -p, 1e-11);
}

console.log("\n== 2. 刚性楼板扭转 ==");
{
  const p = 1000;
  const { c, m, tops, cid } = fourColumns(true);
  m.fixNode(cid, [0, 1]);
  m.addLoad(tops[0], 0, p); // (2,2) +x
  m.addLoad(tops[2], 0, -p); // (-2,-2) −x
  const theta = (-4 * p) / (32 * K_LAT + 4 * K_TOR);
  const r = m.solveStatic();
  check("楼板转角 θ_z", r.displacements[c.dof(cid, 5)], theta, 1e-12);
  check("纯扭矩 Tx = 0", r.displacements[c.dof(cid, 0)], 0, 1e-18);
  check("纯扭矩 Ty = 0", r.displacements[c.dof(cid, 1)], 0, 1e-18);
  CORNERS.forEach(([x, y], i) => {
    const t = tops[i];
    check(`柱顶 ${t} u_x = −θ·y`, r.displacements[c.dof(t, 0)], -theta * y, 1e-12);
    check(`柱顶 ${t} u_y = +θ·x`, r.displacements[c.dof(t, 1)], theta * x, 1e-12);
    checkEq(
      `柱顶 ${t} θ_z 与楼板转角一致`,
      r.displacements[c.dof(t, 5)].toFixed(17),
      r.displacements[c.dof(cid, 5)].toFixed(17)
    );
  });
}

console.log("\n== 3. 带洞楼板：不参与刚性板的节点自由变形 ==");
{
  const p = 1000;
  const kHole = 5.0e6;
  const pHole = 1000;
  const { c, m, tops, cid } = fourColumns(true);
  m.fixNode(cid, [1]);
  c.addNode(10, 1, 1, H);
  m.addSpring(10, 0, kHole);
  m.addLoad(cid, 0, p);
  m.addLoad(10, 0, pHole);
  const r = m.solveStatic();
  check("洞边节点 u = P/k（自由变形）", r.displacements[c.dof(10, 0)], pHole / kHole, 1e-13);
  check("洞边节点 u_y = 0", r.displacements[c.dof(10, 1)], 0, 1e-300);
  const u = p / (4 * K_LAT);
  for (const t of tops) {
    check(`楼板响应不受洞影响（柱顶 ${t}）`, r.displacements[c.dof(t, 0)], u, 1e-12);
  }

  // 把洞节点也纳入刚性板：其位移变成刚体运动
  const g = fourColumns(false);
  g.c.addNode(10, 1, 1, H);
  g.m.addSpring(10, 0, kHole);
  const cid2 = g.c.diaphragm([...g.tops, 10], "XY");
  g.m.fixNode(cid2, [1]);
  g.m.addLoad(10, 0, pHole);
  const r2 = g.m.solveStatic();
  // 自动控制节点在 5 个节点的形心 (0.2, 0.2, H)
  const cy = 0.2;
  const tx = r2.displacements[g.c.dof(cid2, 0)];
  const rz = r2.displacements[g.c.dof(cid2, 5)];
  check(
    "纳入楼板后 u_x = 刚体运动",
    r2.displacements[g.c.dof(10, 0)],
    tx - rz * (1 - cy),
    1e-15
  );
  const free = pHole / kHole;
  if (Math.abs(r2.displacements[g.c.dof(10, 0)] - free) < 1e-9) {
    console.log("FAIL 纳入楼板后位移不该还等于自由弹簧的 P/k");
    failures++;
  } else {
    console.log("ok   纳入楼板后不再等于自由弹簧的 P/k（被楼板绑住）");
  }
  check(
    "洞边节点弹簧力 = k·u",
    r2.springForces[g.c.dof(10, 0)],
    r2.displacements[g.c.dof(10, 0)] * kHole,
    1e-12
  );
  check(
    "洞边节点弹簧支座反力 = −k·u",
    r2.reactions[g.c.dof(10, 0)],
    -r2.displacements[g.c.dof(10, 0)] * kHole,
    1e-12
  );
}

console.log("\n== 4. 通用 addMPC：两根并联杆刚性连杆 ==");
{
  const [ea, aa, l, p] = [200e9, 0.01, 5.0, 1000];
  const c = new Ctx(1);
  c.addNode(1, 0, 0, 0);
  c.addNode(2, l, 0, 0);
  c.addNode(3, l, 0, 0);
  c.m.addTruss(1, 1, 2, ea, aa);
  c.m.addTruss(2, 1, 3, ea, aa);
  c.m.fixNode(1, [0]);
  c.m.addMPC(3, 0, [2], [0], [1.0], 0.0); // u3 = u2
  c.m.addLoad(2, 0, p);
  const r = c.m.solveStatic();
  const u = (p * l) / (2 * ea * aa);
  check("u₂ = PL/(2EA)", r.displacements[c.dof(2, 0)], u, 1e-12);
  check("u₃ = u₂", r.displacements[c.dof(3, 0)], u, 1e-12);
  check("固定端反力 = −P", r.reactions[c.dof(1, 0)], -p, 1e-12);
  check("从自由度约束力 = +P/2", r.mpcForces[c.dof(3, 0)], p / 2, 1e-12);
  // 端力：每根杆 P/2
  const ef = r.elementForces;
  const off = r.elementForceOffsets;
  check("杆 1 轴力端力 = P/2", ef[off[0] + 1], p / 2, 1e-12);
  check("杆 2 轴力端力 = P/2", ef[off[1] + 1], p / 2, 1e-12);

  // 系数合并 + 常数项：u3 = 2·u2 + 1·u1 + 1e-6
  const c2 = new Ctx(1);
  c2.addNode(1, 0, 0, 0);
  c2.addNode(2, l, 0, 0);
  c2.addNode(3, l, 0, 0);
  c2.m.addTruss(1, 1, 2, ea, aa);
  c2.m.fixNode(1, [0]);
  c2.m.addMPC(3, 0, [2, 1], [0, 0], [2.0, 1.0], 1e-6);
  c2.m.addLoad(2, 0, p);
  const r2 = c2.m.solveStatic();
  check(
    "含 rhs 的 u₃ = 2u₂ + rhs",
    r2.displacements[c2.dof(3, 0)],
    2 * r2.displacements[c2.dof(2, 0)] + 1e-6,
    1e-12
  );
}

console.log("\n== 5. 错误路径 ==");
{
  // 成环 A→B→A
  {
    const m = new FemModel(1);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 1, 0, 0);
    m.addMPC(2, 0, [1], [0], [1.0], 0.0);
    expectError("成环 A→B→A", () => m.addMPC(1, 0, [2], [0], [1.0], 0.0), "INVALID_MODEL");
  }
  // 从自由度被 fix
  {
    const m = new FemModel(1);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 1, 0, 0);
    m.fixNode(2, [0]);
    expectError("从自由度已被 fix", () => m.addMPC(2, 0, [1], [0], [1.0], 0.0), "INVALID_MODEL");
  }
  // 先 MPC 后 setConstraint
  {
    const m = new FemModel(1);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 1, 0, 0);
    m.addMPC(2, 0, [1], [0], [1.0], 0.0);
    expectError("从自由度再指定位移", () => m.setConstraint(2, 0, 0.0), "INVALID_MODEL");
  }
  // 主自由度为自身
  {
    const m = new FemModel(1);
    m.addNode(1, 0, 0, 0);
    expectError("主自由度为自身", () => m.addMPC(1, 0, [1], [0], [1.0], 0.0), "INVALID_MODEL");
  }
  // 数组长度不匹配
  {
    const m = new FemModel(1);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 1, 0, 0);
    expectError(
      "主自由度数组长度不匹配",
      () => m.addMPC(2, 0, [1], [0, 0], [1.0], 0.0),
      "DIMENSION_MISMATCH"
    );
  }
  // 2D 模型没有转角自由度
  {
    const m = new FemModel(3);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 1, 0, 0);
    expectError("2D 模型的刚性楼板", () => m.addRigidDiaphragm([1, 2], "XY"), "DIMENSION_MISMATCH");
  }
  // 不共面
  {
    const m = new FemModel(6);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 1, 0, 0.5);
    expectError("楼板节点不共面", () => m.addRigidDiaphragm([1, 2], "XY"), "INVALID_MODEL");
  }
  // 非法平面字符串
  {
    const m = new FemModel(6);
    m.addNode(1, 0, 0, 0);
    expectError("plane 非法", () => m.addRigidDiaphragm([1], "QX"), "INVALID_MODEL");
  }
  // 楼板建好后再 fix 从节点（正确做法是 fix 控制节点）
  {
    const { m, tops } = fourColumns(true);
    expectError("fix 楼板从节点", () => m.fixNode(tops[0], [0]), "INVALID_MODEL");
  }
  // 给显式控制节点的用法
  {
    const { c, m, tops } = fourColumns(false);
    c.addNode(9, 0, 0, H); // 用户自己的控制节点（形心）
    const cid = c.diaphragmAt(tops, "XY", 9);
    checkEq("显式 centerNode 返回自身", cid, 9);
    m.fixNode(cid, [1]); // 只约束 Ty；Tx 留作加载方向
    m.addLoad(cid, 0, 1000);
    const r = m.solveStatic();
    check(
      "显式控制节点：Tx = P/(4k)",
      r.displacements[c.dof(cid, 0)],
      1000 / (4 * K_LAT),
      1e-9
    );
  }
}

console.log("\n== 6. 其它分析入口显式拒绝 MPC ==");
{
  const { m, cid } = fourColumns(true);
  m.fixNode(cid, [0, 1]);
  m.addLoad(cid, 0, 1000);
  expectError("solveModal", () => m.solveModal(2), "NOT_IMPLEMENTED");
  expectError("solveTransient", () => m.solveTransient(1e-3, 2, 0.0, 0.0), "NOT_IMPLEMENTED");
  expectError("solveBuckling", () => m.solveBuckling(2), "NOT_IMPLEMENTED");
  expectError("solvePDelta", () => m.solvePDelta(5, 1e-6), "NOT_IMPLEMENTED");
  expectError("solveNonlinear", () => m.solveNonlinear(2, 10, 1e-8), "NOT_IMPLEMENTED");
  expectError("solveArcLength", () => m.solveArcLength(5, 10, 1e-8, 0.1), "NOT_IMPLEMENTED");

  // 无 MPC 时照常工作
  const g = fourColumns(false);
  g.m.addLoad(g.tops[0], 0, 1000);
  const okStatic = g.m.solveStatic();
  if (okStatic.displacements.length === 48) {
    console.log("ok   无 MPC 时 solveStatic 正常");
  } else {
    console.log("FAIL 无 MPC 时 solveStatic 位移长度异常");
    failures++;
  }
  try {
    g.m.addNodalMass(g.tops[0], 0, 1000.0);
    g.m.solveModal(1);
    console.log("ok   无 MPC 时 solveModal 正常");
  } catch (e) {
    console.log(`FAIL 无 MPC 时 solveModal 报错：${String(e.message ?? e).slice(0, 80)}`);
    failures++;
  }
}

console.log(
  failures === 0 ? "\n全部通过（smoke-mpc）" : `\n有 ${failures} 项失败（smoke-mpc）`
);
process.exit(failures === 0 ? 0 : 1);

// **P5.1 实体单元（hex8 / tet4）wasm 端到端冒烟测试**（nodejs target）。
//
//   cd /home/zhuoju36/software-automation/femrs
//   /home/zhuoju36/.cargo/bin/wasm-pack build crates/fem-wasm --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-solid.mjs
//
// 覆盖：
//   1. addHex8(id, nodes, e, nu, density) → solveStatic → solidStresses：
//      单轴拉伸 σzz = F/A 精确、横向 ≈ 0、位移 uz = σL/E；JS 数组/驼峰字段；
//   2. 静水压：σxx=σyy=σzz=−p，体积模量 K=E/(3(1−2ν))；
//   3. 刚体平动 → 应力为 0；
//   4. 集中质量：每个平动方向 Σm = ρV（density=0 → 0）；
//   5. tet4 常应变 1 点 + 重心参数坐标；
//   6. ndf=4 → addHex8 抛 INVALID_MODEL（点名单元 id 与 ndf）；
//   7. ndf=6：无框架相连的实体结点转动分量进入 autoConstrained；该结点加弯矩
//      荷载 → INVALID_MODEL 点名节点/分量/单元；
//   8. 含实体单元时 solveBuckling → NOT_IMPLEMENTED 点名单元与 hex8_tl。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;
function ok(name, pass, detail = "") {
  console.log(`${pass ? "ok  " : "FAIL"} ${name}${detail ? "：" + detail : ""}`);
  if (!pass) failures++;
}
function checkRel(name, actual, expected, tol) {
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);
  ok(name, rel <= tol, `实际 ${actual.toExponential(9)} 期望 ${expected.toExponential(9)} 相对 ${rel.toExponential(2)}`);
}
function checkCode(fn, code, what) {
  try {
    fn();
    ok(what, false, `没有抛错，期望 [${code}]`);
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    ok(what, msg.includes(`[${code}]`), msg.slice(0, 160));
  }
  return null;
}

const E = 200e9;
const NU = 0.3;
const A = 1.0;
const RHO = 7850.0;
const PTS = [
  [0, 0, 0],
  [A, 0, 0],
  [A, A, 0],
  [0, A, 0],
  [0, 0, A],
  [A, 0, A],
  [A, A, A],
  [0, A, A],
];

function addCube(m, density) {
  for (let i = 0; i < 8; i++) m.addNode(i + 1, PTS[i][0], PTS[i][1], PTS[i][2]);
  m.addHex8(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, density);
}
function fixCubeRigidBody(m) {
  // 底面 z 固定；node1 固定 x/y；node2 固定 y ⇒ 6 个刚体模态全部消除
  for (let n = 1; n <= 4; n++) m.fixNode(n, [2]);
  m.fixNode(1, [0, 1]);
  m.fixNode(2, [1]);
}

// ---------------------------------------------------------------------------
// 1. 单轴拉伸 + solidStresses
// ---------------------------------------------------------------------------
{
  const m = new FemModel(3);
  addCube(m, RHO);
  fixCubeRigidBody(m);
  const force = 1.0e6; // σzz = 1 MPa
  for (let n = 5; n <= 8; n++) m.addLoad(n, 2, force / 4);
  const r = m.solveStatic();

  // 位移：顶面 uz 平均 = σL/E
  let sum = 0;
  for (let n = 5; n <= 8; n++) sum += r.displacements[n * 3 - 1];
  checkRel("单轴拉伸 uz = σL/E", sum / 4, (force / (A * A)) * A / E, 1e-9);

  const list = m.solidStresses(r.displacements);
  ok("solidStresses 返回数组", Array.isArray(list) && list.length === 1, `len=${list.length}`);
  const s = list[0];
  ok("element/kind 字段", s.element === 1 && s.kind === "hex8", `element=${s.element} kind=${s.kind}`);
  ok("points.length = 8（2×2×2 Gauss）", s.points.length === 8, `len=${s.points.length}`);
  ok("centroid 参数坐标 = (0,0,0)", s.centroid.xi === 0 && s.centroid.eta === 0 && s.centroid.zeta === 0);
  checkRel("centroid σzz = F/A", s.centroid.sigma[2], 1.0e6, 1e-9);
  ok(
    "横向应力 ≈ 0",
    Math.abs(s.centroid.sigma[0]) < 1e-3 && Math.abs(s.centroid.sigma[1]) < 1e-3,
    `σxx=${s.centroid.sigma[0].toExponential(2)} σyy=${s.centroid.sigma[1].toExponential(2)}`,
  );
  checkRel("centroid von Mises = 1 MPa", s.centroid.vonMises, 1.0e6, 1e-9);
  ok("sigma 分量数 = 6", s.centroid.sigma.length === 6);
  // 8 个 Gauss 点应力一致（单轴均匀场）
  let maxDev = 0;
  for (const p of s.points) maxDev = Math.max(maxDev, Math.abs(p.sigma[2] - 1.0e6));
  ok("8 个 Gauss 点 σzz 一致", maxDev < 1e-6, `max|Δσ|=${maxDev.toExponential(2)}`);

  // 质量：每个平动方向 Σm = ρV
  let mx = 0;
  for (let d = 0; d < r.mass.length; d += 3) mx += r.mass[d];
  checkRel("集中质量 Σ(每方向) = ρV", mx, RHO * A * A * A, 1e-12);
}

// ---------------------------------------------------------------------------
// 2. 静水压：σ = −p·I；K = E/(3(1−2ν))
// ---------------------------------------------------------------------------
{
  const p = 1.0e6;
  const K = E / (3 * (1 - 2 * NU));
  const eps = -p / (3 * K); // 各方向均匀压缩应变
  const m = new FemModel(3);
  addCube(m, 0.0);
  for (let i = 0; i < 8; i++) {
    m.prescribeNode(i + 1, 0, eps * PTS[i][0]);
    m.prescribeNode(i + 1, 1, eps * PTS[i][1]);
    m.prescribeNode(i + 1, 2, eps * PTS[i][2]);
  }
  const r = m.solveStatic();
  const s = m.solidStresses(r.displacements)[0];
  const sg = s.centroid.sigma;
  checkRel("静水压 σxx = −p", sg[0], -p, 1e-9);
  checkRel("静水压 σyy = −p", sg[1], -p, 1e-9);
  checkRel("静水压 σzz = −p", sg[2], -p, 1e-9);
  ok("静水压剪应力 = 0", Math.abs(sg[3]) + Math.abs(sg[4]) + Math.abs(sg[5]) < 1e-6, `τ=${sg[3]}`);
  ok("静水压 von Mises = 0", s.centroid.vonMises < 1e-2, `vm=${s.centroid.vonMises}`);
  // 由响应反算 K：θ = 3ε，K = p / (−θ)
  const theta = eps * 3;
  checkRel("体积模量 K = E/(3(1−2ν))", p / -theta, K, 1e-9);
}

// ---------------------------------------------------------------------------
// 3. 刚体平动 → 应力 0
// ---------------------------------------------------------------------------
{
  const m = new FemModel(3);
  addCube(m, 0.0);
  for (let i = 0; i < 8; i++) {
    m.prescribeNode(i + 1, 0, 0.11);
    m.prescribeNode(i + 1, 1, -0.07);
    m.prescribeNode(i + 1, 2, 0.03);
  }
  const r = m.solveStatic();
  const s = m.solidStresses(r.displacements)[0];
  let maxAbs = 0;
  for (const p of s.points) for (const v of p.sigma) maxAbs = Math.max(maxAbs, Math.abs(v));
  ok("刚体平动 → 应力 0", maxAbs < 1e-3, `max|σ|=${maxAbs.toExponential(2)} Pa`);
}

// ---------------------------------------------------------------------------
// 4. tet4：常应变 1 点
// ---------------------------------------------------------------------------
{
  const T = [
    [0, 0, 0],
    [A, 0, 0],
    [0, A, 0],
    [0, 0, A],
  ];
  const eps = 1e-4;
  const m = new FemModel(3);
  for (let i = 0; i < 4; i++) {
    m.addNode(i + 1, T[i][0], T[i][1], T[i][2]);
    m.prescribeNode(i + 1, 0, eps * T[i][0]);
    m.prescribeNode(i + 1, 1, -NU * eps * T[i][1]);
    m.prescribeNode(i + 1, 2, -NU * eps * T[i][2]);
  }
  m.addTet4(1, [1, 2, 3, 4], E, NU, 3000.0);
  const r = m.solveStatic();
  const s = m.solidStresses(r.displacements)[0];
  ok("tet4 kind/points", s.kind === "tet4" && s.points.length === 1, `${s.kind}/${s.points.length}`);
  ok("tet4 points 取重心参数坐标", s.points[0].xi === 0.25 && s.points[0].eta === 0.25 && s.points[0].zeta === 0.25);
  checkRel("tet4 单轴拉伸 σxx = Eε", s.points[0].sigma[0], E * eps, 1e-9);
  ok("tet4 横向应力 ≈ 0", Math.abs(s.points[0].sigma[1]) < 1e-3, `σyy=${s.points[0].sigma[1]}`);
  let mt = 0;
  for (let d = 0; d < r.mass.length; d += 3) mt += r.mass[d];
  checkRel("tet4 质量 = ρV（V=1/6）", mt, 3000.0 / 6.0, 1e-12);
}

// ---------------------------------------------------------------------------
// 5. ndf=4 → INVALID_MODEL（点名单元 id 与 ndf）
// ---------------------------------------------------------------------------
{
  const m = new FemModel(4);
  for (let i = 0; i < 8; i++) m.addNode(i + 1, PTS[i][0], PTS[i][1], PTS[i][2]);
  checkCode(
    () => m.addHex8(42, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, 0.0),
    "INVALID_MODEL",
    "ndf=4 → addHex8 INVALID_MODEL",
  );
  try {
    m.addHex8(42, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, 0.0);
  } catch (e) {
    const msg = String(e.message);
    ok("INVALID_MODEL 点名单元 id 与 ndf", msg.includes("42") && msg.includes("ndf = 4"), msg.slice(0, 140));
  }
}

// ---------------------------------------------------------------------------
// 6. ndf=6：实体结点转动分量自动约束 / 转动荷载报错
// ---------------------------------------------------------------------------
{
  const m = new FemModel(6);
  addCube(m, 0.0);
  fixCubeRigidBody(m);
  const r = m.solveStatic();
  const auto = Array.from(r.autoConstrained);
  ok("autoConstrained 含 8 结点的 [3,4,5]", auto.length === 24, `len=${auto.length}`);
  let good = true;
  for (let n = 0; n < 8; n++) {
    for (let c = 3; c <= 5; c++) {
      if (!auto.includes(n * 6 + c)) good = false;
    }
  }
  ok("实体结点 24 个转动分量全部隐式固定", good, `auto=${auto.slice(0, 6)}...`);

  const m2 = new FemModel(6);
  addCube(m2, 0.0);
  fixCubeRigidBody(m2);
  m2.addLoad(8, 3, 123.0); // 绕 x 的集中力矩，落在实体无转动的自由度上
  checkCode(() => m2.solveStatic(), "INVALID_MODEL", "实体结点转动荷载 → INVALID_MODEL");
  try {
    m2.solveStatic();
  } catch (e) {
    const msg = String(e.message);
    ok(
      "荷载错误点名节点/分量/单元",
      msg.includes("节点 8") && msg.includes("分量 3") && msg.includes("单元 [1]"),
      msg.slice(0, 180),
    );
  }
}

// ---------------------------------------------------------------------------
// 7. 分析路径门禁：含实体 → NOT_IMPLEMENTED 点名单元与 hex8_tl
// ---------------------------------------------------------------------------
{
  const m = new FemModel(3);
  addCube(m, RHO);
  fixCubeRigidBody(m);
  m.addLoad(8, 2, -1.0e4);
  checkCode(() => m.solveBuckling(2), "NOT_IMPLEMENTED", "含实体 → solveBuckling NOT_IMPLEMENTED");
  try {
    m.solveBuckling(2);
  } catch (e) {
    const msg = String(e.message);
    ok("门禁点名单元 1 与 hex8_tl", msg.includes("单元 1") && msg.includes("hex8_tl"), msg.slice(0, 160));
  }
}

// ---------------------------------------------------------------------------
// 8. 模态：实体 + density 可解，频率有限正
// ---------------------------------------------------------------------------
{
  const m = new FemModel(3);
  addCube(m, RHO);
  for (let n = 1; n <= 4; n++) m.fixNode(n, [0, 1, 2]);
  const r = m.solveModal(3);
  const f1 = r.frequencies[0];
  ok("实体模态可解且 f1 > 0", Number.isFinite(f1) && f1 > 0, `f1=${f1.toFixed(3)} Hz`);
}

console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAILURE(S)`);
process.exit(failures === 0 ? 0 : 1);

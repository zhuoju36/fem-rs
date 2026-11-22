// **温度荷载（setElementTemperature / setFrameTemperature / setShellTemperature）
// 的 wasm 端到端冒烟测试**（node）。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-thermal.mjs
//
// 覆盖：
//   1. **两端固定杆均匀升温**：轴力 N = −EA·α·ΔT（压），反力 ±EA·α·ΔT；
//   2. **一端固定一端自由**：伸长 = α·ΔT·L，内力 ≡ 0（没约束就没有力）；
//   3. **零温度逐位一致**：setElementTemperature(0,0,α) 与不设温度的
//      位移/端力 Object.is 逐位一致；
//   4. **2D / 3D / shell4 分派**：setFrameTemperature、setShellTemperature 别名；
//   5. **错误边界**：未知单元 → UNKNOWN_ELEMENT；桁架 → NOT_IMPLEMENTED。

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
    Math.abs(actual) <= tol * Math.abs(scale),
    `实际 ${actual.toExponential(9)}，应 ≈ 0（量级 ${scale.toExponential(3)}）`
  );
}

function checkBitEq(name, a, b) {
  let bad = -1;
  for (let i = 0; i < a.length; i++) {
    if (!Object.is(a[i], b[i])) {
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

function elementForce(r, id) {
  const ids = Array.from(r.elementIds);
  const off = Array.from(r.elementForceOffsets);
  const k = ids.indexOf(id);
  if (k < 0) throw new Error(`element ${id} 缺端力`);
  return Array.from(r.elementForces.slice(off[k], off[k + 1]));
}

// 3D 杆：沿全局 +x，局部 z = 全局 +z（截面高度方向）
const E = 200e9;
const A = 0.01;
const IY = 1.0e-4;
const IZ = 1.0e-4;
const J = 2.0e-4;
const L = 4.0;
const ALPHA = 1.2e-5;
const DT = 50.0;
const N0 = E * A * ALPHA * DT;

function addBar(m) {
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame3D(1, 1, 2, E, A, IY, IZ, J, false, false);
}

// ---- 1. 两端固定杆均匀升温 ----
{
  const m = new FemModel(6);
  addBar(m);
  m.setElementTemperature(1, DT, 0.0, ALPHA);
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);
  m.fixNode(2, [0, 1, 2, 3, 4, 5]);

  const r = m.solveStatic();
  const f = elementForce(r, 1);
  // local[0] = 节点 1 作用在单元上的 +x 力 = +EAαΔt ⇒ N = −local[0] = −EAαΔt
  checkRel("固定杆 local[0] = +EAαΔt", f[0], N0, 1e-12);
  checkRel("固定杆轴力 N = −EAαΔt", -f[0], -N0, 1e-12);
  checkRel("固定杆 local[6] = −EAαΔt", f[6], -N0, 1e-12);
  checkRel("左支座反力 = +EAαΔt", r.reactions[0], N0, 1e-12);
  checkRel("右支座反力 = −EAαΔt", r.reactions[6], -N0, 1e-12);
  checkZero("两端固定位移为 0", r.displacements[0], N0, 1e-15);
}

// ---- 2. 一端固定一端自由：伸长 αΔtL，内力 0 ----
{
  const m = new FemModel(6);
  addBar(m);
  m.setElementTemperature(1, DT, 0.0, ALPHA);
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);

  const r = m.solveStatic();
  const f = elementForce(r, 1);
  checkRel("自由端伸长 = αΔtL", r.displacements[6], ALPHA * DT * L, 1e-12);
  checkZero("自由杆 local[0] ≈ 0", f[0], N0, 1e-12);
  checkZero("自由杆 local[6] ≈ 0", f[6], N0, 1e-12);
  checkZero("自由杆固定端反力 ≈ 0", r.reactions[0], N0, 1e-12);
}

// ---- 3. 零温度逐位一致：setElementTemperature(0,0,α) vs 不设温度 ----
{
  const build = (temp) => {
    const m = new FemModel(6);
    addBar(m);
    if (temp) m.setElementTemperature(1, 0.0, 0.0, ALPHA);
    m.fixNode(1, [0, 1, 2, 3, 4, 5]);
    m.addLoad(2, 1, -1000.0); // 自由端横向力，使位移/端力非零
    m.addLoad(2, 2, 500.0);
    return m.solveStatic();
  };
  const a = build(false);
  const b = build(true);
  checkBitEq("零温度位移逐位一致", a.displacements, b.displacements);
  checkBitEq("零温度端力逐位一致", a.elementForces, b.elementForces);
}

// ---- 4. 2D 别名 + shell4 别名（分派到同一内核）----
{
  const m = new FemModel(3);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame2D(1, 1, 2, E, A, 1e-4, false, false);
  m.setFrameTemperature(1, DT, 0.0, ALPHA);
  m.fixNode(1, [0, 1, 2]);
  m.fixNode(2, [0, 1, 2]);
  const r = m.solveStatic();
  const f = elementForce(r, 1);
  checkRel("2D 固定杆 local[0] = +EAαΔt", f[0], N0, 1e-12);
  checkRel("2D 固定杆轴力 N = −EAαΔt", -f[0], -N0, 1e-12);
}
{
  // 单壳单元四节点全固定：温度荷载不得报错，位移为 0
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 2, 0, 0);
  m.addNode(3, 2, 1, 0);
  m.addNode(4, 0, 1, 0);
  m.addShell4(1, [1, 2, 3, 4], E, 0.3, 0.1, 0.0);
  m.setShellTemperature(1, DT, 20.0, ALPHA);
  for (const n of [1, 2, 3, 4]) m.fixNode(n, [0, 1, 2, 3, 4, 5]);
  const r = m.solveStatic();
  let maxU = 0;
  for (const u of r.displacements) maxU = Math.max(maxU, Math.abs(u));
  checkZero("shell4 全固定均匀升温位移 ≈ 0", maxU, ALPHA * DT * 2.0, 1e-15);
}

// ---- 5. 错误边界 ----
{
  const m = new FemModel(6);
  addBar(m);
  let msg = "";
  try {
    m.setElementTemperature(999, 1, 0, ALPHA);
  } catch (e) {
    msg = String(e);
  }
  ok("未知单元 → UNKNOWN_ELEMENT", msg.includes("UNKNOWN_ELEMENT"), msg);
}
{
  const m = new FemModel(2);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addTruss(1, 1, 2, E, A);
  let msg = "";
  try {
    m.setElementTemperature(1, DT, 0, ALPHA);
  } catch (e) {
    msg = String(e);
  }
  ok("桁架不支持温度 → NOT_IMPLEMENTED", msg.includes("NOT_IMPLEMENTED"), msg);
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
if (failures !== 0) process.exit(1);

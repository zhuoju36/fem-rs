// **截面高度入口（setFrameSectionDepth）的 wasm 端到端冒烟测试**（node）。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-section-depth.mjs
//
// 覆盖：
//   1. **矩形截面**：setFrameSectionDepth(真实 h) 与不传（矩形等效 sqrt(12·Iy/A)）
//      的位移 / 端力 / 反力 Object.is 逐位一致；
//   2. **H 型钢**：显式真实 h 与"无 h + ΔTg 缩放补偿"两条路径一致（≤ 1e-12）；
//      并实测不传 h 时按 h_eq/h_real 比例错（证明入口不是空操作）；
//   3. **物理对拍**：两端固定杆的端弯矩 = E·Iy·α·ΔTg/h（显式 h）；
//   4. **边界**：depth ≤ 0 / NaN / Infinity → INVALID_MODEL；
//   5. **单元类型**：shell4 / truss / frame2d → NOT_IMPLEMENTED（消息说清原因）；
//      未知单元 → UNKNOWN_ELEMENT；
//   6. **零梯度**：设置 h 不改变任何结果（逐位一致）。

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

/** 数组逐项差 / 全局量级（用于"数学等价但浮点运算路径不同"的两条路径）。 */
function maxRelDiff(a, b) {
  const scale = Math.max(
    ...[...a, ...b].map((v) => Math.abs(v)),
    1e-300
  );
  let worst = 0;
  for (let i = 0; i < a.length; i++) worst = Math.max(worst, Math.abs(a[i] - b[i]) / scale);
  return worst;
}

function elementForce(r, id) {
  const ids = Array.from(r.elementIds);
  const off = Array.from(r.elementForceOffsets);
  const k = ids.indexOf(id);
  if (k < 0) throw new Error(`element ${id} 缺端力`);
  return r.elementForces.slice(off[k], off[k + 1]);
}

function catchMsg(fn) {
  try {
    fn();
    return "";
  } catch (e) {
    return String(e);
  }
}

// ---------------------------------------------------------------------------
// 常量与建模辅助
// ---------------------------------------------------------------------------

const E = 200e9;
const NU = 0.3;
const ALPHA = 1.2e-5;
const L = 4.0;
const DT_G = 30.0;

// 矩形 b × h（与几何自洽：sqrt(12·Iy/A) 逐位等于 h）
const BR = 0.2;
const HR = 0.4;
const AR = BR * HR;
const IYR = (BR * HR ** 3) / 12;

// H 型钢：翼缘 b × tf、腹板 tw、总高 h（绕强轴 y）
const HB = 0.2;
const HTF = 0.012;
const HTW = 0.008;
const HH = 0.4;
const HA = 2 * HB * HTF + (HH - 2 * HTF) * HTW;
const HIY = (HB * HH ** 3 - (HB - HTW) * (HH - 2 * HTF) ** 3) / 12;
const H_EQ = Math.sqrt((12 * HIY) / HA);

/**
 * 单杆 3D 框架（沿全局 +x，局部 z = 全局 +z）：
 * `fixJ` 给出节点 2 的约束自由度；`depth` 为 null 时不调用 setFrameSectionDepth。
 */
function propped({ a, iy, iz, j, depth, dtg, fixJ = [0, 1, 2] }) {
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  // SAP2000 局部系：梯度沿 +v，对应绕 w 的强轴惯性矩为 iz
  m.addFrame3D(1, 1, 2, E, a, iz, iy, j, false, false);
  if (depth !== null && depth !== undefined) m.setFrameSectionDepth(1, depth);
  m.setElementTemperature(1, 0.0, dtg, ALPHA);
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);
  m.fixNode(2, fixJ);
  return m.solveStatic();
}

function cantilever({ a, iy, iz, j, depth, dtg }) {
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame3D(1, 1, 2, E, a, iy, iz, j, false, false);
  if (depth !== null && depth !== undefined) m.setFrameSectionDepth(1, depth);
  m.setElementTemperature(1, 0.0, dtg, ALPHA);
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);
  m.addLoad(2, 2, -1000.0);
  return m.solveStatic();
}

// ---------------------------------------------------------------------------
// 1. 矩形截面：显式 h 与矩形等效逐位一致
// ---------------------------------------------------------------------------
{
  ok(
    "矩形：矩形等效高度 == 几何高度（逐位）",
    Object.is(Math.sqrt((12 * IYR) / AR), HR),
    `h_eq = ${Math.sqrt((12 * IYR) / AR)}`
  );
  const withH = propped({ a: AR, iy: IYR, iz: IYR, j: 2e-4, depth: HR, dtg: DT_G });
  const equiv = propped({ a: AR, iy: IYR, iz: IYR, j: 2e-4, depth: null, dtg: DT_G });

  const fEquiv = elementForce(equiv, 1);
  ok(
    "超静定杆的温度端力非零（比较不是零 vs 零）",
    fEquiv.some((v) => Math.abs(v) > 1.0),
    `max|f| = ${Math.max(...fEquiv.map(Math.abs)).toExponential(3)}`
  );
  checkBitEq("矩形：显式 h vs 矩形等效 — 位移", withH.displacements, equiv.displacements);
  checkBitEq("矩形：显式 h vs 矩形等效 — 端力", elementForce(withH, 1), fEquiv);
  checkBitEq("矩形：显式 h vs 矩形等效 — 反力", withH.reactions, equiv.reactions);
}

// ---------------------------------------------------------------------------
// 2. H 型钢：显式 h vs ΔTg 缩放补偿（旧补丁）
// ---------------------------------------------------------------------------
{
  ok(
    "H 型钢：矩形等效高度明显偏离真实高度",
    Math.abs(H_EQ - HH) > 0.01,
    `h_real = ${HH}，h_eq = ${H_EQ.toFixed(9)}，比值 h_eq/h_real = ${(H_EQ / HH).toFixed(9)}`
  );

  const newApi = propped({ a: HA, iy: HIY, iz: 1.5e-5, j: 2e-4, depth: HH, dtg: DT_G });
  const compensated = propped({
    a: HA,
    iy: HIY,
    iz: 1.5e-5,
    j: 2e-4,
    depth: null,
    dtg: (DT_G * H_EQ) / HH, // 旧的缩放补偿：ΔTg_kernel = ΔTg_真实·h_eq/h_真实
  });

  const dDisp = maxRelDiff(newApi.displacements, compensated.displacements);
  const dForce = maxRelDiff(elementForce(newApi, 1), elementForce(compensated, 1));
  const dReact = maxRelDiff(newApi.reactions, compensated.reactions);
  ok(
    "H 型钢：新 API vs ΔTg 缩放补偿 — 位移/端力/反力 ≤ 1e-12",
    dDisp <= 1e-12 && dForce <= 1e-12 && dReact <= 1e-12,
    `maxRelDiff: 位移 ${dDisp.toExponential(2)}，端力 ${dForce.toExponential(2)}，反力 ${dReact.toExponential(2)}`
  );

  // 不传 h 时的错误比例（证明入口不是空操作）
  const noApi = propped({ a: HA, iy: HIY, iz: 1.5e-5, j: 2e-4, depth: null, dtg: DT_G });
  const ratio = elementForce(newApi, 1)[5] / elementForce(noApi, 1)[5];
  checkRel("H 型钢：不传 h 时端弯矩按 h_eq/h_real 偏大", ratio, H_EQ / HH, 1e-12);
}

// ---------------------------------------------------------------------------
// 3. 物理对拍：两端固定杆，端弯矩 M_w = -E·Iz·α·ΔTg/h
// ---------------------------------------------------------------------------
{
  const r = propped({
    a: AR,
    iy: IYR,
    iz: IYR,
    j: 2e-4,
    depth: HR,
    dtg: DT_G,
    fixJ: [0, 1, 2, 3, 4, 5], // 两端全固结
  });
  // SAP2000：梯度沿 +v ⇒ f_int(rw1) = local[5] = -E·Iz·α·ΔTg/h
  const expect = (-E * IYR * ALPHA * DT_G) / HR;
  checkRel("两端固定杆 local[5] = -E·Iz·α·ΔTg/h（显式 h）", elementForce(r, 1)[5], expect, 1e-12);
}

// ---------------------------------------------------------------------------
// 4. 边界：depth ≤ 0 / NaN / Infinity → INVALID_MODEL
// ---------------------------------------------------------------------------
{
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame3D(1, 1, 2, E, AR, IYR, IYR, 2e-4, false, false);
  for (const bad of [0, -0.0, -1, NaN, Infinity, -Infinity]) {
    const msg = catchMsg(() => m.setFrameSectionDepth(1, bad));
    ok(
      `depth = ${String(bad)} → INVALID_MODEL`,
      msg.includes("INVALID_MODEL"),
      msg || "（没有抛错）"
    );
  }
  // 合法值不抛错
  const msg = catchMsg(() => m.setFrameSectionDepth(1, HR));
  ok("depth = 0.4（合法）不抛错", msg === "", msg);
}

// ---------------------------------------------------------------------------
// 5. 单元类型边界：shell4 / truss / frame2d → NOT_IMPLEMENTED；未知 → UNKNOWN_ELEMENT
// ---------------------------------------------------------------------------
{
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 2, 0, 0);
  m.addNode(3, 2, 1, 0);
  m.addNode(4, 0, 1, 0);
  m.addShell4(1, [1, 2, 3, 4], E, NU, 0.1, 0.0);
  const msg = catchMsg(() => m.setFrameSectionDepth(1, 0.2));
  ok(
    "对 shell4 调用 → NOT_IMPLEMENTED（说明板厚已在 addShell4 给出）",
    msg.includes("NOT_IMPLEMENTED") && msg.includes("板厚") && msg.includes("addShell4"),
    msg
  );
}
{
  const m = new FemModel(2);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addTruss(1, 1, 2, E, 0.01);
  const msg = catchMsg(() => m.setFrameSectionDepth(1, 0.2));
  ok("对 truss 调用 → NOT_IMPLEMENTED", msg.includes("NOT_IMPLEMENTED"), msg);
}
{
  const m = new FemModel(3);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame2D(1, 1, 2, E, 0.01, 1e-4, false, false);
  const msg = catchMsg(() => m.setFrameSectionDepth(1, 0.2));
  ok("对 frame2d 调用 → NOT_IMPLEMENTED", msg.includes("NOT_IMPLEMENTED"), msg);
}
{
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame3D(1, 1, 2, E, AR, IYR, IYR, 2e-4, false, false);
  const msg = catchMsg(() => m.setFrameSectionDepth(999, 0.4));
  ok("未知单元 → UNKNOWN_ELEMENT", msg.includes("UNKNOWN_ELEMENT"), msg);
}

// ---------------------------------------------------------------------------
// 6. 零梯度：设置 h 逐位无影响；重复调用覆盖旧值
// ---------------------------------------------------------------------------
{
  const withH = cantilever({ a: AR, iy: IYR, iz: IYR, j: 2e-4, depth: HR, dtg: 0.0 });
  const without = cantilever({ a: AR, iy: IYR, iz: IYR, j: 2e-4, depth: null, dtg: 0.0 });
  checkBitEq("零梯度：设置 h 不改变位移", withH.displacements, without.displacements);
  checkBitEq("零梯度：设置 h 不改变端力", elementForce(withH, 1), elementForce(without, 1));
}
{
  // 先给错误高度再覆盖为真实高度：结果与直接给真实高度逐位一致
  const build = (setDepth) => {
    const m = new FemModel(6);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, L, 0, 0);
    m.addFrame3D(1, 1, 2, E, AR, IYR, IYR, 2e-4, false, false);
    if (setDepth) {
      m.setFrameSectionDepth(1, 0.8);
      m.setFrameSectionDepth(1, HR);
    } else {
      m.setFrameSectionDepth(1, HR);
    }
    m.setElementTemperature(1, 0.0, DT_G, ALPHA);
    m.fixNode(1, [0, 1, 2, 3, 4, 5]);
    m.fixNode(2, [0, 1, 2]);
    return m.solveStatic();
  };
  const overwritten = build(true);
  const direct = build(false);
  checkBitEq(
    "重复设置覆盖旧值：位移逐位一致",
    overwritten.displacements,
    direct.displacements
  );
  checkBitEq(
    "重复设置覆盖旧值：端力逐位一致",
    elementForce(overwritten, 1),
    elementForce(direct, 1)
  );
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
if (failures !== 0) process.exit(1);

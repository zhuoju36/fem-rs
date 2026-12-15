// **梯形 / 三角形分布荷载（setFrameLoad）的 wasm 端到端冒烟测试**（node）。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-trapezoid.mjs
//
// 覆盖：
//   1. **三角形简支梁（3D，setFrameLoad）**：q(0)=0、q(L)=q0，
//      反力 q0L/6 : q0L/3（1:2）、跨中弯矩 q0L²/16、跨中挠度 5q0L⁴/(768EI)；
//   2. **均布逐位一致**：setFrameLoad(q, q) 与 addFrame3D 的 udlY/udlZ
//      在 solveStatic 的位移/端力上 Object.is 逐位一致；
//   3. **2D 接口**：addFrame2D + setFrameLoad 的三角形荷载与解析一致；
//   4. **错误边界**：未知单元 → UNKNOWN_ELEMENT，非法方向 → INVALID_MODEL，
//      Truss 等不支持分布荷载的单元 → NOT_IMPLEMENTED（不静默忽略）。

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
    `实际 ${actual.toExponential(9)}，期望 ${expected.toExponential(9)}，相对误差 ${rel.toExponential(2)}`,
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
    bad < 0 ? `${a.length} 项逐位一致` : `第 ${bad} 项不同：${a[bad]} vs ${b[bad]}`,
  );
}
function elementForce(r, id) {
  const ids = Array.from(r.elementIds);
  const off = Array.from(r.elementForceOffsets);
  const k = ids.indexOf(id);
  if (k < 0) throw new Error(`element ${id} 缺端力`);
  return Array.from(r.elementForces.slice(off[k], off[k + 1]));
}
function throwsWith(name, fn, code) {
  try {
    fn();
    ok(name, false, "未抛异常");
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    ok(name, msg.includes(code), msg);
  }
}

const E = 200e9;
const A = 0.012;
const I = 1.2e-3;
const L = 10.0;
const Q0 = 10.0e3; // 三角形峰值集度（N/m，向下为负）
const INF = Number.POSITIVE_INFINITY;

// ---------------------------------------------------------------------------
// 1) 3D 三角形简支梁（2 单元，外端球铰；Euler–Bernoulli 开关对拍解析）
//
//    q(s) = -q0·s/L。反力（静力）：R1 = q0L/6、R2 = q0L/3。
//    弯矩 M(x) = q0/(6L)·x(L²−x²) ⇒ M(L/2) = q0L²/16。
//    挠度 v(L/2) = −5q0L⁴/(768EI)。
// ---------------------------------------------------------------------------
{
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L / 2, 0, 0);
  m.addNode(3, L, 0, 0);
  // 外端球铰（释放两向弯矩）；as_y = as_z = ∞ ⇒ Euler–Bernoulli
  m.addFrame3D(
    1, 1, 2, E, A, I, I, 1e-4,
    true, false, // hinge1, hinge2
    undefined, undefined, undefined, 0.3,
    INF, INF,
  );
  m.addFrame3D(
    2, 2, 3, E, A, I, I, 1e-4,
    false, true,
    undefined, undefined, undefined, 0.3,
    INF, INF,
  );
  // 三角形：左半 q: 0 → −q0/2；右半 q: −q0/2 → −q0
  m.setFrameLoad(1, "y", 0.0, -Q0 / 2);
  m.setFrameLoad(2, "y", -Q0 / 2, -Q0);
  m.fixNode(1, [0, 1, 2, 3]); // 平动 + rx（消除绕杆轴刚体转动）
  m.fixNode(3, [0, 1, 2]);

  const r = m.solveStatic();
  const disp = Array.from(r.displacements);
  const reac = Array.from(r.reactions);

  // SAP2000 +X 单元：setFrameLoad(..., "y", ...) 沿局部 v = +Z
  checkRel("3D 三角形：A 反力 q0L/6（1:2 小端）", reac[2], (Q0 * L) / 6, 1e-9);
  checkRel("3D 三角形：B 反力 q0L/3（1:2 大端）", reac[14], (Q0 * L) / 3, 1e-9);
  checkRel(
    "3D 三角形：总反力 = q0L/2",
    reac[2] + reac[14],
    (Q0 * L) / 2,
    1e-12,
  );
  checkRel(
    "3D 三角形：跨中挠度 5q0L⁴/(768EI)",
    disp[8],
    (-5 * Q0 * L ** 4) / (768 * E * I),
    1e-9,
  );

  // 单元 1 右端 = 跨中：局部 rw2 = index 11，M_w = +local[11]
  const f1 = elementForce(r, 1);
  checkRel(
    "3D 三角形：跨中弯矩 q0L²/16",
    f1[11],
    (Q0 * L * L) / 16,
    1e-9,
  );
}

// ---------------------------------------------------------------------------
// 2) 均布逐位一致：setFrameLoad(q, q) vs addFrame3D(udlY, udlZ)
// ---------------------------------------------------------------------------
{
  const QY = 1234.5678;
  const QZ = -987.6543;
  const build = (viaSetter) => {
    const m = new FemModel(6);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 6.25, 0, 0);
    if (viaSetter) {
      m.addFrame3D(
        1, 1, 2, E, A, I, 1.3 * I, 1e-4,
        false, false,
        undefined, undefined, undefined, 0.3,
      );
      m.setFrameLoad(1, "y", QY, QY);
      m.setFrameLoad(1, "z", QZ, QZ);
    } else {
      m.addFrame3D(
        1, 1, 2, E, A, I, 1.3 * I, 1e-4,
        false, false,
        QY, QZ, undefined, 0.3,
      );
    }
    m.fixNode(1, [0, 1, 2, 3, 4, 5]);
    return m;
  };
  const rs = build(true).solveStatic();
  const ru = build(false).solveStatic();
  checkBitEq(
    "均布退化：位移逐位一致（setFrameLoad q1=q2 vs udl）",
    Array.from(rs.displacements),
    Array.from(ru.displacements),
  );
  checkBitEq(
    "均布退化：端力逐位一致",
    Array.from(rs.elementForces),
    Array.from(ru.elementForces),
  );
}

// ---------------------------------------------------------------------------
// 3) 2D 接口：addFrame2D + setFrameLoad("y") 三角形荷载
// ---------------------------------------------------------------------------
{
  const m = new FemModel(3);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L / 2, 0, 0);
  m.addNode(3, L, 0, 0);
  m.addFrame2D(1, 1, 2, E, A, I, true, false);
  m.addFrame2D(2, 2, 3, E, A, I, false, true);
  m.setFrameLoad(1, "y", 0.0, -Q0 / 2);
  m.setFrameLoad(2, "y", -Q0 / 2, -Q0);
  m.fixNode(1, [0, 1]);
  m.fixNode(3, [0, 1]);

  const r = m.solveStatic();
  const disp = Array.from(r.displacements);
  const reac = Array.from(r.reactions);
  checkRel("2D 三角形：A 反力", reac[1], (Q0 * L) / 6, 1e-9);
  checkRel("2D 三角形：B 反力", reac[7], (Q0 * L) / 3, 1e-9);
  checkRel(
    "2D 三角形：跨中挠度",
    disp[4],
    (-5 * Q0 * L ** 4) / (768 * E * I),
    1e-9,
  );
  checkRel("2D 三角形：跨中弯矩", elementForce(r, 1)[5], (Q0 * L * L) / 16, 1e-9);
}

// ---------------------------------------------------------------------------
// 4) 错误边界（不静默忽略）
// ---------------------------------------------------------------------------
{
  const m = new FemModel(3);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 5, 0, 0);
  m.addFrame2D(1, 1, 2, E, A, I, false, false);
  throwsWith("未知单元 → UNKNOWN_ELEMENT", () => m.setFrameLoad(99, "y", 0, 1), "UNKNOWN_ELEMENT");
  throwsWith("非法方向 → INVALID_MODEL", () => m.setFrameLoad(1, "x", 0, 1), "INVALID_MODEL");

  const mt = new FemModel(3);
  mt.addNode(1, 0, 0, 0);
  mt.addNode(2, 5, 0, 0);
  mt.addTruss(1, 1, 2, E, A);
  throwsWith(
    "Truss 不支持分布荷载 → NOT_IMPLEMENTED",
    () => mt.setFrameLoad(1, "y", 0, 1),
    "NOT_IMPLEMENTED",
  );
  throwsWith(
    "2D 的 z 方向 → INVALID_MODEL",
    () => m.setFrameLoad(1, "z", 0, 1),
    "INVALID_MODEL",
  );
}

console.log(
  failures === 0
    ? "\n✅ 全部通过（setFrameLoad：三角形解析 + 均布逐位 + 2D + 错误边界）"
    : `\n❌ ${failures} 项失败`,
);
process.exit(failures === 0 ? 0 : 1);

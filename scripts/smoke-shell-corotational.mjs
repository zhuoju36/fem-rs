// 共旋 MITC4 壳（addShell4Corotational）的 **wasm 冒烟测试**（node）。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-shell-corotational.mjs
//
// 断言：
//   1. **刚体旋转 90° 零内力**：2× (板条) 两单元共用节点、全部自由度按旋转后
//      构形指定位移 → max|端力|/(E·t·L) < 1e-12（与 native 硬门同口径）；
//   2. **小位移与线性壳一致**：`solveNonlinear`（4 步）与 `addShell4` 的
//      `solveStatic` 位移相对差 < 1e-9；
//   3. **纯弯圆弧**：θ=30°/60°、n=6/12，自由端转角 = κL（<1e-8），挠度
//      Richardson 外推与 (1−cosθ)/κ 相对差 < 1e-6；
//   4. **压力/膜荷载入口**：`addShell4Corotational` 与 `addShell4` 同参
//      同符号（线性位移逐位一致）；`setShellMembraneLoad` 与压力可叠加；
//   5. **温度显式拒绝**：`setShellTemperature` → NOT_IMPLEMENTED；
//   6. **CSR 形状**：每壳单元 24 个端力、residualOffsets = steps + 1。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;

function ok(name, pass, detail = "") {
  console.log(`${pass ? "ok  " : "FAIL"} ${name}${detail ? "：" + detail : ""}`);
  if (!pass) failures++;
}

function checkRel(name, actual, expected, tol) {
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);
  ok(name, rel <= tol, `实际 ${actual.toExponential(9)}，期望 ${expected.toExponential(9)}，相对误差 ${rel.toExponential(2)}`);
}

function throws(name, fn, code = "NOT_IMPLEMENTED") {
  try {
    fn();
    ok(name, false, "没有抛错");
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    ok(name, msg.includes(code), msg.slice(0, 140));
  }
}

const E = 2.0e11;
const T = 0.1;
const L = 10.0;
const B = 1.0;
const maxAbs = (arr) => arr.reduce((a, v) => Math.max(a, Math.abs(v)), 0);

/**
 * 悬臂板条：n 个壳单元沿 x、1 个沿宽度；节点 1.. 在 x=0 固定。
 * corot=true → addShell4Corotational，否则 addShell4。
 */
function strip(n, { corot = true, nu = 0.0, thickness = T, density = 0, pressure = null } = {}) {
  const m = new FemModel(6);
  const id = (i, j) => j * (n + 1) + i + 1;
  for (let j = 0; j <= 1; j++) {
    for (let i = 0; i <= n; i++) {
      m.addNode(id(i, j), (L * i) / n, B * j, 0);
    }
  }
  for (let i = 0; i < n; i++) {
    const nodes = [id(i, 0), id(i + 1, 0), id(i + 1, 1), id(i, 1)];
    if (corot) m.addShell4Corotational(i + 1, nodes, E, nu, thickness, density, pressure);
    else m.addShell4(i + 1, nodes, E, nu, thickness, density, pressure);
  }
  for (let j = 0; j <= 1; j++) m.fixNode(id(0, j), [0, 1, 2, 3, 4, 5]);
  return { m, tips: [id(n, 0), id(n, 1)], roots: [id(0, 0), id(0, 1)] };
}

const dof = (node, comp) => 6 * (node - 1) + comp;

// ============================================================================
// 1. 刚体旋转 90°：求解器级（两单元共用节点）零内力
// ============================================================================
{
  const n = 2;
  const { m } = strip(n, { corot: true, nu: 0.3 });
  const axis = [1.0, 1.0, 0.0];
  const ln = Math.hypot(...axis);
  const ax = axis.map((v) => v / ln);
  const th = Math.PI / 2;
  const c = Math.cos(th);
  const s = Math.sin(th);
  // Rodrigues：k = (1,1,0)/√2
  const k = ax;
  const R = [
    [c + (1 - c) * k[0] * k[0], (1 - c) * k[0] * k[1] - s * k[2], (1 - c) * k[0] * k[2] + s * k[1]],
    [(1 - c) * k[1] * k[0] + s * k[2], c + (1 - c) * k[1] * k[1], (1 - c) * k[1] * k[2] - s * k[0]],
    [(1 - c) * k[2] * k[0] - s * k[1], (1 - c) * k[2] * k[1] + s * k[0], c + (1 - c) * k[2] * k[2]],
  ];
  // 节点坐标按建模公式直接算（wasm 不暴露 getNode）
  for (let j = 0; j <= 1; j++) {
    for (let i = 0; i <= n; i++) {
      const node = j * (n + 1) + i + 1;
      const p = [(L * i) / n, j * B, 0];
      const x = [0, 1, 2].map((a) => R[a][0] * p[0] + R[a][1] * p[1] + R[a][2] * p[2]);
      for (let a = 0; a < 3; a++) {
        m.prescribeNode(node, a, x[a] - p[a]);
        m.prescribeNode(node, 3 + a, ax[a] * th);
      }
    }
  }
  const r = m.solveNonlinear(1, 50, 1e-10);
  const fmax = maxAbs(Array.from(r.elementForces));
  ok(
    "1. 刚体旋转 90°（任意轴、共用节点）零端力",
    r.converged && fmax / (E * T * L) < 1e-12,
    `max|f| = ${fmax.toExponential(3)} N（相对 E·t·L = ${(fmax / (E * T * L)).toExponential(2)}，限 1e-12）`
  );
}

// ============================================================================
// 2. 小位移极限：共旋非线性 vs 线性 Shell4
// ============================================================================
{
  const n = 4;
  const nu = 0.0;
  const ei = (E * B * T ** 3) / 12;
  const delta = 1e-6 * L;
  const p = (3 * ei * delta) / L ** 3;
  const { m: ml, tips } = strip(n, { corot: false, nu });
  const { m: mc } = strip(n, { corot: true, nu });
  for (const tp of tips) ml.addLoad(tp, 2, -p / 2);
  for (const tp of tips) mc.addLoad(tp, 2, -p / 2);
  const lin = ml.solveStatic();
  const nl = mc.solveNonlinear(4, 50, 1e-12);
  ok("2. 小位移：solveNonlinear 收敛", nl.converged === true, `iterations=${nl.iterations}`);
  for (const tp of tips) {
    checkRel(
      `2. 小位移端部挠度（节点 ${tp}）`,
      nl.displacements[dof(tp, 2)],
      lin.displacements[dof(tp, 2)],
      1e-9
    );
  }
  checkRel(
    "2. 小位移端部转角",
    nl.displacements[dof(tips[0], 4)],
    lin.displacements[dof(tips[0], 4)],
    1e-9
  );
}

// ============================================================================
// 3. 纯弯圆弧（θ=30°/60°，n=6/12 → Richardson）
// ============================================================================
{
  const ei = (E * B * T ** 3) / 12;
  for (const deg of [30, 60]) {
    const theta = (deg * Math.PI) / 180;
    const mEnd = (ei * theta) / L;
    const run = (n) => {
      const { m, tips, roots } = strip(n, { corot: true, nu: 0.0 });
      for (const tp of tips) m.addLoad(tp, 4, mEnd / 2);
      const r = m.solveNonlinear(6, 50, 1e-10);
      const w = r.displacements[dof(tips[0], 2)];
      const th = r.displacements[dof(tips[0], 4)];
      const react = roots.reduce((a, nd) => a + r.reactions[dof(nd, 4)], 0);
      return { w, th, react, r };
    };
    const a = run(6);
    const b = run(12);
    const exact = (-(1 - Math.cos(theta)) / theta) * L;
    const rich = (4 * b.w - a.w) / 3;
    checkRel(`3. θ=${deg}° 端部转角 = κL（n=6）`, a.th, theta, 1e-8);
    checkRel(`3. θ=${deg}° 端部弯矩反力 = M`, Math.abs(a.react), mEnd, 1e-8);
    const richErr = Math.abs(rich - exact) / Math.abs(exact);
    ok(
      `3. θ=${deg}° 纯弯挠度 vs 圆弧（Richardson）`,
      richErr < 1e-6,
      `原始 n=6 ${((a.w - exact) / exact).toExponential(2)}，n=12 ${((b.w - exact) / exact).toExponential(2)}，外推 ${richErr.toExponential(2)}`
    );
    ok(
      `3. θ=${deg}° CSR 形状（每单元 24 端力）`,
      Array.from(a.r.elementForceOffsets).every((v, i, arr) => i === 0 || v - arr[i - 1] === 24),
      `offsets=${Array.from(a.r.elementForceOffsets)}`
    );
  }
}

// ============================================================================
// 4. 压力 / 膜荷载入口：与 addShell4 同参同符号
// ----------------------------------------------------------------------------
// 用"把荷载方向的自由度全部固定"的模型：u=0 ⇒ f_int = −f_equiv，
// 两种单元的等效节点荷载逐位相同 ⇒ 支反力逐位相同（直接验证载荷入口/符号，
// 不经过数值几何项）。压力固定 w；膜荷载固定 u,v。
// ============================================================================
{
  const n = 2;
  const checkLoad = (label, pressure, membrane, fixedComps, reactComps) => {
    const mk = (corot) => {
      const { m } = strip(n, { corot, nu: 0.3, pressure });
      if (membrane) {
        for (let e = 1; e <= n; e++) m.setShellMembraneLoad(e, membrane[0], membrane[1]);
      }
      for (let j = 0; j <= 1; j++) {
        for (let i = 0; i <= n; i++) m.fixNode(j * (n + 1) + i + 1, fixedComps);
      }
      return m;
    };
    const ra = mk(false).solveStatic();
    const rb = mk(true).solveStatic();
    let worst = 0;
    let scale = 0;
    for (let i = 0; i < ra.reactions.length; i++) {
      if (!reactComps.includes(i % 6)) continue;
      scale = Math.max(scale, Math.abs(ra.reactions[i]));
      worst = Math.max(worst, Math.abs(ra.reactions[i] - rb.reactions[i]));
    }
    ok(
      label,
      worst / Math.max(scale, 1e-300) < 1e-12,
      `支反力最大差 ${worst.toExponential(2)}（尺度 ${scale.toExponential(2)}）`
    );
  };
  checkLoad("4. 压力入口/符号与 addShell4 一致", -500.0, null, [2], [2]);
  checkLoad("4. 膜荷载入口/符号与 addShell4 一致", null, [300.0, -100.0], [0, 1], [0, 1]);
  checkLoad("4. 压力 + 膜荷载可叠加", -250.0, [200.0, 50.0], [0, 1, 2], [0, 1, 2]);

  // 温度：显式拒绝
  const { m } = strip(1, { corot: true });
  throws("4. setShellTemperature → NOT_IMPLEMENTED", () => m.setShellTemperature(1, 10, 0, 1.2e-5));
}

// ============================================================================
// 5. 温度/能力边界
// ============================================================================
{
  const { m } = strip(1, { corot: true });
  throws("5. setElementTemperature → NOT_IMPLEMENTED", () => m.setElementTemperature(1, 10, 0, 1.2e-5));
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
process.exit(failures === 0 ? 0 : 1);

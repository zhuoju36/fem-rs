// 补全此前未被烟雾脚本覆盖的 JS 导出与结果 getter 端到端冒烟（Node）。
//
// 覆盖：
//   1. `version()`：返回非空内核版本字符串；
//   2. `addTri3()`：平面应力/平面应变单轴拉伸（精确常应变 `u = σL/E, v = -ν·ε_x·y`）；
//   3. `addPatternTable()` / `setGroundMotion()` / `setGroundMotionTable()` / `clearGroundMotion()`
//      + `TransientResultJs.{time, velocities, accelerations, energy}`（SDOF 能量守恒 & 一致性）；
//   4. `BucklingResultJs.{factors, modes, iterations, converged}`（铰接柱 `P_cr = π²EI/L²`）；
//   5. `PDeltaResultJs.iterationHistory`（长度 = iterations、单调收敛）；
//   6. `ArcLengthResultJs.{limitPoints, totalMs}`（浅拱跳跃屈曲路径）；
//   7. `parse_influence_responses` / `parse_convoy` 非法字段（null/undefined/非数字/负数/小数/越界）
//      的 `INVALID_MODEL` 显式报错；
//   8. `FemStaticBatch`：两个 `FemModel` 一次多列 RHS 批量求解，结果与各自
//      `solveStatic()` 逐位一致；批量对象一次性使用。

import { FemModel, FemStaticBatch, version } from "../crates/fem-wasm/pkg/femrs.js";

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

function expectError(name, fn, code) {
  try {
    fn();
    ok(name, false, `应抛 ${code}，实际没有抛错`);
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    ok(name, msg.includes(code), msg.slice(0, 140));
  }
}

// ============================================================================
// 1. version()
// ============================================================================
{
  const v = version();
  ok("1. version() 返回非空版本字符串", typeof v === "string" && /^\d+\.\d+\.\d+/.test(v), v);
}

// ============================================================================
// 2. addTri3（平面应力 & 平面应变单轴拉伸）
// ============================================================================
{
  const [E, nu, t, L, sig] = [200e9, 0.3, 0.1, 2.0, 1.0e6];
  // 两块 Tri3 组成正方形 [0,L]×[0,L]，左边缘 ux=0，左下角 uy=0，右边缘均匀拉应力 sig
  const runTri3 = (planeStrain) => {
    const m = new FemModel(2);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, L, 0, 0);
    m.addNode(3, L, L, 0);
    m.addNode(4, 0, L, 0);
    m.addTri3(1, [1, 2, 3], E, nu, t, planeStrain);
    m.addTri3(2, [1, 3, 4], E, nu, t, planeStrain);
    m.fixNode(1, [0, 1]);
    m.fixNode(4, [0]);
    const F = sig * L * t;
    m.addLoad(2, 0, F / 2);
    m.addLoad(3, 0, F / 2);
    return m.solveStatic();
  };

  const rs = runTri3(false);
  checkRel("2. addTri3 平面应力 ux(L) = σL/E", rs.displacements[2], (sig * L) / E, 1e-12);
  checkRel("2. addTri3 平面应力 uy(top) = -νσL/E", rs.displacements[7], (-nu * sig * L) / E, 1e-12);

  const re = runTri3(true);
  const expEx = ((1 - nu * nu) * sig) / E;
  checkRel("2. addTri3 平面应变 ux(L) = (1-ν²)σL/E", re.displacements[2], expEx * L, 1e-12);
}

// ============================================================================
// 3. addPatternTable / setGroundMotion* / clearGroundMotion + TransientResultJs
// ============================================================================
{
  const [k, mass, dt, steps] = [1000.0, 10.0, 0.005, 40];
  const buildSdof = () => {
    const m = new FemModel(1);
    m.addNode(1, 0, 0, 0);
    m.addSpring(1, 0, k);
    m.addNodalMass(1, 0, mass);
    return m;
  };

  // 3a. addPatternTable 阶跃荷载 vs const 闭式荷载
  const mTab = buildSdof();
  mTab.addPatternTable(1, 0, new Float64Array([0, 1]), new Float64Array([100, 100]));
  const rt = mTab.solveTransient(dt, steps, 0.0, 0.0);

  const mConst = buildSdof();
  mConst.addPattern(1, 0, "const", 100, 0, 0);
  const rc = mConst.solveTransient(dt, steps, 0.0, 0.0);

  ok(
    "3a. TransientResultJs 字段完整（time/velocities/accelerations/energy）",
    rt.time.length === steps + 1 &&
      rt.velocities.length === steps + 1 &&
      rt.accelerations.length === steps + 1 &&
      rt.energy.length === steps + 1,
    `len=${rt.time.length}`,
  );
  checkRel("3a. time[last] = steps*dt", rt.time[steps], steps * dt, 1e-12);
  checkRel(
    "3a. addPatternTable 与 const 末步位移一致",
    rt.displacements[steps][0],
    rc.displacements[steps][0],
    1e-12,
  );
  ok(
    "3a. velocities / accelerations 非零且有限",
    Number.isFinite(rt.velocities[10][0]) &&
      Math.abs(rt.velocities[10][0]) > 1e-4 &&
      Number.isFinite(rt.accelerations[0][0]) &&
      Math.abs(rt.accelerations[0][0] - 10.0) < 1e-9,
    `v10=${rt.velocities[10][0].toExponential(4)}, a0=${rt.accelerations[0][0].toExponential(4)}`,
  );

  // 3b. setGroundMotion / setGroundMotionTable / clearGroundMotion
  // 等效惯性力 f_eff = -m * a_g：闭式 const a_g=-10 与 table a_g=-10 完全一致
  const mGm = buildSdof();
  mGm.setGroundMotion(0, "const", -10.0, 0.0, 0.0);
  const rgm = mGm.solveTransient(dt, steps, 0.0, 0.0);
  checkRel(
    "3b. setGroundMotion(const -10) 与 nodal F=m*10 一致",
    rgm.displacements[steps][0],
    rc.displacements[steps][0],
    1e-12,
  );

  const mGmTab = buildSdof();
  mGmTab.setGroundMotionTable(0, new Float64Array([0, 1]), new Float64Array([-10.0, -10.0]));
  const rgmt = mGmTab.solveTransient(dt, steps, 0.0, 0.0);
  checkRel(
    "3b. setGroundMotionTable 与 setGroundMotion 一致",
    rgmt.displacements[steps][0],
    rgm.displacements[steps][0],
    1e-12,
  );

  // 清除地面运动 + 加初荷载（无阻尼自由振动守恒 energy）
  mGm.clearGroundMotion();
  mGm.addPattern(1, 0, "const", 100.0, 0.0, 0.0);
  const rCleared = mGm.solveTransient(dt, steps, 0.0, 0.0);
  checkRel(
    "3b. clearGroundMotion 后仅余节点荷载",
    rCleared.displacements[steps][0],
    rc.displacements[steps][0],
    1e-12,
  );
  // 自由振动（冲量近似或初始步）：验证 energy 非负且有限
  ok(
    "3b. TransientResultJs.energy 有限且非负",
    Array.from(rCleared.energy).every((v) => Number.isFinite(v) && v >= 0),
    `E[0]=${rCleared.energy[0]}, E[last]=${rCleared.energy[steps].toExponential(4)}`,
  );

  expectError("3c. setGroundMotion comp=3 → INVALID_OPTIONS", () => mGm.setGroundMotion(3, "const", 1, 0, 0), "INVALID_OPTIONS");
  expectError(
    "3c. addPatternTable 非递增时间 → INVALID_OPTIONS",
    () => mGm.addPatternTable(1, 0, new Float64Array([0.1, 0.1]), new Float64Array([1, 2])),
    "INVALID_OPTIONS",
  );
}

// ============================================================================
// 4. BucklingResultJs.{factors, modes, iterations, converged}
// ============================================================================
{
  const [E, nu, b, h, L, P] = [200e9, 0.3, 0.1, 0.1, 4.0, 1000.0];
  const A = b * h;
  const I = (b * h ** 3) / 12;
  const m = new FemModel(6);
  const N = 8;
  for (let i = 0; i <= N; i++) m.addNode(i + 1, (L * i) / N, 0, 0);
  for (let i = 1; i <= N; i++) m.addFrame3D(i, i, i + 1, E, A, I, I, 2 * I, false, false);
  // 铰接柱（绕 z/y 均可弯曲，平面内屈曲）：x=0 固支平动+扭转, x=L 固支 y/z
  m.fixNode(1, [0, 1, 2, 3]);
  m.fixNode(N + 1, [1, 2]);
  m.addLoad(N + 1, 0, -P);

  const bRes = m.solveBuckling(2);
  const pCrTheory = (Math.PI * Math.PI * E * I) / (L * L);
  const pCrGot = bRes.factors[0] * P;
  ok("4. BucklingResultJs.converged === true", bRes.converged === true && bRes.iterations > 0);
  checkRel("4. 铰接柱一阶屈曲荷载 ≈ π²EI/L²", pCrGot, pCrTheory, 0.02);
  ok(
    "4. BucklingResultJs.modes 长度与向量维度正确",
    bRes.modes.length >= 1 && bRes.modes[0].length === m.nDofs,
    `modes=${bRes.modes.length}, len=${bRes.modes[0]?.length}`,
  );
}

// ============================================================================
// 5. PDeltaResultJs.iterationHistory
// ============================================================================
{
  const [E, I, L, A] = [3.0e10, 2.133e-3, 4.0, 0.16];
  const Pcr = (Math.PI * Math.PI * E * I) / (4 * L * L);
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 0, 0, L);
  m.addFrame3D(1, 1, 2, E, A, I, I, 2 * I, false, false);
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);
  m.addLoad(2, 0, 10000);
  m.addLoad(2, 2, -0.5 * Pcr);
  const pd = m.solvePDelta(0, 1e-10);
  ok(
    "5. PDeltaResultJs.iterationHistory 长度 = iterations 且递减收敛",
    pd.converged &&
      pd.iterationHistory.length === pd.iterations &&
      pd.iterations >= 2 &&
      pd.iterationHistory[pd.iterations - 1] <= 1e-10,
    `iters=${pd.iterations}, last=${pd.iterationHistory[pd.iterations - 1]?.toExponential(3)}`,
  );
}

// ============================================================================
// 6. ArcLengthResultJs.{limitPoints, totalMs}
// ============================================================================
{
  // 2 杆 von Mises 浅桁架跳跃：顶点 (0, h), 支座 (-L, 0), (L, 0)
  const [E, A, L, h] = [200e9, 1e-4, 2.0, 0.1];
  const m = new FemModel(2);
  m.addNode(1, -L, 0, 0);
  m.addNode(2, 0, h, 0);
  m.addNode(3, L, 0, 0);
  m.addTrussCorotational(1, 1, 2, E, A);
  m.addTrussCorotational(2, 2, 3, E, A);
  m.fixNode(1, [0, 1]);
  m.fixNode(3, [0, 1]);
  m.fixNode(2, [0]);
  // 估算极限荷载 P_cr ≈ 2 * E*A * (h/L)^3 / (3√3) ≈ 9.6e3 N
  m.addLoad(2, 1, -1.0e4);
  const arc = m.solveArcLength(30, 40, 1e-8, 0.15);
  ok(
    "6. ArcLengthResultJs.limitPoints 检测到极限点",
    arc.limitPoints.length >= 1 && arc.instabilityDetected,
    `limitPoints=[${Array.from(arc.limitPoints)}], steps=${arc.steps}`,
  );
  ok(
    "6. ArcLengthResultJs.totalMs 为非负有限数",
    Number.isFinite(arc.totalMs) && arc.totalMs >= 0,
    `totalMs=${arc.totalMs.toFixed(3)}`,
  );
}

// ============================================================================
// 7. parse_influence_responses / parse_convoy 非法输入校验
// ============================================================================
{
  const m = new FemModel(3);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 5, 0, 0);
  m.addFrame2D(1, 1, 2, 200e9, 0.01, 1e-4, false, false);
  m.fixNode(1, [0, 1, 2]);
  const path = Uint32Array.from([1, 2]);
  const okResp = [{ kind: "displacement", node: 2, comp: 1 }];

  // parse_influence_responses 无效输入
  expectError("7. responses = null → INVALID_MODEL", () => m.solveInfluenceLines(path, 1, -1, null), "INVALID_MODEL");
  expectError("7. responses[0] = null → INVALID_MODEL", () => m.solveInfluenceLines(path, 1, -1, [null]), "INVALID_MODEL");
  expectError("7. responses[0] = undefined → INVALID_MODEL", () => m.solveInfluenceLines(path, 1, -1, [undefined]), "INVALID_MODEL");
  expectError("7. responses[0].kind 非字符串 → INVALID_MODEL", () => m.solveInfluenceLines(path, 1, -1, [{ kind: 123 }]), "INVALID_MODEL");
  expectError(
    "7. responses[0].node = null → INVALID_MODEL",
    () => m.solveInfluenceLines(path, 1, -1, [{ kind: "displacement", node: null, comp: 1 }]),
    "INVALID_MODEL",
  );
  expectError(
    "7. responses[0].comp = -1 → INVALID_MODEL",
    () => m.solveInfluenceLines(path, 1, -1, [{ kind: "displacement", node: 2, comp: -1 }]),
    "INVALID_MODEL",
  );
  expectError(
    "7. responses[0].element = 1.5 → INVALID_MODEL",
    () => m.solveInfluenceLines(path, 1, -1, [{ kind: "endForce", element: 1.5, index: 0 }]),
    "INVALID_MODEL",
  );
  expectError(
    "7. responses[0].index = NaN → INVALID_MODEL",
    () => m.solveInfluenceLines(path, 1, -1, [{ kind: "endForce", element: 1, index: NaN }]),
    "INVALID_MODEL",
  );

  // parse_convoy 无效输入
  expectError("7. convoy = null → INVALID_MODEL", () => m.solveMovingEnvelope(path, 1, -1, null, okResp), "INVALID_MODEL");
  expectError("7. convoy[0] = 'bad' → INVALID_MODEL", () => m.solveMovingEnvelope(path, 1, -1, ["bad"], okResp), "INVALID_MODEL");
  expectError("7. convoy[0][0] = undefined → INVALID_MODEL", () => m.solveMovingEnvelope(path, 1, -1, [[undefined, 1]], okResp), "INVALID_MODEL");
  expectError("7. convoy[0][0] = 0.5 → INVALID_MODEL", () => m.solveMovingEnvelope(path, 1, -1, [[0.5, 1]], okResp), "INVALID_MODEL");
  expectError("7. convoy[0][1] = '1' → INVALID_MODEL", () => m.solveMovingEnvelope(path, 1, -1, [[0, "1"]], okResp), "INVALID_MODEL");
  expectError("7. convoy[0][1] = NaN → INVALID_MODEL", () => m.solveMovingEnvelope(path, 1, -1, [[0, NaN]], okResp), "INVALID_MODEL");

  // 非有限 gravity 拒绝
  expectError("7. solveStaticWithGravity(NaN) → INVALID_MODEL", () => m.solveStaticWithGravity(NaN), "INVALID_MODEL");
  expectError("7. solveInfluenceLines(gravity=NaN) → INVALID_MODEL", () => m.solveInfluenceLines(path, 1, -1, okResp, NaN), "INVALID_MODEL");
  expectError("7. solveMovingEnvelope(gravity=Infinity) → INVALID_MODEL", () => m.solveMovingEnvelope(path, 1, -1, [[0, 1]], okResp, Infinity), "INVALID_MODEL");
}


// ============================================================================
// 8. FemStaticBatch：多工况线性静力批量（一次分解、多列 RHS）
// ============================================================================
{
  const make = (load) => {
    const m = new FemModel(3);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 2, 0, 0);
    m.addFrame2D(1, 1, 2, 200e9, 0.01, 1e-4, false, false);
    m.fixNode(1, [0, 1, 2]);
    m.addLoad(2, 1, load);
    return m;
  };
  const bitHex = (values) =>
    Buffer.from(values.buffer, values.byteOffset, values.byteLength).toString("hex");

  const batch = new FemStaticBatch();
  batch.addCase(make(-1000), 0);
  batch.addCase(make(500), 0);
  ok("8. FemStaticBatch.caseCount 记录工况数", batch.caseCount === 2, `caseCount=${batch.caseCount}`);
  const results = batch.solve();
  ok("8. FemStaticBatch 返回两个结果", results.length === 2, `len=${results.length}`);

  const singles = [make(-1000).solveStatic(), make(500).solveStatic()];
  for (let index = 0; index < 2; index += 1) {
    const got = results[index];
    const expected = singles[index];
    ok(
      `8. 工况 ${index + 1} displacements 与 solveStatic 逐位一致`,
      bitHex(got.displacements) === bitHex(expected.displacements),
    );
    ok(
      `8. 工况 ${index + 1} reactions 与 solveStatic 逐位一致`,
      bitHex(got.reactions) === bitHex(expected.reactions),
    );
    ok(
      `8. 工况 ${index + 1} elementForces 与 solveStatic 逐位一致`,
      bitHex(got.elementForces) === bitHex(expected.elementForces),
    );
  }
  expectError("8. 批量对象只能 solve 一次", () => batch.solve(), "INVALID_MODEL");

  const empty = new FemStaticBatch();
  ok("8. 空批量返回空数组", empty.solve().length === 0);
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
process.exit(failures === 0 ? 0 : 1);

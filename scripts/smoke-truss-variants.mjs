// addFrame2D ndf 守卫 + 桁架变体（共旋/弹塑性）空间维数语义的 wasm 端到端冒烟测试。
//
// 构建：
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
// 运行：
//   node scripts/smoke-truss-variants.mjs
//
// 背景（上一任务 commit 36b019c 扫出的同类隐患）：
//   * TrussCorotational / TrussPlastic 的"组件数"曾被当成模型 ndf 使用：
//     ncomp = 6 时内核坐标/位移数组越界 panic（wasm 已用 min(ndf,3)，但直接
//     调内核无校验）；TrussPlastic 的 ncomp < 3 还按 3D 坐标算长度/方向。
//   * Frame2D 的 comps = [0,1,2] 是 (u,v,θz)，只在 ndf = 3 时正确；误加进
//     ndf = 6 的模型时分量 2 是平动 w（θz 在分量 5）→ 静默算错。
//
// 本冒烟断言：
//   1. ndf=6：addFrame2D 显式失败 INVALID_MODEL，消息说明 θz/分量 5；
//   2. Frame2DCorotational 无 wasm 入口（内核守卫由 frame2d_ndf_guard.rs 覆盖）；
//   3. ndf=3：addFrame2D 正常（悬臂挠度 PL³/(3EI)，1e-10）；
//   4. ndf=2：addFrame2D 显式失败 DIMENSION_MISMATCH（分量越界）；
//   5. ndf=6：addTrussCorotational 仍按 min(ndf,3) 工作，小变形 ≈ PL/(EA)；
//   6. ndf=0：addTrussCorotational 在**添加时**报 INVALID_MODEL（不再等到求解）；
//   7. TrussPlastic 没有 wasm 入口（不在本次范围，显式断言防止误加/误用）；
//   8. ndf=6：共旋桁架 density → NOT_IMPLEMENTED（既有行为，回归）；
//   9. ndf=6：3D 框架 + 共旋桁架支撑混合模型仍可求解、整体平衡。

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

function expectError(name, fn, code, mustContain = []) {
  try {
    fn();
    ok(name, false, `应抛 ${code}，实际没有抛错`);
  } catch (e) {
    const msg = String(e.message ?? e);
    const codeOk = msg.includes(code);
    const textOk = mustContain.every((s) => msg.includes(s));
    ok(name, codeOk && textOk, msg.slice(0, 160));
  }
}

// ============================================================================
// 1. ndf = 6：addFrame2D 被显式拒绝（不静默算错）
// ============================================================================
{
  const [E, A, I] = [2.0e11, 0.01, 1.0e-4];
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 4, 0, 0);
  expectError(
    "1. ndf=6 的 addFrame2D 报 INVALID_MODEL",
    () => m.addFrame2D(1, 1, 2, E, A, I, false, false),
    "INVALID_MODEL",
    ["θz", "平动 w", "分量 5"]
  );
}

// ============================================================================
// 2. Frame2DCorotational 没有 wasm 入口（其内核 ndf 守卫由
//    crates/fem-core/tests/frame2d_ndf_guard.rs 覆盖）
// ============================================================================
{
  const m = new FemModel(3);
  ok(
    "2. Frame2DCorotational 仍无 wasm 入口（守卫在内核层）",
    typeof m.addFrame2DCorotational === "undefined"
  );
}

// ============================================================================
// 3. ndf = 3：addFrame2D 正常（悬臂端挠度 PL³/(3EI)）
// ============================================================================
{
  const [E, A, I, L, P] = [2.0e11, 0.01, 1.0e-4, 4.0, 1000.0];
  const m = new FemModel(3);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame2D(1, 1, 2, E, A, I, false, false);
  m.fixNode(1, [0, 1, 2]);
  m.addLoad(2, 1, -P);
  const r = m.solveStatic();
  const expected = (-P * L ** 3) / (3 * E * I);
  checkRel("3. ndf=3 的 addFrame2D 悬臂挠度", r.displacements[4], expected, 1e-10);
}

// ============================================================================
// 4. ndf = 2：addFrame2D 报 DIMENSION_MISMATCH（分量 2 越界，早失败）
// ============================================================================
{
  const m = new FemModel(2);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 4, 0, 0);
  expectError(
    "4. ndf=2 的 addFrame2D 报 DIMENSION_MISMATCH",
    () => m.addFrame2D(1, 1, 2, 2e11, 0.01, 1e-4, false, false),
    "DIMENSION_MISMATCH"
  );
}

// ============================================================================
// 5. ndf = 6：addTrussCorotational 仍用 min(ndf,3) = 3，小变形 ≈ PL/(EA)
// ============================================================================
{
  const [E, A, L, P] = [200e9, 0.01, 5.0, 1000.0];
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addTrussCorotational(1, 1, 2, E, A);
  m.fixNode(1, [0, 1, 2]);
  m.fixNode(2, [1, 2]);
  m.addLoad(2, 0, P);
  const r = m.solveNonlinear(10, 50, 1e-12);
  ok("5a. 6DOF 共旋桁架收敛", r.converged === true);
  checkRel("5b. 6DOF 共旋桁架小变形 u ≈ PL/(EA)", r.displacements[6], (P * L) / (E * A), 1e-6);
  ok(
    "5c. 共旋桁架不占用转角分量（u_x/u_y/u_z 外的位移为 0）",
    [3, 4, 5, 7, 8].every((i) => Math.abs(r.displacements[i]) < 1e-12)
  );
}

// ============================================================================
// 6. ndf = 0：addTrussCorotational 在添加时就报 INVALID_MODEL（早失败）
// ============================================================================
{
  const m = new FemModel(0);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 1, 0, 0);
  expectError(
    "6. ndf=0 的 addTrussCorotational 报 INVALID_MODEL",
    () => m.addTrussCorotational(1, 1, 2, 1, 1),
    "INVALID_MODEL",
    ["ndim"]
  );
}

// ============================================================================
// 7. TrussPlastic 无 wasm 入口（本次明确不添加）
// ============================================================================
{
  const m = new FemModel(3);
  ok(
    "7. TrussPlastic 仍无 wasm 入口（不在本次范围）",
    typeof m.addTrussPlastic === "undefined"
  );
}

// ============================================================================
// 8. ndf = 6：共旋桁架 density → NOT_IMPLEMENTED（既有行为回归）
// ============================================================================
{
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 5, 0, 0);
  expectError(
    "8. 共旋桁架 density 报 NOT_IMPLEMENTED",
    () => m.addTrussCorotational(1, 1, 2, 2e11, 0.01, 7850),
    "NOT_IMPLEMENTED"
  );
}

// ============================================================================
// 9. ndf = 6：3D 框架 + 共旋桁架支撑混合模型仍可求解（守卫不误伤）
// ============================================================================
{
  const [E, A, I, J, AB, P] = [2.1e11, 0.01, 8e-5, 1e-4, 1e-3, 1000.0];
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 0, 0, 4);
  m.addNode(3, 6, 0, 4);
  m.addNode(4, 6, 0, 0);
  m.addFrame3D(1, 1, 2, E, A, I, I, J, false, false);
  m.addFrame3D(2, 2, 3, E, A, I, I, J, false, false);
  m.addFrame3D(3, 4, 3, E, A, I, I, J, false, false);
  m.addTrussCorotational(4, 1, 3, E, AB);
  m.addTrussCorotational(5, 4, 2, E, AB);
  for (const base of [1, 4]) m.fixNode(base, [0, 1, 2, 3, 4, 5]);
  m.addLoad(2, 0, P);
  const r = m.solveNonlinear(10, 50, 1e-10);
  ok("9a. ndf=6 的 3D 框架 + 共旋支撑混合模型收敛", r.converged === true);
  const sumRx = [0, 1, 2, 3].reduce((s, n) => s + r.reactions[n * 6], 0);
  checkRel("9b. 混合模型整体 x 向平衡 ΣRx = −P", sumRx, -P, 1e-8);
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
process.exit(failures === 0 ? 0 : 1);

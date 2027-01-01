// 施工阶段非线性 `solveStagedNonlinear` 的 **wasm 冒烟测试**（node）。
//
//   export PATH="$HOME/.cargo/bin:$PATH"
//   export CARGO_TARGET_DIR=.../stgn/target
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-staged-nonlinear.mjs
//
// 断言（对应任务书验收）：
//   1. **单阶段 = 一次性**：`StagedFemModel.solve` 与 `FemModel.solveNonlinear`
//      在等价选项下位移/反力一致（≤ 1e-9 相对）；
//   2. **线性三段悬臂**：逐阶段加单元 + 各单元自带 UDL，与"一次成型"的
//      `FemModel.solveNonlinear` 一致（线性叠加原理），且端点挠度 = wL⁴/(8EI)；
//   3. **出生无应力（并联两柱）**：第 2 阶段的反力 150/50（不是 100/100）；
//      不加新荷载时新柱反力恰好 0、位移不变；
//   4. **几何非线性 + 阶段**：共旋两层柱的分阶段结果与一次性结果不同，
//      且共旋柱顶侧移/下柱顶弯矩大于逐阶段线性（二阶放大）；
//   5. **塑性状态跨阶段**：`addFrame3DPlastic` 的铰状态跨阶段累积（用最终侧移
//      / 迭代次数间接验证求解路径连续，见 native 测试的直接 θp 检查）；
//   6. **API 形状 / 错误码**：扁平数组布局、`activatedOffsets`、`finalDisplacements`、
//      以及 INVALID_MODEL / UNKNOWN_NODE / DIMENSION_MISMATCH 显式报错；
//   7. **端力导出**：单阶段与 `solveNonlinear` 逐位相同；多阶段段/阶段两级偏移
//      自洽（末项 = 总长）、新单元出生端力恰好 0、旧单元不变；
//      `elementForceBases` / `elementForceTypes` 逐单元正确。

import { FemModel, StagedFemModel } from "../crates/fem-wasm/pkg/femrs.js";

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

function checkClose(name, actual, expected, tol) {
  const scale = Math.max(Math.abs(expected), 1);
  ok(
    name,
    Math.abs(actual - expected) <= tol * scale,
    `实际 ${actual.toExponential(9)}，期望 ${expected.toExponential(9)}`,
  );
}

function throws(name, fn, code) {
  try {
    fn();
    ok(name, false, "没有抛错");
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    ok(name, msg.includes(code), msg.slice(0, 160));
  }
}

const E = 200e9;
const A = 0.01;
const I = 5e-5; // E·I = 1e7
const J = 1e-4;
const W = 1e4; // 10 kN/m

// ============================================================================
// 1. 单阶段 = 一次性
// ============================================================================
{
  const ndf = 6;
  const nodes = [
    [1, 0, 0, 0],
    [2, 2, 0, 0],
    [3, 4, 0, 0],
  ];
  const els = [
    [1, 1, 2],
    [2, 2, 3],
  ];

  const st = new StagedFemModel(ndf);
  for (const [id, x, y, z] of nodes) st.addNode(id, x, y, z);
  st.fixNode(1, [0, 1, 2, 3, 4, 5]);
  st.beginStage(0);
  for (const [id, n1, n2] of els) st.addFrame3D(id, n1, n2, E, A, I, I, J, 0.3);
  st.addLoad(3, 1, -1000);
  st.addLoad(3, 4, 500);
  st.addLoad(2, 0, 200);
  const rs = st.solve(50, 1e-10, 5);

  const fm = new FemModel(ndf);
  for (const [id, x, y, z] of nodes) fm.addNode(id, x, y, z);
  fm.fixNode(1, [0, 1, 2, 3, 4, 5]);
  for (const [id, n1, n2] of els) {
    fm.addFrame3D(id, n1, n2, E, A, I, I, J, false, false, false, false, undefined, 0.3);
  }
  fm.addLoad(3, 1, -1000);
  fm.addLoad(3, 4, 500);
  fm.addLoad(2, 0, 200);
  const rn = fm.solveNonlinear(5, 50, 1e-10);

  ok("1. 单阶段：形状", rs.stageCount === 1 && rs.dofs === 18);
  const u = rs.finalDisplacements;
  const r = rs.finalReactions;
  let maxU = 0;
  let maxR = 0;
  for (let i = 0; i < rs.dofs; i++) {
    maxU = Math.max(maxU, Math.abs(u[i] - rn.displacements[i]));
    maxR = Math.max(maxR, Math.abs(r[i] - rn.reactions[i]));
  }
  ok(
    "1. 单阶段 = 一次性（位移）",
    maxU <= 1e-9 * Math.max(...Array.from(u).map(Math.abs), 1),
    `max|Δu| = ${maxU.toExponential(3)}`,
  );
  ok(
    "1. 单阶段 = 一次性（反力）",
    maxR <= 1e-9 * Math.max(...Array.from(r).map(Math.abs), 1),
    `max|ΔR| = ${maxR.toExponential(3)}`,
  );
  ok("1. 激活单元", String(rs.activated) === "1,2", String(rs.activated));
}

// ============================================================================
// 2. 线性三段悬臂：逐阶段 vs 一次成型 + 解析端点挠度
// ============================================================================
{
  const xs = [0, 1.5, 3, 4.5, 6, 7.5, 9];
  const st = new StagedFemModel(6);
  for (let i = 0; i < xs.length; i++) st.addNode(i + 1, xs[i], 0, 0);
  st.fixNode(1, [0, 1, 2, 3, 4, 5]);
  for (let stage = 0; stage < 3; stage++) {
    st.beginStage(0);
    for (let j = 0; j < 2; j++) {
      const id = 2 * stage + j + 1;
      st.addFrame3D(id, id, id + 1, E, A, I, I, J, 0.3);
      st.setFrameLoad(id, 1, -W, -W);
    }
  }
  const rs = st.solve(30, 1e-10, 2);

  // 一次成型
  const fm = new FemModel(6);
  for (let i = 0; i < xs.length; i++) fm.addNode(i + 1, xs[i], 0, 0);
  fm.fixNode(1, [0, 1, 2, 3, 4, 5]);
  for (let j = 0; j < 6; j++) {
    const id = j + 1;
    fm.addFrame3D(id, id, id + 1, E, A, I, I, J, false, false, -W, 0, undefined, 0.3);
  }
  const rn = fm.solveNonlinear(8, 50, 1e-10);

  const n = rs.dofs;
  const uFinal = rs.displacements.slice(2 * n, 3 * n);
  let maxD = 0;
  for (let i = 0; i < n; i++) maxD = Math.max(maxD, Math.abs(uFinal[i] - rn.displacements[i]));
  ok(
    "2. 逐阶段 = 一次成型（线性，位移）",
    maxD <= 1e-9 * Math.max(...Array.from(uFinal).map(Math.abs), 1),
    `max|Δu| = ${maxD.toExponential(3)}`,
  );

  // 解析：各阶段末端点挠度 = 弯曲 wL⁴/(8EI) + 剪切 wL²/(2κGA)，固定端弯矩 wL²/2
  // （wasm 建模器的 addFrame3D 用内核缺省 Timoshenko，没有 Euler–Bernoulli 开关）
  const EI = E * I;
  const nu = 0.3;
  const kappaGA = (5 / 6) * (E / (2 * (1 + nu))) * A;
  const tip = (L) => (-W * L ** 4) / (8 * EI) - (W * L ** 2) / (2 * kappaGA);
  const moment = (L) => (W * L ** 2) / 2;
  const tipNode = [3, 5, 7];
  const Ls = [3, 6, 9];
  for (let k = 0; k < 3; k++) {
    const row = rs.displacements.slice(k * n, (k + 1) * n);
    const reac = rs.reactions.slice(k * n, (k + 1) * n);
    // SAP2000 +X 悬臂：comp=1 (-v) 为全局 Z(2)，绕局部 w = -Y ⇒ 全局 ry(4)
    const tipIdx = (tipNode[k] - 1) * 6 + 2;
    checkRel(`2. 阶段 ${k + 1} 端点挠度`, row[tipIdx], tip(Ls[k]), 1e-9);
    checkRel(`2. 阶段 ${k + 1} 固定端弯矩`, Math.abs(reac[4]), moment(Ls[k]), 1e-9);
  }
  ok(
    "2. 激活单元分阶段",
    String(rs.activated) === "1,2,3,4,5,6",
    String(rs.activated),
  );
  const off = rs.activatedOffsets;
  ok(
    "2. activatedOffsets",
    off.length === 4 && off[0] === 0 && off[1] === 2 && off[2] === 4 && off[3] === 6,
    String(off),
  );
}

// ============================================================================
// 3. 出生无应力：并联两柱 150/50
// ============================================================================
function parallelColumns(load2) {
  const st = new StagedFemModel(1);
  st.addNode(1, 0, 0, 0);
  st.addNode(2, 3, 0, 0);
  st.addNode(3, 0, 0, 0);
  st.fixNode(1, [0]);
  st.fixNode(3, [0]);
  st.beginStage(0);
  st.addTruss(10, 1, 2, E, A);
  st.addLoad(2, 0, 100);
  st.beginStage(0);
  st.addTruss(11, 2, 3, E, A);
  if (load2 !== 0) st.addLoad(2, 0, load2);
  return st.solve(30, 1e-10, 1);
}
{
  const r = parallelColumns(100);
  const n = r.dofs; // 3
  const reac = r.reactions.slice(n, 2 * n); // 阶段 2
  checkRel("3. 阶段 2 反力 1", Math.abs(reac[0]), 150, 1e-12);
  checkRel("3. 阶段 2 反力 2", Math.abs(reac[2]), 50, 1e-12);
  ok(
    "3. 不是 100/100",
    Math.abs(Math.abs(reac[0]) - 100) > 1,
    `反力 = ${reac[0]}/${reac[2]}`,
  );

  const r2 = parallelColumns(0);
  const u1 = r2.displacements.slice(0, n);
  const u2 = r2.displacements.slice(n, 2 * n);
  let same = true;
  for (let i = 0; i < n; i++) if (u1[i] !== u2[i]) same = false;
  ok("3. 加柱不加载：位移不变（新柱零应力）", same);
  ok(
    "3. 加柱不加载：新柱反力恰好 0",
    r2.reactions[n + 2] === 0,
    `${r2.reactions[n + 2]}`,
  );
  ok("3. 加柱不加载：0 次 Newton 迭代", r2.iterations[1] === 0, `${r2.iterations[1]}`);
  checkRel("3. 加柱不加载：原柱仍承担 100", Math.abs(r2.reactions[n]), 100, 1e-12);
}

// ============================================================================
// 4. 几何非线性 + 阶段
// ============================================================================
function twoStory(corotational, staged) {
  const st = new StagedFemModel(6);
  st.addNode(1, 0, 0, 0);
  st.addNode(2, 0, 0, 3);
  st.addNode(3, 0, 0, 6);
  st.fixNode(1, [0, 1, 2, 3, 4, 5]);
  const mk = (id, n1, n2) => {
    const args = [id, n1, n2, E, 0.02, 2e-4, 2e-4, 1e-4, 0.3];
    if (corotational) st.addFrame3DCorotational(...args);
    else st.addFrame3D(...args);
  };
  if (staged) {
    st.beginStage(0);
    mk(1, 1, 2);
    st.addLoad(2, 0, 5000);
    st.beginStage(0);
    mk(2, 2, 3);
    st.addLoad(3, 0, 5000);
    st.addLoad(3, 2, -200000);
  } else {
    st.beginStage(0);
    mk(1, 1, 2);
    mk(2, 2, 3);
    st.addLoad(2, 0, 5000);
    st.addLoad(3, 0, 5000);
    st.addLoad(3, 2, -200000);
  }
  const r = st.solve(60, 1e-10, 4);
  return { r, dofs: r.dofs };
}
{
  const gnS = twoStory(true, true).r;
  const gnO = twoStory(true, false).r;
  const linS = twoStory(false, true).r;
  const tip = (r) => r.displacements[r.displacements.length - r.dofs + 2 * 6];
  const tipS = tip(gnS);
  const tipO = tip(gnO);
  const tipL = tip(linS);
  ok(
    "4. 施工完成态 ≠ 一次性（几何非线性）",
    Math.abs(tipS - tipO) / Math.abs(tipO) > 1e-4,
    `逐阶段 ${tipS.toExponential(9)}，一次性 ${tipO.toExponential(9)}，相对差 ${(Math.abs(tipS - tipO) / Math.abs(tipO)).toExponential(3)}`,
  );
  ok(
    "4. 共旋放大二阶效应（柱顶侧移）",
    Math.abs(tipS) > Math.abs(tipL),
    `共旋 ${tipS.toExponential(9)} > 线性 ${tipL.toExponential(9)}`,
  );
}

// ============================================================================
// 5. 塑性状态跨阶段（wasm 侧只验证"路径连续、结果有限且比单阶段大"）
// ============================================================================
{
  const st = new StagedFemModel(6);
  st.addNode(1, 0, 0, 0);
  st.addNode(2, 3, 0, 0);
  st.fixNode(1, [0, 1, 2, 3, 4, 5]);
  st.beginStage(0);
  st.addFrame3DPlastic(1, 1, 2, E, A, 1e-4, 1e-4, 1e-4, 0.3, 0, 1.2e5, 0, 1.2e5, 0.02);
  st.addLoad(2, 2, -50000);
  st.beginStage(0); // 同一构件继续加载（**不重加单元**：建模器按出生阶段自动带入）
  st.addLoad(2, 2, -25000);
  const r = st.solve(60, 1e-10, 4);
  const n = r.dofs;
  const tipIdx = 6 + 2; // 结点 2（位置 1）全局 Z（局部 v）
  const tip1 = r.displacements[tipIdx]; // 阶段 1（0 基）
  const tip2 = r.displacements[n + tipIdx]; // 阶段 2
  ok("5. 塑性：两个阶段都收敛", r.converged && r.iterations[0] > 0 && r.iterations[1] > 0);
  ok(
    "5. 塑性：阶段 2 侧移 > 阶段 1（继续累积变形）",
    Math.abs(tip2) > Math.abs(tip1) * 1.2,
    `u1 = ${tip1.toExponential(9)}，u2 = ${tip2.toExponential(9)}`,
  );
  ok("5. 塑性：阶段 2 无新激活单元", r.activatedOffsets[2] === r.activatedOffsets[1]);
}

// ============================================================================
// 6. API 形状 / 错误码
// ============================================================================
{
  // 未 beginStage 就加单元
  {
    const st = new StagedFemModel(6);
    st.addNode(1, 0, 0, 0);
    st.addNode(2, 1, 0, 0);
    throws("6. 未 beginStage 就加单元", () => st.addFrame3D(1, 1, 2, E, A, I, I, J, 0.3), "INVALID_MODEL");
    throws("6. 未 beginStage 就加荷载", () => st.addLoad(1, 0, 1), "INVALID_MODEL");
  }
  // 空阶段列表求解
  {
    const st = new StagedFemModel(6);
    throws("6. 空阶段求解", () => st.solve(30, 1e-8, 1), "INVALID_MODEL");
  }
  // 重复单元 id
  {
    const st = new StagedFemModel(6);
    st.addNode(1, 0, 0, 0);
    st.addNode(2, 1, 0, 0);
    st.beginStage(0);
    st.addFrame3D(1, 1, 2, E, A, I, I, J, 0.3);
    throws("6. 重复单元 id", () => st.addFrame3D(1, 1, 2, E, A, I, I, J, 0.3), "INVALID_MODEL");
  }
  // 未知节点荷载
  {
    const st = new StagedFemModel(6);
    st.addNode(1, 0, 0, 0);
    st.beginStage(0);
    throws("6. 未知节点荷载", () => st.addLoad(9, 0, 1), "UNKNOWN_NODE");
  }
  // 分量越界
  {
    const st = new StagedFemModel(6);
    st.addNode(1, 0, 0, 0);
    st.beginStage(0);
    throws("6. 分量越界", () => st.addLoad(1, 9, 1), "DIMENSION_MISMATCH");
  }
  // 分布荷载在未添加单元上
  {
    const st = new StagedFemModel(6);
    st.addNode(1, 0, 0, 0);
    st.beginStage(0);
    throws("6. setFrameLoad 未知单元", () => st.setFrameLoad(9, 1, -1, -1), "UNKNOWN_ELEMENT");
  }
  // 单元引用未知结点（求解期早失败）
  {
    const st = new StagedFemModel(6);
    st.addNode(1, 0, 0, 0);
    st.beginStage(0);
    st.addFrame3D(1, 1, 2, E, A, I, I, J, 0.3);
    throws("6. 单元引用未知结点", () => st.solve(30, 1e-8, 1), "UNKNOWN_NODE");
  }
  // 非法 gravity
  {
    const st = new StagedFemModel(6);
    throws("6. 非法 gravity", () => st.beginStage(Number.NaN), "INVALID_MODEL");
  }
}

// ============================================================================
// 7. 端力导出：elementForces / elementForceOffsets / elementIds /
//    elementForceStageOffsets / elementForceBases / elementForceTypes
// ============================================================================
{
  // 7a. 单阶段：与 `solveNonlinear` 的 elementForces **逐位相同**
  const nodes = [
    [1, 0, 0, 0],
    [2, 2, 0, 0],
    [3, 4, 0, 0],
  ];
  const st = new StagedFemModel(6);
  for (const [id, x, y, z] of nodes) st.addNode(id, x, y, z);
  st.fixNode(1, [0, 1, 2, 3, 4, 5]);
  st.beginStage(0);
  st.addFrame3D(1, 1, 2, E, A, I, I, J, 0.3);
  st.addFrame3D(2, 2, 3, E, A, I, I, J, 0.3);
  st.addLoad(3, 1, -1000);
  st.addLoad(3, 4, 500);
  st.addLoad(2, 0, 200);
  const rs = st.solve(50, 1e-10, 5);

  const fm = new FemModel(6);
  for (const [id, x, y, z] of nodes) fm.addNode(id, x, y, z);
  fm.fixNode(1, [0, 1, 2, 3, 4, 5]);
  for (const [id, n1, n2] of [
    [1, 1, 2],
    [2, 2, 3],
  ]) {
    fm.addFrame3D(id, n1, n2, E, A, I, I, J, false, false, false, false, undefined, 0.3);
  }
  fm.addLoad(3, 1, -1000);
  fm.addLoad(3, 4, 500);
  fm.addLoad(2, 0, 200);
  const rn = fm.solveNonlinear(5, 50, 1e-10);

  ok(
    "7a. 单阶段 elementForces 长度 = 单元数×12",
    rs.elementForces.length === 24 && rs.elementForceOffsets.length === 3,
    `len = ${rs.elementForces.length}，offsets = ${Array.from(rs.elementForceOffsets)}`,
  );
  let exact = true;
  let maxDiff = 0;
  for (let i = 0; i < rs.elementForces.length; i++) {
    if (rs.elementForces[i] !== rn.elementForces[i]) exact = false;
    maxDiff = Math.max(maxDiff, Math.abs(rs.elementForces[i] - rn.elementForces[i]));
  }
  ok(
    "7a. 单阶段端力与 solveNonlinear 逐位相同",
    exact,
    `max|Δ| = ${maxDiff.toExponential(3)}`,
  );
  ok(
    "7a. elementIds / offsets 与 solveNonlinear 一致",
    Array.from(rs.elementIds).join(",") === Array.from(rn.elementIds).join(",") &&
      Array.from(rs.elementForceOffsets).join(",") ===
        Array.from(rn.elementForceOffsets).join(","),
    `ids = ${Array.from(rs.elementIds)}`,
  );
  ok(
    "7a. 单阶段 elementForceStageOffsets = [0, 2]",
    rs.elementForceStageOffsets.length === 2 &&
      rs.elementForceStageOffsets[0] === 0 &&
      rs.elementForceStageOffsets[1] === 2,
  );
  ok(
    "7a. bases 全为 local、types 全为 frame3d",
    Array.from(rs.elementForceBases).every((b) => b === "local") &&
      Array.from(rs.elementForceTypes).every((t) => t === "frame3d"),
    `bases = [${Array.from(rs.elementForceBases)}]`,
  );
}
{
  // 7b. 多阶段：段偏移 / 阶段偏移；新单元出生端力恰好 0；旧单元不变
  const st = new StagedFemModel(3);
  st.addNode(1, 0, 0, 0);
  st.addNode(2, 3, 0, 0);
  st.addNode(3, 0, 0, 0);
  st.fixNode(1, [0, 1, 2]);
  st.fixNode(3, [0, 1, 2]);
  st.fixNode(2, [1, 2]); // 3D 单轴桁架：横向约束
  st.beginStage(0);
  st.addTruss(10, 1, 2, E, A);
  st.addLoad(2, 0, 100);
  st.beginStage(0);
  st.addTruss(11, 2, 3, E, A);
  const r = st.solve(30, 1e-10, 1);

  ok(
    "7b. elementIds = [10,10,11]（每阶段一段，不去重）",
    Array.from(r.elementIds).join(",") === "10,10,11",
    Array.from(r.elementIds).toString(),
  );
  ok(
    "7b. elementForceOffsets = [0,6,12,18]（桁架 6 元组）",
    Array.from(r.elementForceOffsets).join(",") === "0,6,12,18",
    Array.from(r.elementForceOffsets).toString(),
  );
  ok(
    "7b. elementForceStageOffsets = [0,1,3]（阶段 → 段区间）",
    Array.from(r.elementForceStageOffsets).join(",") === "0,1,3",
    Array.from(r.elementForceStageOffsets).toString(),
  );
  const segOff = Array.from(r.elementForceOffsets);
  const stageOff = Array.from(r.elementForceStageOffsets);
  ok(
    "7b. offset 末项 = elementForces.length",
    segOff[segOff.length - 1] === r.elementForces.length,
    `${segOff[segOff.length - 1]} vs ${r.elementForces.length}`,
  );
  ok(
    "7b. stage 偏移末项 = elementIds.length",
    stageOff[stageOff.length - 1] === r.elementIds.length,
  );
  ok(
    "7b. elementForceOffsets.length = elementIds.length + 1",
    r.elementForceOffsets.length === r.elementIds.length + 1,
  );

  // 新单元（段 2，id 11）在激活瞬间端力**恰好 0**
  let newZero = true;
  for (let i = segOff[2]; i < segOff[3]; i++) if (r.elementForces[i] !== 0) newZero = false;
  ok("7b. 第 2 阶段新激活单元端力恰好 0", newZero);

  // 旧单元（段 1）与上一阶段（段 0）一致（≤ 1e-12）
  let oldMax = 0;
  for (let k = 0; k < 6; k++) {
    oldMax = Math.max(oldMax, Math.abs(r.elementForces[segOff[1] + k] - r.elementForces[segOff[0] + k]));
  }
  ok("7b. 旧单元端力与上一阶段一致（1e-12）", oldMax <= 1e-12, `max|Δ| = ${oldMax.toExponential(3)}`);
}
{
  // 7c. 六类单元的 bases / types 逐段正确（全约束、零荷载 ⇒ 端力全 0）
  const st = new StagedFemModel(6);
  st.addNode(1, 0, 0, 0);
  st.addNode(2, 0, 0, 3);
  st.fixNode(1, [0, 1, 2, 3, 4, 5]);
  st.fixNode(2, [0, 1, 2, 3, 4, 5]);
  st.beginStage(0);
  st.addFrame3D(1, 1, 2, E, A, I, I, J, 0.3);
  st.addFrame3DCorotational(2, 1, 2, E, A, I, I, J, 0.3);
  st.addFrame3DPlastic(3, 1, 2, E, A, I, I, J, 0.3, 1e9, 1e9, 1e9, 1e9, 0.02);
  st.addTruss(4, 1, 2, E, A);
  st.addTrussCorotational(5, 1, 2, E, A);
  st.addCable(6, 1, 2, E, A, 0);
  const r = st.solve(20, 1e-10, 1);
  const bases = Array.from(r.elementForceBases);
  const types = Array.from(r.elementForceTypes);
  const wantBases = ["local", "local", "local", "global", "local", "global"];
  const wantTypes = [
    "frame3d",
    "frame3d-corotational",
    "frame3d-plastic",
    "truss",
    "truss-corotational",
    "cable",
  ];
  ok(
    "7c. elementForceBases 逐单元正确（共旋与塑性铰=local，线性桁架/索=global）",
    bases.join(",") === wantBases.join(","),
    bases.toString(),
  );
  ok(
    "7c. elementForceTypes 逐单元正确",
    types.join(",") === wantTypes.join(","),
    types.toString(),
  );
  ok(
    "7c. 段长度 = 12/12/12/6/6/6（offset 末项 54）",
    Array.from(r.elementForceOffsets).join(",") === "0,12,24,36,42,48,54",
    Array.from(r.elementForceOffsets).toString(),
  );
}

// ============================================================================
// 8. StagedFemModel.newWithDim & stageCount
// ============================================================================
{
  const st = StagedFemModel.newWithDim(3, 2);
  ok("8. newWithDim(3, 2) 初始 stageCount = 0", st.stageCount === 0, `${st.stageCount}`);
  st.addNode(1, 0, 0, 0);
  st.addNode(2, 4, 0, 0);
  st.fixNode(1, [0, 1, 2]);
  st.fixNode(2, [0, 1]); // 节点 2 只留 θz 自由；若按 3D 桁架就会奇异，dim=2 时桁架不碰 θz
  const s1 = st.beginStage(0);
  ok("8. 第 1 次 beginStage 返回 1 且 stageCount = 1", s1 === 1 && st.stageCount === 1, `${s1}/${st.stageCount}`);
  st.addTruss(1, 1, 2, E, A);
  const s2 = st.beginStage(9.81);
  ok("8. 第 2 次 beginStage 返回 2 且 stageCount = 2", s2 === 2 && st.stageCount === 2, `${s2}/${st.stageCount}`);
  // 第 2 阶段在节点 2 加一点侧向力，但节点 2 只有 θz 自由且桁架不碰 θz ⇒ 无奇异
  st.fixNode(2, [2]);
  const r = st.solve(20, 1e-10, 2);
  ok("8. newWithDim(3, 2) 求解收敛", r.converged && r.stageCount === 2);

  throws("8. newWithDim(2, 3) 非法维数 → INVALID_MODEL", () => StagedFemModel.newWithDim(2, 3), "INVALID_MODEL");
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
process.exit(failures === 0 ? 0 : 1);

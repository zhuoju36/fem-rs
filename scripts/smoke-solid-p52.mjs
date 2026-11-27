// **P5.2 实体单元（hex8_tl / 面压力 / 温度 / 刚接）wasm 端到端冒烟测试**（nodejs）。
//
// 构建：
//   PATH="$HOME/.cargo/bin:$PATH" wasm-pack build crates/fem-wasm \
//       --target nodejs --release --no-opt --out-dir pkg --out-name femrs
// 运行：
//   node scripts/smoke-solid-p52.mjs
//
// 断言：
//   1. addHex8TL 大变形悬臂（8×1×2，PL²/EI = 3）：solveNonlinear 收敛，
//      端部挠度 4.6243 m（与内核基准一致，elastica 6.0325 m，误差 23%）；
//   2. setHex8FacePressure / setTet4FacePressure：合力 = q·A 沿外法向；
//      相对两面同压 → 零合力；退化面 → DEGENERATE_ELEMENT；面号越界 → INVALID_MODEL；
//   3. setSolidTemperature：自由膨胀零应力；全约束 σ = −E·α·Δt/(1−2ν)；
//      梯度 → INVALID_MODEL（只支持均匀升温）；
//   4. addRigidLink：两段框架刚接 = 连续梁（位移一致）；自连接/成环 → INVALID_MODEL；
//   5. 门禁：hex8_tl 进模态/屈曲 → NOT_IMPLEMENTED 且点名 hex8_tl。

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
    `实际 ${actual.toExponential(9)} 期望 ${expected.toExponential(9)} 相对 ${rel.toExponential(2)}`,
  );
}

function checkCode(fn, code, what) {
  try {
    fn();
    ok(what, false, `没有抛错，期望 [${code}]`);
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    ok(what, msg.includes(`[${code}]`), msg.slice(0, 170));
  }
}

const E = 200e9;
const NU = 0.3;
const ALPHA = 1.2e-5;

// ---------------------------------------------------------------------------
// 1. hex8_tl 大变形悬臂 vs 线性（PL²/EI = 3，8×1×2 网格）
// ---------------------------------------------------------------------------
{
  const L = 10.0;
  const EI = E / 12.0;
  const P = 3.0 * EI / (L * L);
  const nx = 8;
  const ny = 1;
  const nz = 2;
  const nid = (i, j, k) => 1 + i * (ny + 1) * (nz + 1) + j * (nz + 1) + k;
  const build = (tl) => {
    const m = new FemModel(3);
    for (let i = 0; i <= nx; i++)
      for (let j = 0; j <= ny; j++)
        for (let k = 0; k <= nz; k++)
          m.addNode(nid(i, j, k), (L * i) / nx, j, k / nz);
    let eid = 1;
    for (let i = 0; i < nx; i++)
      for (let j = 0; j < ny; j++)
        for (let k = 0; k < nz; k++) {
          const n = [
            nid(i, j, k),
            nid(i + 1, j, k),
            nid(i + 1, j + 1, k),
            nid(i, j + 1, k),
            nid(i, j, k + 1),
            nid(i + 1, j, k + 1),
            nid(i + 1, j + 1, k + 1),
            nid(i, j + 1, k + 1),
          ];
          if (tl) m.addHex8TL(eid, n, E, NU, 0.0);
          else m.addHex8(eid, n, E, NU, 0.0);
          eid++;
        }
    const tip = [];
    for (let j = 0; j <= ny; j++)
      for (let k = 0; k <= nz; k++) {
        tip.push(nid(nx, j, k));
        m.fixNode(nid(0, j, k), [0, 1, 2]);
      }
    for (const n of tip) m.addLoad(n, 2, -P / tip.length);
    return { m, tip };
  };
  const tipW = (m, tip, u) => {
    let s = 0;
    for (const n of tip) s += -u[(n - 1) * 3 + 2];
    return s / tip.length;
  };

  const { m, tip } = build(true);
  const r = m.solveNonlinear(5, 20, 1e-10);
  ok("hex8_tl: Newton 收敛", r.converged === true);
  const w = tipW(m, tip, r.displacements);
  // 内核基准（tests/solid_p52.rs 同网格）= 4.6243 m；Richardson 外推 6.0325
  checkRel("hex8_tl 大挠度 w（同网格基准 4.6243 m）", w, 4.6243, 1e-2);
  const { m: mlin, tip: tlin } = build(false);
  const rlin = mlin.solveStatic();
  const wlin = tipW(mlin, tlin, rlin.displacements);
  ok(
    "几何非线性显著减小挠度（TL 明显小于线性有限元）",
    w < 0.85 * wlin,
    `w_TL=${w.toFixed(4)} m，w_线性=${wlin.toFixed(4)} m（elastica 6.0325）`,
  );
  // 线性静力用 hex8_tl：与 addHex8 完全一致（零构形切线）
  const { m: mtl } = build(true);
  const rtl = mtl.solveStatic();
  let maxDiff = 0;
  for (let d = 0; d < rlin.displacements.length; d++)
    maxDiff = Math.max(maxDiff, Math.abs(rtl.displacements[d] - rlin.displacements[d]));
  ok("hex8_tl 线性静力 = hex8", maxDiff < 1e-9, `max|Δu|=${maxDiff.toExponential(2)}`);
}

// ---------------------------------------------------------------------------
// 2. 面压力：外法向、q·A、反对称零合力、错误路径
// ---------------------------------------------------------------------------
{
  const PTS = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
  ];
  const build = (face, q) => {
    const m = new FemModel(3);
    for (let i = 0; i < 8; i++) m.addNode(i + 1, PTS[i][0], PTS[i][1], PTS[i][2]);
    m.addHex8(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, 0.0);
    m.setHex8FacePressure(1, face, q);
    for (let n = 1; n <= 8; n++) m.fixNode(n, [0, 1, 2]);
    return m;
  };
  const q = 1.0e6;
  const reactSum = (r, c) => {
    let s = 0;
    for (let d = c; d < r.reactions.length; d += 3) s += r.reactions[d];
    return s;
  };
  // 面 6（ξ=+1，外法向 +x）：反力 = −q·A
  const m6 = build(6, q);
  const r6 = m6.solveStatic();
  checkRel("面 6 反力合力 Rx = −q·A", reactSum(r6, 0), -q, 1e-9);
  ok("面 6 无 y/z 合力", Math.abs(reactSum(r6, 1)) < 1e-6 && Math.abs(reactSum(r6, 2)) < 1e-6);
  // 面 1（ζ=−1，外法向 −z）：反力 = +q·A 沿 z
  const m1 = build(1, q);
  checkRel("面 1 反力合力 Rz = +q·A", reactSum(m1.solveStatic(), 2), q, 1e-9);
  // 相对两面同压（1 + 2）→ 零合力
  const m12 = new FemModel(3);
  for (let i = 0; i < 8; i++) m12.addNode(i + 1, PTS[i][0], PTS[i][1], PTS[i][2]);
  m12.addHex8(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, 0.0);
  m12.setHex8FacePressure(1, 1, q);
  m12.setHex8FacePressure(1, 2, q);
  for (let n = 1; n <= 8; n++) m12.fixNode(n, [0, 1, 2]);
  const r12 = m12.solveStatic();
  ok(
    "面 1+2 同压 → 零合力",
    Math.abs(reactSum(r12, 0)) + Math.abs(reactSum(r12, 1)) + Math.abs(reactSum(r12, 2)) < 1e-6,
    `ΣR=(${reactSum(r12, 0).toExponential(2)},${reactSum(r12, 1).toExponential(2)},${reactSum(r12, 2).toExponential(2)})`,
  );
  // tet4 面 1（斜面）：合力 q·A 沿 (1,1,1)/√3
  const T = [
    [0, 0, 0],
    [1, 0, 0],
    [0, 1, 0],
    [0, 0, 1],
  ];
  const qa = 3.0e6;
  const mt = new FemModel(3);
  for (let i = 0; i < 4; i++) mt.addNode(i + 1, T[i][0], T[i][1], T[i][2]);
  mt.addTet4(1, [1, 2, 3, 4], E, NU, 0.0);
  mt.setTet4FacePressure(1, 1, qa);
  for (let n = 1; n <= 4; n++) mt.fixNode(n, [0, 1, 2]);
  const rt = mt.solveStatic();
  const F = (qa * Math.sqrt(3)) / 2;
  for (let c = 0; c < 3; c++)
    checkRel(`tet4 面 1 反力分量 ${c}`, reactSum(rt, c), -F / Math.sqrt(3), 1e-9);

  // 错误路径
  checkCode(() => build(7, q), "INVALID_MODEL", "面号 7 → INVALID_MODEL");
  checkCode(() => build(0, q), "INVALID_MODEL", "面号 0 → INVALID_MODEL");
  // 退化面：顶面 4 个结点压成同一点
  const deg = new FemModel(3);
  for (let i = 0; i < 4; i++) deg.addNode(i + 1, PTS[i][0], PTS[i][1], PTS[i][2]);
  for (let i = 4; i < 8; i++) deg.addNode(i + 1, 0.5, 0.5, 0.5);
  deg.addHex8(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, 0.0);
  deg.setHex8FacePressure(1, 2, q);
  for (let n = 1; n <= 4; n++) deg.fixNode(n, [0, 1, 2]);
  checkCode(() => deg.solveStatic(), "DEGENERATE_ELEMENT", "退化面 → DEGENERATE_ELEMENT");
  // 不支持面压力的单元
  const mf = new FemModel(6);
  mf.addNode(1, 0, 0, 0);
  mf.addNode(2, 1, 0, 0);
  mf.addFrame3D(1, 1, 2, E, 0.01, 1e-4, 1e-4, 2e-4, false, false);
  checkCode(() => mf.setHex8FacePressure(1, 1, q), "NOT_IMPLEMENTED", "框架面压 → NOT_IMPLEMENTED");
}

// ---------------------------------------------------------------------------
// 3. 温度：自由膨胀零应力 / 全约束 / 梯度拒绝
// ---------------------------------------------------------------------------
{
  const PTS = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
  ];
  const dt = 25.0;
  const e0 = ALPHA * dt;
  const sigma = (-E * e0) / (1 - 2 * NU);
  // 全约束：反力 = σ（x=1 面 4 个结点）
  const mc = new FemModel(3);
  for (let i = 0; i < 8; i++) mc.addNode(i + 1, PTS[i][0], PTS[i][1], PTS[i][2]);
  mc.addHex8(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, 0.0);
  mc.setSolidTemperature(1, dt, ALPHA);
  for (let n = 1; n <= 8; n++) mc.fixNode(n, [0, 1, 2]);
  const rc = mc.solveStatic();
  let rx = 0;
  for (const n of [2, 3, 6, 7]) rx += rc.reactions[(n - 1) * 3];
  checkRel("全约束 σxx = −E·α·Δt/(1−2ν)", rx, sigma, 1e-9);
  const sc = mc.solidStresses(rc.displacements)[0];
  for (let c = 0; c < 3; c++)
    checkRel(`全约束应力分量 ${c}`, sc.centroid.sigma[c], sigma, 1e-9);
  // 自由膨胀：只约束刚体模态 → 零应力，位移 = ε0·x
  const mf = new FemModel(3);
  for (let i = 0; i < 8; i++) mf.addNode(i + 1, PTS[i][0], PTS[i][1], PTS[i][2]);
  mf.addHex8(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, 0.0);
  mf.setSolidTemperature(1, dt, ALPHA);
  mf.fixNode(1, [0, 1, 2]);
  mf.fixNode(2, [1, 2]);
  mf.fixNode(4, [2]);
  const rf = mf.solveStatic();
  // node 7 = (1,1,1) → u = (ε0, ε0, ε0)
  checkRel("自由膨胀 u_x(1,1,1) = ε0", rf.displacements[6 * 3], e0, 1e-9);
  checkRel("自由膨胀 u_z(1,1,1) = ε0", rf.displacements[6 * 3 + 2], e0, 1e-9);
  const sf = mf.solidStresses(rf.displacements)[0];
  let maxS = 0;
  for (const p of sf.points) for (const v of p.sigma) maxS = Math.max(maxS, Math.abs(v));
  ok("自由膨胀应力 ≈ 0", maxS < 1e-9 * E * e0, `max|σ|=${maxS.toExponential(2)} Pa`);
  // 梯度拒绝
  checkCode(
    () => mc.setElementTemperature(1, dt, 5.0, ALPHA),
    "INVALID_MODEL",
    "实体温度梯度 → INVALID_MODEL",
  );
  checkCode(() => mc.setSolidTemperature(99, dt, ALPHA), "UNKNOWN_ELEMENT", "未知单元 → UNKNOWN_ELEMENT");
}

// ---------------------------------------------------------------------------
// 4. 刚接：两段框架 = 连续梁；错误路径
// ---------------------------------------------------------------------------
{
  const L = 10.0;
  const p = 1.0e5;
  const [a, iy, iz, j] = [0.01, 1.0e-4, 1.0e-4, 2.0e-4];
  const frame = (m, id, n1, n2) =>
    m.addFrame3D(id, n1, n2, E, a, iy, iz, j, false, false, null, null, null, NU);

  // 连续梁：1-2-3
  const cont = new FemModel(6);
  cont.addNode(1, 0, 0, 0);
  cont.addNode(2, L / 2, 0, 0);
  cont.addNode(3, L, 0, 0);
  frame(cont, 1, 1, 2);
  frame(cont, 2, 2, 3);
  cont.fixNode(1, [0, 1, 2, 3, 4, 5]);
  cont.addLoad(3, 2, -p);
  const rCont = cont.solveStatic();

  // 拆分 + addRigidLink：1-2 | 3-4（2 与 3 重合）
  const split = new FemModel(6);
  split.addNode(1, 0, 0, 0);
  split.addNode(2, L / 2, 0, 0);
  split.addNode(3, L / 2, 0, 0);
  split.addNode(4, L, 0, 0);
  frame(split, 1, 1, 2);
  frame(split, 2, 3, 4);
  split.fixNode(1, [0, 1, 2, 3, 4, 5]);
  split.addRigidLink(2, 3);
  split.addLoad(4, 2, -p);
  const rSplit = split.solveStatic();

  // 位移逐分量一致（2↔2、3↔4）
  let maxDiff = 0;
  for (let c = 0; c < 6; c++) {
    maxDiff = Math.max(
      maxDiff,
      Math.abs(rSplit.displacements[(2 - 1) * 6 + c] - rCont.displacements[(2 - 1) * 6 + c]),
      Math.abs(rSplit.displacements[(4 - 1) * 6 + c] - rCont.displacements[(3 - 1) * 6 + c]),
    );
  }
  ok("addRigidLink 刚接 = 连续梁", maxDiff < 1e-10, `max|Δu|=${maxDiff.toExponential(2)}`);
  // 弯矩可传：mpcForces 在从结点 3 的转动分量非零
  let mpcMoment = 0;
  for (let c = 3; c < 6; c++) mpcMoment = Math.max(mpcMoment, Math.abs(rSplit.mpcForces[(3 - 1) * 6 + c]));
  ok("刚接传递弯矩（mpcForces）", mpcMoment > 1.0, `max|Q_θ|=${mpcMoment.toExponential(3)} N·m`);

  checkCode(() => split.addRigidLink(2, 2), "INVALID_MODEL", "自连接 → INVALID_MODEL");
  checkCode(() => split.addRigidLink(3, 2), "INVALID_MODEL", "成环 → INVALID_MODEL");
  const m3 = new FemModel(3);
  m3.addNode(1, 0, 0, 0);
  m3.addNode(2, 1, 0, 0);
  checkCode(() => m3.addRigidLink(1, 2), "DIMENSION_MISMATCH", "ndf=3 → DIMENSION_MISMATCH");
}

// ---------------------------------------------------------------------------
// 5. 门禁：hex8_tl 只进非线性 / 弧长
// ---------------------------------------------------------------------------
{
  const PTS = [
    [0, 0, 0],
    [1, 0, 0],
    [1, 1, 0],
    [0, 1, 0],
    [0, 0, 1],
    [1, 0, 1],
    [1, 1, 1],
    [0, 1, 1],
  ];
  const m = new FemModel(3);
  for (let i = 0; i < 8; i++) m.addNode(i + 1, PTS[i][0], PTS[i][1], PTS[i][2]);
  m.addHex8TL(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, 0.0);
  for (let n = 1; n <= 4; n++) m.fixNode(n, [0, 1, 2]);
  for (let n = 5; n <= 8; n++) m.addLoad(n, 2, 2.5e5);
  // 模态 / 屈曲：显式拒绝且点名 hex8_tl
  try {
    m.solveModal(1);
    ok("hex8_tl 模态拒绝", false, "没有抛错");
  } catch (e) {
    const msg = String(e.message);
    ok(
      "hex8_tl 模态拒绝（NOT_IMPLEMENTED + 点名）",
      msg.includes("[NOT_IMPLEMENTED]") && msg.includes("hex8_tl"),
      msg.slice(0, 140),
    );
  }
  try {
    m.solveBuckling(1);
    ok("hex8_tl 屈曲拒绝", false, "没有抛错");
  } catch (e) {
    const msg = String(e.message);
    ok(
      "hex8_tl 屈曲拒绝（NOT_IMPLEMENTED + 点名）",
      msg.includes("[NOT_IMPLEMENTED]") && msg.includes("hex8_tl"),
      msg.slice(0, 140),
    );
  }
  // 非线性静力可用
  const r = m.solveNonlinear(3, 20, 1e-10);
  ok("hex8_tl solveNonlinear 可用", r.converged === true);
  // 线性 hex8 进非线性：拒绝并点名 hex8_tl
  const lin = new FemModel(3);
  for (let i = 0; i < 8; i++) lin.addNode(i + 1, PTS[i][0], PTS[i][1], PTS[i][2]);
  lin.addHex8(7, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, 0.0);
  for (let n = 1; n <= 4; n++) lin.fixNode(n, [0, 1, 2]);
  for (let n = 5; n <= 8; n++) lin.addLoad(n, 2, 2.5e5);
  try {
    lin.solveNonlinear(3, 20, 1e-10);
    ok("线性 hex8 非线性拒绝", false, "没有抛错");
  } catch (e) {
    const msg = String(e.message);
    ok(
      "线性 hex8 非线性拒绝（点名 hex8_tl）",
      msg.includes("[NOT_IMPLEMENTED]") && msg.includes("hex8_tl"),
      msg.slice(0, 160),
    );
  }
}

console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAILURE(S)`);
process.exit(failures === 0 ? 0 : 1);

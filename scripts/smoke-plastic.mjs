// **集中塑性铰框架单元（addFrame3DPlastic）的 wasm 端到端冒烟测试**（node）。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-plastic.mjs
//
// 覆盖：
//   1. **弹性退化**：addFrame3DPlastic（容量=∞）与 addFrame3D 在 solveStatic 中
//      位移/端力**逐位一致**（Object.is，含 -0）；
//   2. **单柱塑性铰**：solveNonlinear 到 M = 1.5 My，柱顶位移 = 弹性 + θ_p·H，
//      与双线性骨架手算 < 1e-6；
//   3. **alpha 默认值**：alpha = 0 与显式 0.02 结果逐位一致（wasm 层 0 → 0.02）；
//   4. **门式刚架塑性铰位置**：梁端 + 柱底 |M|/My ≥ 1，柱顶（大容量）不出铰；
//   5. **Pushover**：单层单跨位移控制到 2% 层间位移角，出现明显屈服拐点，
//      屈服后刚度 ≈ α 倍弹性刚度（报告实测比值）。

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

// ---------------------------------------------------------------------------
// 公共参数
// ---------------------------------------------------------------------------
const E = 200e9;
const NU = 0.3;
const A = 0.012;
const IY = 1.2e-4;
const IZ = 1.2e-4;
const JJ = 2.0e-4;
const G = E / (2 * (1 + NU));
const AS = (5 / 6) * A;
const H = 4.0;
const BAY = 6.0;

const elementForce = (r, id) => {
  const ids = Array.from(r.elementIds);
  const off = Array.from(r.elementForceOffsets);
  const k = ids.indexOf(id);
  return Array.from(r.elementForces.slice(off[k], off[k + 1]));
};

const addFrame3DLinear = (m, id, n1, n2) =>
  // 尾部可选参数全部省略：内核默认 Timoshenko（A_s = 5/6 A，G = E/(2(1+ν))）
  m.addFrame3D(
    id, n1, n2, E, A, IY, IZ, JJ,
    false, false,        // hinge1, hinge2
    undefined, undefined, undefined, NU, // udl_y, udl_z, density, nu
  );

// ---------------------------------------------------------------------------
// 1) 弹性退化：Frame3D vs Frame3DPlastic（容量 ∞）
// ---------------------------------------------------------------------------
{
  const build = (plastic) => {
    const m = new FemModel(6);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 0, 0, H);
    if (plastic) {
      // i 端 mz（局部 z = 平面内）给容量，其余也大；这里全部 1e12 ⇒ 永不屈服
      m.addFrame3DPlastic(1, 1, 2, E, A, IY, IZ, JJ, NU, 1e12, 1e12, 1e12, 1e12, 0.02);
    } else {
      addFrame3DLinear(m, 1, 1, 2);
    }
    m.fixNode(1, [0, 1, 2, 3, 4, 5]);
    m.addLoad(2, 0, 3.0e4);
    return m;
  };
  const rl = build(false).solveStatic();
  const rp = build(true).solveStatic();
  checkBitEq(
    "弹性退化：solveStatic 位移逐位一致",
    Array.from(rp.displacements),
    Array.from(rl.displacements),
  );
  checkBitEq(
    "弹性退化：solveStatic 端力逐位一致",
    Array.from(rp.elementForces),
    Array.from(rl.elementForces),
  );
}

// ---------------------------------------------------------------------------
// 悬臂柱手算工具
// ---------------------------------------------------------------------------
const hingeStiffness = (l) => {
  const phi = (12 * E * IZ) / (G * AS * l * l);
  return ((4 + phi) * E * IZ) / (l * (1 + phi));
};
const elasticTip = (p, l) => (p * l ** 3) / (3 * E * IZ) + (p * l) / (G * AS);

// ---------------------------------------------------------------------------
// 2) 单柱塑性铰 + 3) alpha 默认值
// ---------------------------------------------------------------------------
{
  const my = 1.0e5;
  const alpha = 0.02;
  const p = (1.5 * my) / H;
  const build = (a) => {
    const m = new FemModel(6);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 0, 0, H);
    // i 端局部 z 的塑性弯矩 = mz_i
    m.addFrame3DPlastic(1, 1, 2, E, A, IY, IZ, JJ, NU, 1e12, my, 1e12, 1e12, a);
    m.fixNode(1, [0, 1, 2, 3, 4, 5]);
    m.addLoad(2, 0, p);
    return m;
  };
  const r = build(alpha).solveNonlinear(10, 60, 1e-10);
  ok("单柱塑性铰：Newton 收敛", r.converged, `iterations = ${r.iterations}`);
  const ke = hingeStiffness(H);
  const thetaP = (1.5 * my - my) / (alpha * ke);
  const expected = elasticTip(p, H) + thetaP * H;
  checkRel("单柱塑性铰：柱顶位移 = 弹性 + θ_p·H", r.displacements[6], expected, 1e-6);
  const baseM = Math.abs(elementForce(r, 1)[5]);
  checkRel("单柱塑性铰：柱底弯矩 = 1.5 My", baseM, 1.5 * my, 1e-8);

  // alpha = 0 在 wasm 层映射为 0.02 ⇒ 与显式 0.02 逐位一致
  const r0 = build(0).solveNonlinear(10, 60, 1e-10);
  checkBitEq(
    "alpha = 0（wasm 默认 0.02）与显式 0.02 逐位一致",
    Array.from(r0.displacements),
    Array.from(r.displacements),
  );
  console.log(
    `      θ_p = ${thetaP.toExponential(6)} rad，柱顶位移 ${r.displacements[6].toExponential(9)} m`,
  );
}

// ---------------------------------------------------------------------------
// 门式刚架（两柱一梁）
// ---------------------------------------------------------------------------
const buildPortal = (plastic, myBeam, myCol) => {
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, BAY, 0, 0);
  m.addNode(3, 0, 0, H);
  m.addNode(4, BAY, 0, H);
  if (plastic) {
    // 柱：局部 z 为平面内弯曲 ⇒ mz；柱底给容量、柱顶大值
    for (const [id, n1, n2] of [
      [1, 1, 3],
      [2, 2, 4],
    ]) {
      m.addFrame3DPlastic(id, n1, n2, E, A, IY, IZ, JJ, NU, 1e12, myCol, 1e12, 1e12, 0.02);
    }
    // 梁：SAP2000 水平梁 w = -Y，X-Z 平面内弯曲 = 局部 w（mz）；两端都给容量
    m.addFrame3DPlastic(3, 3, 4, E, A, IY, IZ, JJ, NU, 1e12, myBeam, 1e12, myBeam, 0.02);
  } else {
    addFrame3DLinear(m, 1, 1, 3);
    addFrame3DLinear(m, 2, 2, 4);
    addFrame3DLinear(m, 3, 3, 4);
  }
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);
  m.fixNode(2, [0, 1, 2, 3, 4, 5]);
  for (const n of [3, 4]) m.fixNode(n, [1, 3, 5]); // 平面内：ux / uz / ry
  return m;
};

// 弹性标定：柱顶同步位移 0.06 m 的杆端弯矩
const cal = buildPortal(false);
cal.prescribeNode(3, 0, 0.06);
cal.prescribeNode(4, 0, 0.06);
const rCal = cal.solveStatic();
const mColBaseEl = Math.abs(elementForce(rCal, 1)[5]);
const mBeamEl = Math.abs(elementForce(rCal, 3)[5]);
const myCol = 0.7 * mColBaseEl;
const myBeam = 0.7 * mBeamEl;

// ---------------------------------------------------------------------------
// 4) 门式刚架塑性铰位置（2% 层间位移角）
// ---------------------------------------------------------------------------
{
  const m = buildPortal(true, myBeam, myCol);
  m.prescribeNode(3, 0, 0.08);
  m.prescribeNode(4, 0, 0.08);
  const r = m.solveNonlinear(10, 80, 1e-10);
  ok("门式刚架：Newton 收敛", r.converged, `iterations = ${r.iterations}`);

  const rows = [
    ["柱1 柱底(i)", Math.abs(elementForce(r, 1)[5]) / myCol],
    ["柱1 柱顶(j)", Math.abs(elementForce(r, 1)[11]) / 1e12],
    ["柱2 柱底(i)", Math.abs(elementForce(r, 2)[5]) / myCol],
    ["柱2 柱顶(j)", Math.abs(elementForce(r, 2)[11]) / 1e12],
    ["梁 左端(i)", Math.abs(elementForce(r, 3)[5]) / myBeam],
    ["梁 右端(j)", Math.abs(elementForce(r, 3)[11]) / myBeam],
  ];
  for (const [name, ratio] of rows) {
    console.log(`      ${name}: |M|/My = ${ratio.toFixed(4)}`);
  }
  const at = (k) => rows[k][1];
  ok("塑性铰：柱底屈服", at(0) >= 1 && at(2) >= 1, `${at(0).toFixed(4)} / ${at(2).toFixed(4)}`);
  ok("塑性铰：梁两端屈服", at(4) >= 1 && at(5) >= 1, `${at(4).toFixed(4)} / ${at(5).toFixed(4)}`);
  ok("塑性铰：柱顶未出铰", at(1) < 1e-3 && at(3) < 1e-3, `${at(1).toExponential(2)} / ${at(3).toExponential(2)}`);
}

// ---------------------------------------------------------------------------
// 5) Pushover：位移控制到 2% 层间位移角
// ---------------------------------------------------------------------------
{
  const nPts = 12;
  const pts = [];
  for (let k = 1; k <= nPts; k++) {
    const d = 0.02 * H * (k / nPts);
    const m = buildPortal(true, myBeam, myCol);
    m.prescribeNode(3, 0, d);
    m.prescribeNode(4, 0, d);
    const r = m.solveNonlinear(10, 80, 1e-10);
    if (!r.converged) {
      ok(`Pushover δ=${d}`, false, "不收敛");
      continue;
    }
    // 基底剪力 = 两个柱底水平反力之和的相反数
    const V = -(r.reactions[0] + r.reactions[6]);
    pts.push([d, V]);
  }
  ok("Pushover：所有点收敛", pts.length === nPts, `${pts.length}/${nPts}`);

  const k0 = pts[0][1] / pts[0][0];
  const [dN, vN] = pts[pts.length - 1];
  const [dP, vP] = pts[pts.length - 2];
  const kPost = (vN - vP) / (dN - dP);
  const ratio = kPost / k0;
  let knee = null;
  for (let i = 1; i < pts.length; i++) {
    const kt = (pts[i][1] - pts[i - 1][1]) / (pts[i][0] - pts[i - 1][0]);
    if (kt < 0.1 * k0) {
      knee = [pts[i][0], kt];
      break;
    }
  }
  console.log("      Pushover 曲线（位移控制）：");
  for (let i = 0; i < pts.length; i += 2) {
    console.log(
      `        δ = ${pts[i][0].toFixed(4)} m（${((100 * pts[i][0]) / H).toFixed(2)}%），V = ${pts[i][1].toExponential(4)} N`,
    );
  }
  ok("Pushover：出现屈服拐点", knee !== null,
     knee ? `δ ≈ ${knee[0].toFixed(4)} m，切线 = ${((100 * knee[1]) / k0).toFixed(2)}% K0` : "未出现");
  ok("Pushover：屈服后刚度为正在 α 的量级",
     kPost > 0 && ratio > 0.5 * 0.02 && ratio < 1.5 * 0.02,
     `Kpost/K0 = ${ratio.toExponential(4)} = ${(ratio / 0.02).toFixed(3)}α`);
}

console.log(failures === 0 ? "\n全部通过。" : `\n${failures} 项失败。`);
process.exit(failures === 0 ? 0 : 1);

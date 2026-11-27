// **P5.2b 实体材料非线性（hex8_j2 / addHex8J2）wasm 端到端冒烟测试**（nodejs）。
//
// 构建：
//   PATH="$HOME/.cargo/bin:$PATH" wasm-pack build crates/fem-wasm \
//       --target nodejs --release --no-opt --out-dir pkg --out-name femrs
// 运行：
//   node scripts/smoke-solid-p52b.mjs
//
// 断言：
//   1. 单轴理想塑性压缩：σ = fy 平台（σzz = −fy、σ_vm = fy、εp = ε − fy/E）；
//   2. 单轴等向硬化拉伸：σ = E(fy + H·ε)/(E + H)、εp = (σ − fy)/H；
//   3. 循环：弹性卸载（斜率 E、εp 不变）→ 反向压缩屈服（σ = −(fy + H·εp)）；
//   4. 应力输出：kind = "hex8_j2"、8 个 Gauss + centroid、equivalentPlasticStrain、
//      plastic 标志；线弹性 hex8 的 equivalentPlasticStrain 为 null；
//   5. 路径门禁：solveStatic / solveModal → NOT_IMPLEMENTED 且点名 hex8_j2；
//      hex8_tl + hex8_j2 混用 → solveNonlinear 显式拒绝；
//   6. 旧模型位模式哈希（hex8 / hex8_tl / shell4 / plate4）不因 P5.2b 改变。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;

function ok(name, pass, detail = "") {
  console.log(`${pass ? "ok  " : "FAIL"} ${name}${detail ? "：" + detail : ""}`);
  if (!pass) failures++;
}

function checkRel(name, actual, expected, tol) {
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);
  ok(name, rel <= tol,
    `实际 ${actual.toExponential(9)} 期望 ${expected.toExponential(9)} 相对 ${rel.toExponential(2)}`);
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

/** FNV-1a 64 位（对 Float64Array 的 IEEE-754 位模式）。 */
function fnv64(arr) {
  const buf = new DataView(new ArrayBuffer(8));
  let h = 0xcbf29ce484222325n;
  const p = 0x100000001b3n;
  const mask = 0xffffffffffffffffn;
  for (let i = 0; i < arr.length; i++) {
    buf.setFloat64(0, arr[i], true);
    for (let b = 0; b < 8; b++) {
      h ^= BigInt(buf.getUint8(b));
      h = (h * p) & mask;
    }
  }
  return "0x" + h.toString(16).padStart(16, "0");
}

const E = 200e9;
const NU = 0.3;
const FY = 235e6;
const H = 2e9;

const CUBE = [
  [0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0],
  [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1],
];

/** 单轴立方体（位移控制）：底面 z 固定 + 消 3 个刚体转动 + 原点平动。 */
function uniaxial(fy, h, density = 0) {
  const m = new FemModel(3);
  for (let i = 0; i < 8; i++) m.addNode(i + 1, CUBE[i][0], CUBE[i][1], CUBE[i][2]);
  m.addHex8J2(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, fy, h, density);
  for (let n = 1; n <= 4; n++) m.fixNode(n, [2]);
  m.fixNode(1, [0, 1]);
  m.fixNode(2, [1]);
  m.fixNode(5, [0, 1]);
  return m;
}

function topDisp(m, uz) {
  for (let n = 5; n <= 8; n++) m.prescribeNode(n, 2, uz);
}

function stressOf(m, u) {
  const all = m.solidStresses(u);
  if (all.length !== 1) throw new Error(`实体单元数 ${all.length} != 1`);
  return all[0];
}

// ---------------------------------------------------------------------------
// 1. 单轴理想塑性压缩（H = 0）：σ = fy 平台
// ---------------------------------------------------------------------------
{
  const m = uniaxial(FY, 0.0);
  const epsT = 1e-2;
  topDisp(m, -epsT);
  const r = m.solveNonlinear(5, 30, 1e-8);
  ok("理想塑性压缩：Newton 收敛", r.converged === true, `steps=${r.steps}`);
  const s = stressOf(m, r.displacements);
  ok("应力输出 kind = hex8_j2", s.kind === "hex8_j2", s.kind);
  ok("应力输出 8 个 Gauss 点", s.points.length === 8);
  const p0 = s.points[0];
  checkRel("理想塑性 σzz = −fy", p0.sigma[2], -FY, 1e-6);
  checkRel("理想塑性 vonMises = fy", p0.vonMises, FY, 1e-6);
  checkRel("理想塑性 εp = ε − fy/E", p0.equivalentPlasticStrain, epsT - FY / E, 1e-4);
  ok("plastic 标志 = true", p0.plastic === true);
  ok("centroid 也有 εp", s.centroid.equivalentPlasticStrain > 0);
}

// ---------------------------------------------------------------------------
// 2. 单轴等向硬化拉伸：σ = E(fy + H·ε)/(E + H)
// ---------------------------------------------------------------------------
{
  const m = uniaxial(FY, H);
  const epsT = 2e-2;
  topDisp(m, epsT);
  const r = m.solveNonlinear(5, 30, 1e-8);
  ok("硬化拉伸：收敛", r.converged === true);
  const sigma = (E * (FY + H * epsT)) / (E + H);
  const epsP = (sigma - FY) / H;
  const s = stressOf(m, r.displacements);
  checkRel("硬化 σzz", s.points[0].sigma[2], sigma, 1e-5);
  checkRel("硬化 εp", s.points[0].equivalentPlasticStrain, epsP, 1e-4);
}

// ---------------------------------------------------------------------------
// 3. 循环：拉伸 → 弹性卸载 → 反向压缩屈服
// ---------------------------------------------------------------------------
{
  const m = uniaxial(FY, H);
  // (1) 拉伸到 ε = 5e-3
  topDisp(m, 5e-3);
  const r1 = m.solveNonlinear(4, 30, 1e-8);
  const sigma1 = (E * (FY + H * 5e-3)) / (E + H);
  const epsP1 = (sigma1 - FY) / H;
  const s1 = stressOf(m, r1.displacements);
  checkRel("循环：峰值 σzz", s1.points[0].sigma[2], sigma1, 1e-5);

  // (2) 弹性卸载到 ε = 3e-3（暖启动）
  topDisp(m, 3e-3);
  const r2 = m.solveNonlinearIncremental(2, 30, 1e-8);
  const s2 = stressOf(m, r2.displacements);
  checkRel("循环：卸载斜率 = E", s2.points[0].sigma[2], sigma1 - E * 2e-3, 1e-6);
  checkRel("循环：卸载不产生新 εp", s2.points[0].equivalentPlasticStrain, epsP1, 1e-12);

  // (3) 反向压缩到 ε = −5e-3
  const eps3 = -5e-3;
  const p = (E * (epsP1 - eps3) - FY - H * epsP1) / (E + H);
  const epsP3 = epsP1 + p;
  const sigma3 = -(FY + H * epsP3);
  topDisp(m, eps3);
  const r3 = m.solveNonlinearIncremental(3, 30, 1e-8);
  const s3 = stressOf(m, r3.displacements);
  checkRel("循环：反向屈服 σzz（解析）", s3.points[0].sigma[2], sigma3, 1e-4);
  checkRel("循环：反向 εp（累积）", s3.points[0].equivalentPlasticStrain, epsP3, 1e-4);
  ok("循环：反向应力为压", s3.points[0].sigma[2] < 0);
}

// ---------------------------------------------------------------------------
// 4. 线弹性 hex8 的塑性字段为 null / false（口径统一）
// ---------------------------------------------------------------------------
{
  const m = new FemModel(3);
  for (let i = 0; i < 8; i++) m.addNode(i + 1, CUBE[i][0], CUBE[i][1], CUBE[i][2]);
  m.addHex8(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, 0);
  for (let n = 1; n <= 4; n++) m.fixNode(n, [0, 1, 2]);
  m.addLoad(8, 2, 1e5);
  const r = m.solveStatic();
  const s = m.solidStresses(r.displacements)[0];
  ok("hex8 的 equivalentPlasticStrain = null", s.points[0].equivalentPlasticStrain === null);
  ok("hex8 的 plastic = false", s.points[0].plastic === false);
}

// ---------------------------------------------------------------------------
// 5. 路径门禁
// ---------------------------------------------------------------------------
{
  const m = uniaxial(FY, H);
  m.addLoad(8, 2, -1e5);
  checkCode(() => m.solveStatic(), "NOT_IMPLEMENTED", "线性静力拒绝 hex8_j2");
  checkCode(() => m.solveModal(2), "NOT_IMPLEMENTED", "模态拒绝 hex8_j2");
  checkCode(() => m.solveBuckling(2), "NOT_IMPLEMENTED", "屈曲拒绝 hex8_j2");
  checkCode(() => m.solvePDelta(10, 1e-6), "NOT_IMPLEMENTED", "P-Δ 拒绝 hex8_j2");
  // 混用 hex8_tl + hex8_j2
  const mix = uniaxial(FY, H);
  mix.addHex8TL(2, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, 0);
  topDisp(mix, -1e-3);
  checkCode(() => mix.solveNonlinear(2, 10, 1e-8), "NOT_IMPLEMENTED", "几何+材料混用拒绝");
  // 非线性 / 弧长法可用
  const m2 = uniaxial(FY, H);
  topDisp(m2, -2e-3);
  const r = m2.solveNonlinear(3, 30, 1e-8);
  ok("非线性静力可用（hex8_j2）", r.converged === true);
}

// ---------------------------------------------------------------------------
// 6. 旧模型位模式哈希（hex8 / hex8_tl / shell4 / plate4）
// ---------------------------------------------------------------------------
{
  // (a) hex8 线性静力 + 面压力
  const h = new FemModel(3);
  for (let i = 0; i < 8; i++) h.addNode(i + 1, CUBE[i][0], CUBE[i][1], CUBE[i][2]);
  h.addHex8(1, [1, 2, 3, 4, 5, 6, 7, 8], E, NU, 7850);
  for (let n = 1; n <= 4; n++) h.fixNode(n, [0, 1, 2]);
  h.setHex8FacePressure(1, 6, 1e6);
  const rh = h.solveStatic();
  const hHex8 = fnv64(rh.displacements);

  // (b) hex8_tl 非线性静力悬臂（4×1×1）
  const tl = (() => {
    const nx = 4, ny = 1, nz = 1, L = 4.0;
    const nid = (i, j, k) => 1 + i * (ny + 1) * (nz + 1) + j * (nz + 1) + k;
    const m = new FemModel(3);
    for (let i = 0; i <= nx; i++)
      for (let j = 0; j <= ny; j++)
        for (let k = 0; k <= nz; k++)
          m.addNode(nid(i, j, k), (L * i) / nx, j, k);
    let eid = 1;
    for (let i = 0; i < nx; i++)
      for (let j = 0; j < ny; j++)
        for (let k = 0; k < nz; k++) {
          const n = [nid(i, j, k), nid(i + 1, j, k), nid(i + 1, j + 1, k), nid(i, j + 1, k),
            nid(i, j, k + 1), nid(i + 1, j, k + 1), nid(i + 1, j + 1, k + 1), nid(i, j + 1, k + 1)];
          m.addHex8TL(eid++, n, E, NU, 0);
        }
    const tip = [];
    for (let j = 0; j <= ny; j++)
      for (let k = 0; k <= nz; k++) {
        tip.push(nid(nx, j, k));
        m.fixNode(nid(0, j, k), [0, 1, 2]);
      }
    for (const n of tip) m.addLoad(n, 2, -1e5 / tip.length);
    return m;
  })();
  const rtl = tl.solveNonlinear(3, 30, 1e-8);
  const hTL = fnv64(rtl.displacements);

  // (c) shell4 简支方板（面压）
  const sh = (() => {
    const n = 3, L = 4.0, t = 0.1;
    const nid = (i, j) => 1 + i * (n + 1) + j;
    const m = new FemModel(6);
    for (let i = 0; i <= n; i++)
      for (let j = 0; j <= n; j++)
        m.addNode(nid(i, j), (L * i) / n, (L * j) / n, 0);
    let eid = 1;
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++)
        m.addShell4(eid++, [nid(i, j), nid(i + 1, j), nid(i + 1, j + 1), nid(i, j + 1)],
          E, NU, t, 0, -5e3);
    for (let i = 0; i <= n; i++)
      for (let j = 0; j <= n; j++)
        if (i === 0 || j === 0 || i === n || j === n) m.fixNode(nid(i, j), [2]);
    return m;
  })();
  const hShell = fnv64(sh.solveStatic().displacements);

  // (d) plate4 纯板（面压）
  const pl = (() => {
    const m = new FemModel(6);
    for (let i = 0; i < 8; i++) m.addNode(i + 1, CUBE[i][0], CUBE[i][1], CUBE[i][2]);
    m.addPlate4(1, [1, 2, 3, 4], E, NU, 0.1, 0, -1e4);
    for (let n = 1; n <= 4; n++) m.fixNode(n, [2, 3, 4]);
    return m;
  })();
  const hPlate = fnv64(pl.solveStatic().displacements);

  // 冻结值 = 本交付的 wasm 构建（同一起点：hex8 / hex8_tl / shell4 / plate4 的既有
  // 模型，不经过任何 hex8_j2 代码路径）。
  //
  // **基线核对**：同一脚本在同一批模型上、对 `2bcfd0f` 的 wasm 构建
  // （`wasm-pack build ... --target nodejs --release --no-opt`）实测得到**完全相同**
  // 的 4 个哈希；内核级 FNV 位模式核对在 `tests/solid_p52b.rs`
  // （对 2bcfd0f 独立检出测得）。因此这 4 个值同时是"P5.2b 未改动旧模型"的探针。
  const REF = {
    hex8: "0x488deb8e09490bac",
    hex8_tl: "0x7a75880192f65b88",
    shell4: "0x0f987b7f61cca093",
    plate4: "0xc86ec345c0ee8125",
  };
  const got = { hex8: hHex8, hex8_tl: hTL, shell4: hShell, plate4: hPlate };
  for (const k of Object.keys(REF)) {
    ok(`旧模型位模式 ${k}`, got[k] === REF[k], `${got[k]} vs ${REF[k]}`);
    if (got[k] !== REF[k] && REF[k] === "0x0000000000000000") {
      console.log(`    （首次运行参考值：${got[k]}）`);
    }
  }
}

console.log(failures === 0 ? "\nALL PASS" : `\n${failures} FAILURE(S)`);
process.exit(failures === 0 ? 0 : 1);

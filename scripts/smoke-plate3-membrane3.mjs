// P4.2b 三角板 / 三角膜 wasm 冒烟测试（nodejs target）。
//
//   cd crates/fem-wasm
//   wasm-pack build --target nodejs --release --no-opt --out-dir pkg --out-name femrs
//   node scripts/smoke-plate3-membrane3.mjs
//
// 断言：
//   1. addPlate3 简支方板中心挠度 vs 0.00406·qL⁴/D（8%）；
//      autoConstrained 长度 = 3×(n+1)²，轴对齐模型 autoLocalAxes 为空；
//   2. 倾斜面（法向 (1,1,1)/√3）三角板：中心**法向**挠度与水平参照一致（1e-9），
//      autoLocalAxisNodes = 全部结点、autoLocalAxes = 9/结点；一阶频率 vs 水平（1e-8）；
//   3. 倾斜三角膜：逐结点物理位移 = Rᵀ·水平参照（1e-9），autoConstrained = 4×结点数；
//   4. 温度：plate3 梯度自由曲率 tip 挠度 ≈ −κ0L²/2（5%）；membrane3 均匀升温
//      全约束位移为 0；非法分量（板均匀升温 / 膜梯度）→ INVALID_MODEL；
//   5. 共旋三角板（addPlate3Corotational）：solveNonlinear 收敛，大挠度 vs 线性
//      显著不同（>2%）；倾斜与水平参照局部法向挠度一致（1e-7）；
//   6. 共旋三角膜（addMembrane3Corotational）：面内 2% 拉伸 σ = E·ε（2%）；
//   7. 门禁：线性 plate3 非线性 → NOT_IMPLEMENTED；共旋三角板模态 → 点名共旋；
//      共旋版温度 → NOT_IMPLEMENTED；
//   8. **旧模型逐位不变探针**：shell3 / plate4 / membrane4 / 倾斜自动基的
//      位移/反力/自动约束/频率/特征值 IEEE-754 位模式哈希，等于基线 `3ef019d`
//      的 wasm 包实测值（`BASELINE_BITS`）。用 `--legacy-only` 只跑本节
//      （该模式只调用 3ef019d 已有的 JS API，可在基线包上直接复现）。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;
function check(name, actual, expected, tol) {
  const denom = Math.max(1, Math.abs(expected));
  const ok = Math.abs(actual - expected) <= tol * denom;
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);
  console.log(
    `${ok ? "ok  " : "FAIL"} ${name}: 实际 ${actual.toExponential(6)} 期望 ${expected.toExponential(6)} (相对 ${rel.toExponential(2)})`
  );
  if (!ok) failures++;
}
function checkTrue(ok, what, detail = "") {
  console.log(`${ok ? "ok  " : "FAIL"} ${what}${detail ? ": " + detail : ""}`);
  if (!ok) failures++;
}
function checkCode(fn, code, what) {
  try {
    fn();
    checkTrue(false, what, `没有抛错，期望 [${code}]`);
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    checkTrue(msg.includes(`[${code}]`), what, msg);
  }
}
function checkEq(name, actual, expected) {
  const ok = String(actual) === String(expected);
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: 实际 ${actual} 期望 ${expected}`);
  if (!ok) failures++;
}

// FNV-1a 32-bit over the raw IEEE-754 bytes of every double.
const hashBits = (arr) => {
  const buf = new ArrayBuffer(8);
  const dv = new DataView(buf);
  let h = 0x811c9dc5 >>> 0;
  for (const x of arr) {
    dv.setFloat64(0, x, true);
    for (let b = 0; b < 8; b++) {
      h ^= dv.getUint8(b);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
  }
  return ("00000000" + h.toString(16)).slice(-8);
};

const E = 200e9;
const nu = 0.3;

/** SAP2000 局部轴旋转矩阵（行 = u, v, w）：法向 w = (1,1,1)/√3。 */
function inclinedBasis() {
  const s = 1 / Math.sqrt(3);
  const e3 = [s, s, s];
  const z = [0, 0, 1];
  const d = z[0] * e3[0] + z[1] * e3[1] + z[2] * e3[2];
  let e2 = [z[0] - d * e3[0], z[1] - d * e3[1], z[2] - d * e3[2]];
  const l = Math.hypot(...e2);
  e2 = e2.map((v) => v / l);
  const e1 = [
    e2[1] * e3[2] - e2[2] * e3[1],
    e2[2] * e3[0] - e2[0] * e3[2],
    e2[0] * e3[1] - e2[1] * e3[0],
  ];
  return [...e1, ...e2, ...e3];
}

/** 三角网格方板/方膜（每格 2 个三角形，CST/DKT 通用）。 */
function buildTriSquare(n, L, t, opts = {}) {
  const m = new FemModel(6);
  const rot = opts.rot || null;
  const embed = rot
    ? (x, y) => [
        rot[0] * x + rot[3] * y,
        rot[1] * x + rot[4] * y,
        rot[2] * x + rot[5] * y,
      ]
    : (x, y) => [x, y, 0];
  const id = (i, j) => j * (n + 1) + i + 1;
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      const p = embed((i * L) / n, (j * L) / n);
      m.addNode(id(i, j), p[0], p[1], p[2]);
    }
  }
  let eid = 0;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      const n1 = id(i, j);
      const n2 = id(i + 1, j);
      const n3 = id(i + 1, j + 1);
      const n4 = id(i, j + 1);
      for (const nodes of [
        [n1, n2, n3],
        [n1, n3, n4],
      ]) {
        eid++;
        if (opts.membrane) {
          if (opts.corot) {
            m.addMembrane3Corotational(eid, nodes, E, nu, t, opts.density || 0);
          } else {
            m.addMembrane3(eid, nodes, E, nu, t, opts.density || 0);
          }
          if (opts.membraneQ) m.setShellMembraneLoad(eid, opts.membraneQ[0], opts.membraneQ[1]);
        } else if (opts.corot) {
          m.addPlate3Corotational(eid, nodes, E, nu, t, opts.density || 0, opts.pressure ?? null);
        } else {
          m.addPlate3(eid, nodes, E, nu, t, opts.density || 0, opts.pressure ?? null);
        }
      }
    }
  }
  return { m, id, n };
}

function fixNormalEdges(m, n, id) {
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      if (i === 0 || j === 0 || i === n || j === n) m.fixNode(id(i, j), [2]);
    }
  }
}

/** 全局位移在旋转矩阵行（局部轴）下的分量。 */
function localDisp(r, node, rot) {
  const base = (node - 1) * 6;
  const u = [r.displacements[base], r.displacements[base + 1], r.displacements[base + 2]];
  return [
    u[0] * rot[0] + u[1] * rot[1] + u[2] * rot[2],
    u[0] * rot[3] + u[1] * rot[4] + u[2] * rot[5],
    u[0] * rot[6] + u[1] * rot[7] + u[2] * rot[8],
  ];
}

// ======================================================================
// 8. 旧模型逐位探针（含 --legacy-only 快速路径）
// ======================================================================
function legacyProbe() {
  const BASELINE_BITS = {
    shell3_u: "b95618e3",
    shell3_r: "1abefd6c",
    plate4_u: "882ba4ed",
    plate4_r: "16430ad0",
    membrane4_u: "28ff77bd",
    membrane4_r: "f4d723ed",
    inclined_plate4_u: "9683c05f",
    inclined_plate4_auto: "4cd0133f",
    inclined_plate4_modal_f: "b4cf8434",
    inclined_plate4_modal_e: "759babef",
  };
  const actual = {};
  // ---- shell3：4×4 三角网格简支方板 + 一致节点力 ----
  {
    const n = 4;
    const L = 10;
    const t = 0.2;
    const q = 1000;
    const m = new FemModel(6);
    const id = (i, j) => j * (n + 1) + i + 1;
    for (let j = 0; j <= n; j++)
      for (let i = 0; i <= n; i++) m.addNode(id(i, j), (i * L) / n, (j * L) / n, 0);
    let eid = 0;
    const cell = 0.5 * (L / n) * (L / n);
    for (let j = 0; j < n; j++) {
      for (let i = 0; i < n; i++) {
        const n1 = id(i, j);
        const n2 = id(i + 1, j);
        const n3 = id(i + 1, j + 1);
        const n4 = id(i, j + 1);
        eid++;
        m.addShell3(eid, [n1, n2, n3], E, nu, t, 0.0, null);
        eid++;
        m.addShell3(eid, [n1, n3, n4], E, nu, t, 0.0, null);
        for (const nd of [n1, n2, n3]) m.addLoad(nd, 2, (-q * cell) / 3);
        for (const nd of [n1, n3, n4]) m.addLoad(nd, 2, (-q * cell) / 3);
      }
    }
    for (let j = 0; j <= n; j++)
      for (let i = 0; i <= n; i++)
        if (i === 0 || j === 0 || i === n || j === n) m.fixNode(id(i, j), [2]);
    m.fixNode(id(0, 0), [0, 1]);
    m.fixNode(id(n, 0), [1]);
    const r = m.solveStatic();
    actual.shell3_u = hashBits(r.displacements);
    actual.shell3_r = hashBits(r.reactions);
  }
  // ---- plate4：3×3 简支方板 + 面压 ----
  {
    const n = 3;
    const L = 10;
    const t = 0.2;
    const m = new FemModel(6);
    const id = (i, j) => j * (n + 1) + i + 1;
    for (let j = 0; j <= n; j++)
      for (let i = 0; i <= n; i++) m.addNode(id(i, j), (i * L) / n, (j * L) / n, 0);
    let eid = 0;
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) {
        eid++;
        m.addPlate4(
          eid,
          [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
          E,
          nu,
          t,
          0,
          -1000
        );
      }
    fixNormalEdges(m, n, id);
    const r = m.solveStatic();
    actual.plate4_u = hashBits(r.displacements);
    actual.plate4_r = hashBits(r.reactions);
  }
  // ---- membrane4：3×3 纯膜 + 面内牵引 ----
  {
    const n = 3;
    const L = 10;
    const t = 0.1;
    const m = new FemModel(6);
    const id = (i, j) => j * (n + 1) + i + 1;
    for (let j = 0; j <= n; j++)
      for (let i = 0; i <= n; i++) m.addNode(id(i, j), (i * L) / n, (j * L) / n, 0);
    let eid = 0;
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) {
        eid++;
        m.addMembrane4(
          eid,
          [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
          E,
          nu,
          t,
          0
        );
        m.setShellMembraneLoad(eid, 1000, 300);
      }
    for (let j = 0; j <= n; j++) m.fixNode(id(0, j), [0, 1]);
    const r = m.solveStatic();
    actual.membrane4_u = hashBits(r.displacements);
    actual.membrane4_r = hashBits(r.reactions);
  }
  // ---- 倾斜 plate4（自动结点局部基）：静力 + 模态 ----
  {
    const n = 2;
    const L = 10;
    const t = 0.2;
    const rot = inclinedBasis();
    const m = new FemModel(6);
    const id = (i, j) => j * (n + 1) + i + 1;
    const embed = (x, y) => [
      rot[0] * x + rot[3] * y,
      rot[1] * x + rot[4] * y,
      rot[2] * x + rot[5] * y,
    ];
    for (let j = 0; j <= n; j++)
      for (let i = 0; i <= n; i++) {
        const p = embed((i * L) / n, (j * L) / n);
        m.addNode(id(i, j), p[0], p[1], p[2]);
      }
    let eid = 0;
    for (let j = 0; j < n; j++)
      for (let i = 0; i < n; i++) {
        eid++;
        m.addPlate4(
          eid,
          [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
          E,
          nu,
          t,
          7850,
          -1000
        );
      }
    fixNormalEdges(m, n, id);
    const r = m.solveStatic();
    actual.inclined_plate4_u = hashBits(r.displacements);
    const auto = [r.autoConstrained.length, ...r.autoLocalAxisNodes, ...r.autoLocalAxes];
    actual.inclined_plate4_auto = hashBits(auto);
    const mr = m.solveModal(4);
    actual.inclined_plate4_modal_f = hashBits(mr.frequencies);
    actual.inclined_plate4_modal_e = hashBits(mr.eigenvalues);
  }

  const legacyOnly = process.argv.includes("--legacy-only");
  if (legacyOnly) {
    console.log(JSON.stringify(actual, null, 2));
  }
  for (const k of Object.keys(BASELINE_BITS)) {
    checkEq(`旧模型逐位探针 ${k}`, actual[k], BASELINE_BITS[k]);
  }
}

if (process.argv.includes("--legacy-only")) {
  legacyProbe();
  console.log(`\n旧模型逐位探针：${failures === 0 ? "全部通过" : `${failures} 条失败`}`);
  process.exit(failures === 0 ? 0 : 1);
}

// ======================================================================
// 1. 三角板简支方板 + 自动约束
// ======================================================================
{
  const n = 8;
  const L = 10;
  const t = 0.2;
  const q = 1000;
  const { m, id } = buildTriSquare(n, L, t, { pressure: -q });
  fixNormalEdges(m, n, id);
  const r = m.solveStatic();
  const center = (id(n / 2, n / 2) - 1) * 6 + 2;
  const D = (E * t * t * t) / (12 * (1 - nu * nu));
  const expect = (-0.00406 * q * Math.pow(L, 4)) / D;
  check("plate3 简支方板中心挠度 vs 0.00406qL⁴/D", r.displacements[center], expect, 0.08);
  const want = 3 * (n + 1) * (n + 1);
  checkEq("plate3 autoConstrained 数量 = 3×(n+1)²", r.autoConstrained.length, want);
  checkEq("轴对齐 plate3 autoLocalAxisNodes 为空", r.autoLocalAxisNodes.length, 0);
  let zeroU = true;
  for (const d of r.autoConstrained) if (r.displacements[d] !== 0) zeroU = false;
  checkTrue(zeroU, "plate3 自动约束自由度位移严格 0");
}

// ======================================================================
// 2/3. 倾斜三角板 + 倾斜三角膜（自动基）
// ======================================================================
const rot = inclinedBasis();
{
  const n = 4;
  const L = 10;
  const t = 0.2;
  const q = 1000;
  const flat = buildTriSquare(n, L, t, { pressure: -q });
  fixNormalEdges(flat.m, n, flat.id);
  const rf = flat.m.solveStatic();
  const inc = buildTriSquare(n, L, t, { pressure: -q, rot });
  fixNormalEdges(inc.m, n, inc.id);
  const ri = inc.m.solveStatic();
  const wf = rf.displacements[(flat.id(n / 2, n / 2) - 1) * 6 + 2];
  const wi = localDisp(ri, inc.id(n / 2, n / 2), rot)[2];
  check("倾斜 plate3 中心法向挠度 vs 水平参照", wi, wf, 1e-9);
  const nNodes = (n + 1) * (n + 1);
  checkEq("倾斜 plate3 autoLocalAxisNodes = 全部结点", ri.autoLocalAxisNodes.length, nNodes);
  checkEq("倾斜 plate3 autoLocalAxes = 9/结点", ri.autoLocalAxes.length, 9 * nNodes);
  checkEq("倾斜 plate3 autoConstrained = 3×结点", ri.autoConstrained.length, 3 * nNodes);
  // 模态
  const mf = buildTriSquare(n, L, t, { density: 7850 });
  fixNormalEdges(mf.m, n, mf.id);
  const mi = buildTriSquare(n, L, t, { density: 7850, rot });
  fixNormalEdges(mi.m, n, mi.id);
  const f1 = mf.m.solveModal(1).frequencies[0];
  const i1 = mi.m.solveModal(1).frequencies[0];
  check("倾斜 plate3 一阶频率 vs 水平参照", i1, f1, 1e-8);

  // 倾斜膜：逐结点局部面内位移 = 水平参照全局 u/v
  const memF = buildTriSquare(n, L, 0.1, { membrane: true, membraneQ: [1000, 200] });
  for (let j = 0; j <= n; j++) memF.m.fixNode(memF.id(0, j), [0, 1]);
  const rmemF = memF.m.solveStatic();
  const memI = buildTriSquare(n, L, 0.1, { membrane: true, membraneQ: [1000, 200], rot });
  for (let j = 0; j <= n; j++) memI.m.fixNode(memI.id(0, j), [0, 1]);
  const rmemI = memI.m.solveStatic();
  let worst = 0;
  let scale = 0;
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      const ul = localDisp(rmemI, memI.id(i, j), rot);
      const baseF = (memF.id(i, j) - 1) * 6;
      for (let k = 0; k < 2; k++) {
        worst = Math.max(worst, Math.abs(ul[k] - rmemF.displacements[baseF + k]));
        scale = Math.max(scale, Math.abs(rmemF.displacements[baseF + k]));
      }
    }
  }
  checkTrue(
    worst <= 1e-9 * Math.max(scale, 1e-300),
    "倾斜 membrane3 逐结点位移 = Rᵀ·水平参照",
    `max|Δ| = ${worst.toExponential(3)}（scale ${scale.toExponential(3)}）`
  );
  checkEq(
    "倾斜 membrane3 autoConstrained = 4×结点",
    rmemI.autoConstrained.length,
    4 * nNodes
  );
}

// ======================================================================
// 4. 温度
// ======================================================================
{
  // plate3 温度梯度：悬臂条自由曲率 tip 挠度 ≈ −κ0L²/2
  const nx = 8;
  const L = 10;
  const t = 0.05;
  const b = 0.5;
  const alpha = 1.2e-5;
  const dtg = 40;
  const m = new FemModel(6);
  const id = (i, j) => j * (nx + 1) + i + 1;
  for (let j = 0; j <= 1; j++)
    for (let i = 0; i <= nx; i++) m.addNode(id(i, j), (i * L) / nx, j * b, 0);
  let eid = 0;
  for (let i = 0; i < nx; i++) {
    const n1 = id(i, 0);
    const n2 = id(i + 1, 0);
    const n3 = id(i + 1, 1);
    const n4 = id(i, 1);
    eid++;
    m.addPlate3(eid, [n1, n2, n3], E, nu, t, 0, null);
    m.setElementTemperature(eid, 0, dtg, alpha);
    eid++;
    m.addPlate3(eid, [n1, n3, n4], E, nu, t, 0, null);
    m.setElementTemperature(eid, 0, dtg, alpha);
  }
  for (let j = 0; j <= 1; j++) m.fixNode(id(0, j), [0, 1, 2, 3, 4, 5]);
  const r = m.solveStatic();
  const k0 = (alpha * dtg) / t;
  const expect = (-k0 * L * L) / 2;
  const tip = (r.displacements[(id(nx, 0) - 1) * 6 + 2] + r.displacements[(id(nx, 1) - 1) * 6 + 2]) / 2;
  check("plate3 温度梯度自由曲率 tip 挠度 ≈ −κ0L²/2", tip, expect, 0.05);

  // membrane3 均匀升温全约束：位移为 0，反力非零
  const mm = new FemModel(6);
  mm.addNode(1, 0, 0, 0);
  mm.addNode(2, 2, 0, 0);
  mm.addNode(3, 0, 1, 0);
  mm.addMembrane3(1, [1, 2, 3], E, nu, t, 0);
  mm.setElementTemperature(1, 30, 0, alpha);
  for (let n = 1; n <= 3; n++) mm.fixNode(n, [0, 1, 2, 3, 4, 5]);
  const rm = mm.solveStatic();
  let maxU = 0;
  for (const u of rm.displacements) maxU = Math.max(maxU, Math.abs(u));
  checkTrue(maxU === 0, "membrane3 均匀升温全约束位移为 0", `max|u| = ${maxU}`);
  let maxR = 0;
  for (const v of rm.reactions) maxR = Math.max(maxR, Math.abs(v));
  checkTrue(maxR > 0, "membrane3 均匀升温全约束反力非零", `max|R| = ${maxR.toExponential(3)}`);

  // 非法分量
  const bad = new FemModel(6);
  bad.addNode(1, 0, 0, 0);
  bad.addNode(2, 1, 0, 0);
  bad.addNode(3, 0, 1, 0);
  bad.addMembrane3(1, [1, 2, 3], E, nu, 0.1, 0);
  checkCode(
    () => bad.setElementTemperature(1, 0, 20, alpha),
    "INVALID_MODEL",
    "membrane3 温度梯度 → INVALID_MODEL"
  );
  const badP = new FemModel(6);
  badP.addNode(1, 0, 0, 0);
  badP.addNode(2, 1, 0, 0);
  badP.addNode(3, 0, 1, 0);
  badP.addPlate3(1, [1, 2, 3], E, nu, 0.1, 0, null);
  checkCode(
    () => badP.setElementTemperature(1, 10, 0, alpha),
    "INVALID_MODEL",
    "plate3 均匀升温 → INVALID_MODEL"
  );
}

// ======================================================================
// 5. 共旋三角板：大挠度 + 倾斜一致 + 门禁
// ======================================================================
{
  const nx = 8;
  const L = 10;
  const b = 1.0;
  const t = 0.2;
  const q = 2.0e5;
  const build = (rot) => {
    const m = new FemModel(6);
    const embed = rot
      ? (x, y) => [
          rot[0] * x + rot[3] * y,
          rot[1] * x + rot[4] * y,
          rot[2] * x + rot[5] * y,
        ]
      : (x, y) => [x, y, 0];
    const id = (i, j) => j * (nx + 1) + i + 1;
    for (let j = 0; j <= 1; j++)
      for (let i = 0; i <= nx; i++) {
        const p = embed((i * L) / nx, j * b);
        m.addNode(id(i, j), p[0], p[1], p[2]);
      }
    let eid = 0;
    for (let i = 0; i < nx; i++) {
      const n1 = id(i, 0);
      const n2 = id(i + 1, 0);
      const n3 = id(i + 1, 1);
      const n4 = id(i, 1);
      eid++;
      m.addPlate3Corotational(eid, [n1, n2, n3], E, nu, t, 0, -q);
      eid++;
      m.addPlate3Corotational(eid, [n1, n3, n4], E, nu, t, 0, -q);
    }
    for (let j = 0; j <= 1; j++) m.fixNode(id(0, j), [0, 1, 2, 3, 4, 5]);
    return { m, id };
  };
  const lin = build(null);
  const wLin = lin.m.solveStatic().displacements[(lin.id(nx, 1) - 1) * 6 + 2];
  const co = build(null);
  const nl = co.m.solveNonlinear(4, 50, 1e-8);
  checkTrue(nl.converged, "共旋三角板 solveNonlinear 收敛", `steps=${nl.steps}`);
  const wNl = nl.displacements[(co.id(nx, 1) - 1) * 6 + 2];
  checkTrue(
    Math.abs(wNl - wLin) / Math.abs(wLin) > 0.02,
    "共旋三角板大挠度与线性解显著不同",
    `linear ${wLin.toExponential(4)}, nonlinear ${wNl.toExponential(4)}`
  );

  // 倾斜：局部法向挠度与水平参照一致
  const inc = build(rot);
  const rInc = inc.m.solveNonlinear(4, 50, 1e-8);
  const wInc = localDisp(rInc, inc.id(nx, 1), rot)[2];
  check("倾斜共旋三角板 tip 法向挠度 vs 水平", wInc, wNl, 1e-7);

  // 门禁
  checkCode(() => co.m.solveModal(2), "NOT_IMPLEMENTED", "共旋三角板模态 → NOT_IMPLEMENTED");
  const linPlate = new FemModel(6);
  linPlate.addNode(1, 0, 0, 0);
  linPlate.addNode(2, 1, 0, 0);
  linPlate.addNode(3, 0, 1, 0);
  linPlate.addPlate3(1, [1, 2, 3], E, nu, 0.1, 0, null);
  linPlate.fixNode(1, [0, 1, 2, 3, 4, 5]);
  checkCode(
    () => linPlate.solveNonlinear(2, 20, 1e-8),
    "NOT_IMPLEMENTED",
    "线性 plate3 非线性 → NOT_IMPLEMENTED"
  );
  const corotT = new FemModel(6);
  corotT.addNode(1, 0, 0, 0);
  corotT.addNode(2, 1, 0, 0);
  corotT.addNode(3, 0, 1, 0);
  corotT.addPlate3Corotational(1, [1, 2, 3], E, nu, 0.1, 0, null);
  checkCode(
    () => corotT.setElementTemperature(1, 10, 0, 1.2e-5),
    "NOT_IMPLEMENTED",
    "共旋三角板温度 → NOT_IMPLEMENTED"
  );
}

// ======================================================================
// 6. 共旋三角膜面内拉伸
// ======================================================================
{
  const nx = 8;
  const L = 10;
  const b = 1.0;
  const t = 0.1;
  const stretch = 0.02;
  const m = new FemModel(6);
  const id = (i, j) => j * (nx + 1) + i + 1;
  for (let j = 0; j <= 1; j++)
    for (let i = 0; i <= nx; i++) m.addNode(id(i, j), (i * L) / nx, j * b, 0);
  let eid = 0;
  for (let i = 0; i < nx; i++) {
    const n1 = id(i, 0);
    const n2 = id(i + 1, 0);
    const n3 = id(i + 1, 1);
    const n4 = id(i, 1);
    eid++;
    m.addMembrane3Corotational(eid, [n1, n2, n3], E, nu, t, 0);
    eid++;
    m.addMembrane3Corotational(eid, [n1, n3, n4], E, nu, t, 0);
  }
  for (let j = 0; j <= 1; j++) m.fixNode(id(0, j), [0, 1]);
  for (let j = 0; j <= 1; j++) m.prescribeNode(id(nx, j), 0, stretch * L);
  const r = m.solveNonlinear(5, 50, 1e-8);
  checkTrue(r.converged, "共旋三角膜面内拉伸 solveNonlinear 收敛");
  let fx = 0;
  for (let j = 0; j <= 1; j++) fx += r.reactions[(id(0, j) - 1) * 6];
  const sigma = Math.abs(fx) / (t * b);
  check("共旋三角膜拉伸应力 σ = E·ε", sigma, E * stretch, 2e-2);
}

// ======================================================================
// 8. 旧模型逐位探针
// ======================================================================
legacyProbe();

console.log(`\nP4.2b 三角板/膜冒烟：${failures === 0 ? "全部通过" : `${failures} 条失败`}`);
process.exit(failures === 0 ? 0 : 1);

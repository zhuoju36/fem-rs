// P4.1 / P4.2 纯板 / 纯膜 / 共旋板膜 wasm 冒烟测试（nodejs target）。
//
//   cd crates/fem-wasm
//   wasm-pack build --target nodejs --release --no-opt --out-dir pkg --out-name femrs
//   node scripts/smoke-plate-membrane.mjs
//
// 断言：
//   1. addPlate4 简支方板中心挠度 vs 0.00406·qL⁴/D（6%）；
//   2. 自动约束可查询：solveStatic().autoConstrained 长度 = 3×(n+1)²（u/v/θz），
//      且自动约束自由度位移严格 0、无反力；
//   3. 被抑制自由度上有荷载 → INVALID_MODEL（点名节点/分量）；
//   4. addPlate4 面内牵引 / 纯板均匀升温 / 纯膜温度梯度 → INVALID_MODEL；
//   5. 倾斜面（P4.2）：法向 (1,1,1)/√3 的简支纯板中心**法向**挠度与水平参照
//      一致（1e-9）；autoLocalAxisNodes/autoLocalAxes 给出自动局部基（9/结点）；
//      水平参照模型这两个数组为空；倾斜纯膜面内响应与水平参照一致；
//   6. addMembrane4 面内牵引可解，w/θ 自动约束；
//   7. solveModal().autoConstrained 可查询，一阶频率 vs 解析（3%）；
//      倾斜纯板一阶频率与水平参照一致（1e-8）；
//   8. 共旋纯板（addPlate4Corotational）大挠度：solveNonlinear 收敛、挠度与线性
//      解显著不同（>2%）；
//   9. 共旋纯膜（addMembrane4Corotational）面内拉伸：σ = E·ε（2%）；
//  10. **旧模型逐位不变探针**：轴对齐纯板/纯膜的位移/反力/自动约束/频率的
//      IEEE-754 位模式哈希，必须等于基线 `fa708b0` 的 wasm 包实测值
//      （`BASELINE_BITS`）。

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

const E = 200e9;
const nu = 0.3;
const t = 0.2;
const L = 10.0;
const q = 1000.0;
const n = 10;

const id = (i, j) => j * (n + 1) + i + 1;

function buildPlate(density = 0.0, opts = {}) {
  const m = new FemModel(6);
  const rot = opts.rot; // 行主序 3×3：局部轴在全局中的方向
  const embed = rot
    ? (x, y) => [
        rot[0] * x + rot[3] * y,
        rot[1] * x + rot[4] * y,
        rot[2] * x + rot[5] * y,
      ]
    : (x, y) => [x, y, 0];
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      const p = embed((i * L) / n, (j * L) / n);
      m.addNode(id(i, j), p[0], p[1], p[2]);
    }
  }
  let eid = 0;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      eid++;
      m.addPlate4(
        eid,
        [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
        E,
        nu,
        t,
        density,
        -q // 法向压力，沿局部 −n
      );
    }
  }
  // 简支：四边**法向**平移 = 0（轴对齐水平板 = 全局 Z；倾斜板按自动局部基
  // 解释局部分量 2 = 法向，零约束在基变换下不变）
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      if (i === 0 || j === 0 || i === n || j === n) m.fixNode(id(i, j), [2]);
    }
  }
  return m;
}

function buildMembrane(density = 0.0, rot = null) {
  const m = new FemModel(6);
  const embed = rot
    ? (x, y) => [
        rot[0] * x + rot[3] * y,
        rot[1] * x + rot[4] * y,
        rot[2] * x + rot[5] * y,
      ]
    : (x, y) => [x, y, 0];
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      const p = embed((i * L) / n, (j * L) / n);
      m.addNode(id(i, j), p[0], p[1], p[2]);
    }
  }
  let eid = 0;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      eid++;
      m.addMembrane4(
        eid,
        [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
        E,
        nu,
        0.1,
        density
      );
      m.setShellMembraneLoad(eid, 1000.0, 200.0);
    }
  }
  for (let j = 0; j <= n; j++) m.fixNode(id(0, j), [0, 1]);
  return m;
}

// SAP2000 局部轴旋转矩阵（行 = u, v, w）：法向 w = (1,1,1)/√3，v = normalize(Z - (Z·w)w)，u = v × w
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

/** 把全局位移在自动局部基下分解（返回 [u_local, v_local, w_local]）。 */
function localDisp(r, node, rot) {
  const u = [
    r.displacements[(node - 1) * 6],
    r.displacements[(node - 1) * 6 + 1],
    r.displacements[(node - 1) * 6 + 2],
  ];
  return [
    u[0] * rot[0] + u[1] * rot[1] + u[2] * rot[2],
    u[0] * rot[3] + u[1] * rot[4] + u[2] * rot[5],
    u[0] * rot[6] + u[1] * rot[7] + u[2] * rot[8],
  ];
}

// ---- 1/2. 简支纯板挠度 + 自动约束 ----
{
  const m = buildPlate();
  const r = m.solveStatic();
  const center = (id(n / 2, n / 2) - 1) * 6 + 2;
  const w = r.displacements[center];
  const D = (E * t * t * t) / (12 * (1 - nu * nu));
  const expect = (-0.00406 * q * Math.pow(L, 4)) / D;
  check("简支方板中心挠度", w, expect, 0.06);

  const want = 3 * (n + 1) * (n + 1);
  checkTrue(
    r.autoConstrained.length === want,
    "solveStatic().autoConstrained 数量 = 3×(n+1)²",
    `实际 ${r.autoConstrained.length}, 期望 ${want}`
  );
  let allZero = true;
  let allZeroR = true;
  for (const d of r.autoConstrained) {
    if (r.displacements[d] !== 0) allZero = false;
    if (Math.abs(r.reactions[d]) > 1e-12) allZeroR = false;
  }
  checkTrue(allZero && allZeroR, "自动约束自由度位移=0 且反力=0");
  checkEq("轴对齐模型 autoLocalAxisNodes 为空", r.autoLocalAxisNodes.length, 0);

  // 模态：自动约束同样生效（带密度）
  const mm = buildPlate(7850.0);
  const mr = mm.solveModal(1);
  checkTrue(
    mr.autoConstrained.length === want,
    "solveModal().autoConstrained 数量 = 3×(n+1)²",
    `实际 ${mr.autoConstrained.length}`
  );
  const Dm = (E * t * t * t) / (12 * (1 - nu * nu));
  const omega = Math.PI ** 2 * (1 / (L * L) + 1 / (L * L)) * Math.sqrt(Dm / (7850 * t));
  const f1 = omega / (2 * Math.PI);
  check("纯板一阶频率", mr.frequencies[0], f1, 0.03);
}

// ---- 3. 被抑制自由度上荷载 → INVALID_MODEL ----
{
  const m = buildPlate();
  m.addLoad(id(1, 1), 0, 123.0); // 面内 u
  checkCode(() => m.solveStatic(), "INVALID_MODEL", "纯板 u 上有荷载 → INVALID_MODEL");
}

// ---- 4. 非法荷载 / 温度分量 ----
{
  const m = buildPlate();
  checkCode(
    () => m.setShellMembraneLoad(1, 100.0, 0.0),
    "INVALID_MODEL",
    "addPlate4 + 面内牵引 → INVALID_MODEL"
  );
  checkCode(
    () => m.setElementTemperature(1, 10.0, 0.0, 1.2e-5),
    "INVALID_MODEL",
    "纯板均匀升温 → INVALID_MODEL"
  );

  const mm = new FemModel(6);
  mm.addNode(1, 0, 0, 0);
  mm.addNode(2, 1, 0, 0);
  mm.addNode(3, 1, 1, 0);
  mm.addNode(4, 0, 1, 0);
  mm.addMembrane4(1, [1, 2, 3, 4], E, nu, 0.1, 0.0);
  checkCode(
    () => mm.setElementTemperature(1, 0.0, 10.0, 1.2e-5),
    "INVALID_MODEL",
    "纯膜温度梯度 → INVALID_MODEL"
  );
  checkCode(
    () => mm.setShellMembraneLoad(999, 1.0, 0.0),
    "UNKNOWN_ELEMENT",
    "未知单元 → UNKNOWN_ELEMENT"
  );
}

// ---- 5. 倾斜面（P4.2）：静力 + 自动局部基 + 膜 ----
{
  const rot = inclinedBasis();
  const mh = buildPlate();
  const rh = mh.solveStatic();
  const centerNode = id(n / 2, n / 2);
  const wH = rh.displacements[(centerNode - 1) * 6 + 2];

  const mi = buildPlate(0.0, { rot });
  const ri = mi.solveStatic();
  const wI = localDisp(ri, centerNode, rot)[2];
  check("倾斜纯板中心法向挠度 = 水平参照", wI, wH, 1e-9);
  checkTrue(
    ri.autoLocalAxisNodes.length === (n + 1) * (n + 1),
    "倾斜板每个结点都登记自动局部基",
    `实际 ${ri.autoLocalAxisNodes.length}`
  );
  checkEq("autoLocalAxes 长度 = 9×结点数", ri.autoLocalAxes.length, 9 * (n + 1) * (n + 1));
  const s3 = 1 / Math.sqrt(3);
  let normalOk = true;
  for (let k = 0; k < ri.autoLocalAxisNodes.length; k++) {
    for (let c = 0; c < 3; c++) {
      if (Math.abs(ri.autoLocalAxes[k * 9 + 6 + c] - s3) > 1e-12) normalOk = false;
    }
  }
  checkTrue(normalOk, "自动局部基 e3 = (1,1,1)/√3");
  const li = localDisp(ri, centerNode, rot);
  checkTrue(
    Math.abs(li[0]) < 1e-12 * Math.abs(wH) && Math.abs(li[1]) < 1e-12 * Math.abs(wH),
    "倾斜板中心面内位移 ≈ 0（局部基下自动约束）",
    `u=${li[0]}, v=${li[1]}`
  );

  // 倾斜纯膜面内响应 vs 水平参照（逐结点局部分量）
  const mh2 = buildMembrane();
  const rh2 = mh2.solveStatic();
  const mi2 = buildMembrane(0.0, rot);
  const ri2 = mi2.solveStatic();
  checkEq(
    "倾斜纯膜 autoConstrained = 4×(n+1)²",
    ri2.autoConstrained.length,
    4 * (n + 1) * (n + 1)
  );
  let worst = 0;
  let scale = 0;
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      const node = id(i, j);
      const li2 = localDisp(ri2, node, rot);
      for (let k = 0; k < 2; k++) {
        const ref = rh2.displacements[(node - 1) * 6 + k];
        worst = Math.max(worst, Math.abs(li2[k] - ref));
        scale = Math.max(scale, Math.abs(ref));
      }
    }
  }
  checkTrue(
    worst <= 1e-9 * scale,
    "倾斜纯膜面内位移 = 水平参照（1e-9）",
    `max|Δ|=${worst.toExponential(3)}, scale=${scale.toExponential(3)}`
  );

  // 倾斜纯板模态：一阶频率 = 水平参照
  const mo = buildPlate(7850.0, { rot }).solveModal(2);
  const mho = buildPlate(7850.0).solveModal(2);
  check("倾斜纯板一阶频率 = 水平参照", mo.frequencies[0], mho.frequencies[0], 1e-8);
  checkTrue(mo.autoLocalAxisNodes.length > 0, "模态结果同样导出自动局部基");

  // 用户显式 setNodeAxes 与纯板冲突 → 显式拒绝（不静默覆盖）
  const mc = buildPlate();
  checkCode(
    () => {
      mc.setNodeAxes(1, rot);
      mc.solveStatic();
    },
    "NOT_IMPLEMENTED",
    "纯板 + setNodeAxes → 显式拒绝"
  );
}

// ---- 6. 纯膜面内牵引可解 + w/θ 自动约束 ----
{
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 2, 0, 0);
  m.addNode(3, 2, 1, 0);
  m.addNode(4, 0, 1, 0);
  m.addMembrane4(1, [1, 2, 3, 4], E, nu, 0.1, 0.0);
  m.setShellMembraneLoad(1, 1000.0, 0.0);
  m.fixNode(1, [0, 1]);
  m.fixNode(2, [1]);
  m.fixNode(2, [0]);
  const r = m.solveStatic();
  checkEq("纯膜 autoConstrained = 4×4（w/θx/θy/θz）", r.autoConstrained.length, 16);
  let moved = false;
  for (let i = 0; i < 4; i++) if (Math.abs(r.displacements[6 * i]) > 0) moved = true;
  checkTrue(moved, "纯膜在面内牵引下产生面内位移");
  for (const d of r.autoConstrained) {
    if (r.displacements[d] !== 0) checkTrue(false, "纯膜自动约束位移=0", `dof ${d}`);
  }
}

// ---- 8/9. 共旋纯板大挠度 / 共旋纯膜面内拉伸（P4.2） ----
{
  const nx = 8;
  const b = 1.0;
  const tt = 0.2;
  const Lt = 10.0;
  const quad = (i) => [i + 1, i + 2, nx + 1 + i + 2, nx + 1 + i + 1];
  // 结点按 **id 升序**添加 ⇒ 内部位置 pos = id − 1（结果向量按 pos 索引）。
  const grid = (m) => {
    for (let nid = 1; nid <= 2 * (nx + 1); nid++) {
      const i = (nid - 1) % (nx + 1);
      const j = Math.floor((nid - 1) / (nx + 1));
      m.addNode(nid, (i * Lt) / nx, j * b, 0);
    }
  };
  const buildCorotPlate = () => {
    const m = new FemModel(6);
    grid(m);
    for (let i = 0; i < nx; i++) {
      m.addPlate4Corotational(i + 1, quad(i), E, nu, tt, 0.0, -2.0e5);
    }
    for (let j = 0; j <= 1; j++) m.fixNode(j * (nx + 1) + 1, [0, 1, 2, 3, 4, 5]);
    return m;
  };
  const rl = buildCorotPlate().solveStatic();
  const rn = buildCorotPlate().solveNonlinear(4, 50, 1e-8);
  const tip = nx + 1 + nx + 1; // j=1, i=nx
  const wl = rl.displacements[(tip - 1) * 6 + 2];
  const wn = rn.displacements[(tip - 1) * 6 + 2];
  checkTrue(rn.converged, "共旋纯板大挠度 solveNonlinear 收敛", `steps=${rn.steps}`);
  checkTrue(
    Math.abs(wn - wl) / Math.abs(wl) > 0.02,
    "共旋纯板大挠度与线性解显著不同（>2%）",
    `linear=${wl.toExponential(4)}, nonlinear=${wn.toExponential(4)}`
  );
  checkTrue(Number.isFinite(wn) && wn < 0, "共旋纯板 tip 法向挠度为有限负值");
  checkCode(
    () => buildCorotPlate().solveModal(1),
    "NOT_IMPLEMENTED",
    "共旋纯板模态 → NOT_IMPLEMENTED"
  );

  const buildCorotMembrane = () => {
    const m = new FemModel(6);
    grid(m);
    for (let i = 0; i < nx; i++) {
      m.addMembrane4Corotational(i + 1, quad(i), E, nu, 0.1, 0.0);
    }
    for (let j = 0; j <= 1; j++) m.fixNode(j * (nx + 1) + 1, [0, 1]);
    for (let j = 0; j <= 1; j++) {
      m.prescribeNode(j * (nx + 1) + nx + 1, 0, 0.02 * Lt);
    }
    return m;
  };
  const rm = buildCorotMembrane().solveNonlinear(5, 50, 1e-8);
  checkTrue(rm.converged, "共旋纯膜面内拉伸 solveNonlinear 收敛", `steps=${rm.steps}`);
  let fx = 0;
  for (let j = 0; j <= 1; j++) fx += rm.reactions[(j * (nx + 1) + 1 - 1) * 6];
  const sigma = Math.abs(fx) / (0.1 * b);
  check("共旋纯膜拉伸应力 σ = E·ε", sigma, E * 0.02, 2e-2);
}

// ---- 10. 旧模型逐位不变探针（基线 fa708b0 的 wasm 包实测哈希） ----
{
  const BASELINE_BITS = {
    plate_h_u: "49eb6b68",
    plate_h_r: "8b9e2425",
    plate_h_auto: "e4615c83",
    plate_v_u: "51b6e3f1",
    plate_v_r: "df3e9d79",
    plate_modal_f: "78acd51b",
    plate_modal_l: "c2585148",
    membrane_u: "221a9fe8",
    membrane_r: "17f8a54b",
    membrane_auto: "96804c42",
  };
  // FNV-1a 32-bit over the raw IEEE-754 bytes of every double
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
  const nn = 4;
  const LL = 10;
  const tid = (i, j) => j * (nn + 1) + i + 1;
  const mk = (vertical, density) => {
    const m = new FemModel(6);
    for (let j = 0; j <= nn; j++)
      for (let i = 0; i <= nn; i++) {
        const x = (i * LL) / nn;
        const y = (j * LL) / nn;
        if (vertical) m.addNode(tid(i, j), 0, x, y);
        else m.addNode(tid(i, j), x, y, 0);
      }
    let eid = 0;
    for (let j = 0; j < nn; j++)
      for (let i = 0; i < nn; i++) {
        eid++;
        m.addPlate4(
          eid,
          [tid(i, j), tid(i + 1, j), tid(i + 1, j + 1), tid(i, j + 1)],
          E,
          nu,
          0.2,
          density,
          -1000
        );
      }
    for (let j = 0; j <= nn; j++)
      for (let i = 0; i <= nn; i++)
        if (i === 0 || j === 0 || i === nn || j === nn) {
          m.fixNode(tid(i, j), [vertical ? 0 : 2]);
        }
    return m;
  };
  const rh = mk(false, 0).solveStatic();
  const rv = mk(true, 0).solveStatic();
  const mo = mk(false, 7850).solveModal(4);
  const mm = new FemModel(6);
  for (let j = 0; j <= nn; j++)
    for (let i = 0; i <= nn; i++)
      mm.addNode(tid(i, j), (i * LL) / nn, (j * LL) / nn, 0);
  let eid = 0;
  for (let j = 0; j < nn; j++)
    for (let i = 0; i < nn; i++) {
      eid++;
      mm.addMembrane4(
        eid,
        [tid(i, j), tid(i + 1, j), tid(i + 1, j + 1), tid(i, j + 1)],
        E,
        nu,
        0.1,
        0
      );
    }
  for (let j = 0; j <= nn; j++) mm.fixNode(tid(0, j), [0, 1]);
  for (let e = 1; e <= nn * nn; e++) mm.setShellMembraneLoad(e, 1000, 200);
  const rmem = mm.solveStatic();
  const actual = {
    plate_h_u: hashBits(rh.displacements),
    plate_h_r: hashBits(rh.reactions),
    plate_h_auto: hashBits(rh.autoConstrained),
    plate_v_u: hashBits(rv.displacements),
    plate_v_r: hashBits(rv.reactions),
    plate_modal_f: hashBits(mo.frequencies),
    plate_modal_l: hashBits(mo.eigenvalues),
    membrane_u: hashBits(rmem.displacements),
    membrane_r: hashBits(rmem.reactions),
    membrane_auto: hashBits(rmem.autoConstrained),
  };
  for (const k of Object.keys(BASELINE_BITS)) {
    checkEq(`旧模型逐位探针 ${k}`, actual[k], BASELINE_BITS[k]);
  }
}

if (failures > 0) {
  console.error(`\n${failures} 项断言失败`);
  process.exit(1);
}
console.log("\n全部通过");

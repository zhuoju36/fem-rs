// P4.1 纯板 / 纯膜 wasm 冒烟测试（nodejs target）。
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
//   5. 倾斜面 → INCLINED_SURFACE_NOT_SUPPORTED；
//   6. addMembrane4 面内牵引可解，w/θ 自动约束；
//   7. solveModal().autoConstrained 可查询，一阶频率 vs 解析（3%）。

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

const E = 200e9;
const nu = 0.3;
const t = 0.2;
const L = 10.0;
const q = 1000.0;
const n = 10;

const id = (i, j) => j * (n + 1) + i + 1;
function buildPlate(density = 0.0) {
  const m = new FemModel(6);
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      m.addNode(id(i, j), (i * L) / n, (j * L) / n, 0.0);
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
        -q // 法向压力，向下（−Z）
      );
    }
  }
  // 简支：四边 w = 0；u/v/θz 由内核自动约束
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      if (i === 0 || j === 0 || i === n || j === n) m.fixNode(id(i, j), [2]);
    }
  }
  return m;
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

  // 模态：自动约束同样生效（带密度）
  const mm = buildPlate(7850.0);
  const mr = mm.solveModal(1);
  checkTrue(
    mr.autoConstrained.length === want,
    "solveModal().autoConstrained 数量 = 3×(n+1)²",
    `实际 ${mr.autoConstrained.length}`
  );
  const Dm = (E * t * t * t) / (12 * (1 - nu * nu));
  const omega =
    Math.PI ** 2 * (1 / (L * L) + 1 / (L * L)) * Math.sqrt(Dm / (7850 * t));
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

  // 纯膜 + 温度梯度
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

// ---- 5. 倾斜面显式拒绝 ----
{
  const s = 1 / Math.sqrt(3);
  const nrm = [s, s, s];
  let e1 = [1, -1, 0];
  const l1 = Math.hypot(...e1);
  e1 = e1.map((v) => v / l1);
  const e2 = [
    nrm[1] * e1[2] - nrm[2] * e1[1],
    nrm[2] * e1[0] - nrm[0] * e1[2],
    nrm[0] * e1[1] - nrm[1] * e1[0],
  ];
  const p = (x, y) => [
    e1[0] * x + e2[0] * y,
    e1[1] * x + e2[1] * y,
    e1[2] * x + e2[2] * y,
  ];
  const m = new FemModel(6);
  const cs = [p(0, 0), p(2, 0), p(2, 1), p(0, 1)];
  cs.forEach((c, i) => m.addNode(i + 1, c[0], c[1], c[2]));
  checkCode(
    () => m.addPlate4(1, [1, 2, 3, 4], E, nu, 0.1, 0.0),
    "INCLINED_SURFACE_NOT_SUPPORTED",
    "法向 (1,1,1)/√3 的纯板 → INCLINED_SURFACE_NOT_SUPPORTED"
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
  // 面内刚体转动约束：节点 2 的 u 固定
  m.fixNode(2, [0]);
  const r = m.solveStatic();
  checkTrue(
    r.autoConstrained.length === 16,
    "纯膜 autoConstrained = 4×4（w/θx/θy/θz）",
    `实际 ${r.autoConstrained.length}`
  );
  let moved = false;
  for (let i = 0; i < 4; i++) if (Math.abs(r.displacements[6 * i]) > 0) moved = true;
  checkTrue(moved, "纯膜在面内牵引下产生面内位移");
  for (const d of r.autoConstrained) {
    if (r.displacements[d] !== 0) checkTrue(false, "纯膜自动约束位移=0", `dof ${d}`);
  }
}

if (failures > 0) {
  console.error(`\n${failures} 项断言失败`);
  process.exit(1);
}
console.log("\n全部通过");

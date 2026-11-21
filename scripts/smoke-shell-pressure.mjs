// 壳单元**面荷载（法向均布压力）**的 wasm 冒烟测试。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-shell-pressure.mjs
//
// 断言：
//   1. 四边简支方板均压：中心挠度与 **Navier 级数**（精确解）相对误差 < 2%；
//   2. 反力平衡：Σ R_z = −p·A（p 为带符号压力，这里 p = −q0 < 0 → ΣR = +q0·A）；
//   3. 旧调用兼容：addShell4 只传 6 个参数（不打压力）与显式传 null 结果逐位一致；
//   4. 现场端力：每单元端力长度 24、offsets 形状正确（压力已进入 f_int）。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;

function check(name, actual, expected, tol) {
  const ok = Math.abs(actual - expected) <= tol * Math.max(1, Math.abs(expected));
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-30);
  console.log(
    `${ok ? "ok  " : "FAIL"} ${name}: 实际 ${actual.toExponential(6)} 期望 ${expected.toExponential(6)} (相对误差 ${rel.toExponential(2)})`
  );
  if (!ok) failures++;
}

function checkTrue(ok, what, detail = "") {
  console.log(`${ok ? "ok  " : "FAIL"} ${what}${detail ? ": " + detail : ""}`);
  if (!ok) failures++;
}

// ---- 精确解：四边简支方板中心挠度（Navier 双三角级数） ----
function navierCenterDeflection(q0, l, d, terms = 101) {
  let s = 0;
  for (let m = 1; m < terms; m += 2) {
    for (let n = 1; n < terms; n += 2) {
      const sm = Math.sin((m * Math.PI) / 2);
      const sn = Math.sin((n * Math.PI) / 2);
      s += (sm * sn) / (m * n * (m * m + n * n) ** 2);
    }
  }
  return ((16 * q0 * l ** 4) / (Math.PI ** 6 * d)) * s;
}

// ---- 1/2. 四边简支方板：p = −q0（向下压） ----
{
  const [l, t, q0, E, nu] = [10.0, 0.2, 1000.0, 200e9, 0.3];
  const n = 20; // 20×20 网格
  const m = new FemModel(6);
  const id = (i, j) => j * (n + 1) + i + 1;
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      m.addNode(id(i, j), (i * l) / n, (j * l) / n, 0);
    }
  }
  let eid = 0;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) {
      eid++;
      // 节点顺序 1,2,3,4 逆时针 → 法向 +Z；向下压取 pressure = −q0
      m.addShell4(
        eid,
        [id(i, j), id(i + 1, j), id(i + 1, j + 1), id(i, j + 1)],
        E,
        nu,
        t,
        0.0,
        -q0
      );
    }
  }
  // 四边简支：边节点 w=0（转动自由）
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      if (i === 0 || j === 0 || i === n || j === n) m.fixNode(id(i, j), [2]);
    }
  }
  m.fixNode(id(0, 0), [0, 1]);

  const r = m.solveStatic();
  const u = r.displacements;
  const center = (n / 2) * (n + 1) + n / 2;
  const w = u[center * 6 + 2];

  const d = (E * t ** 3) / (12 * (1 - nu * nu));
  const wExact = navierCenterDeflection(q0, l, d);
  check("简支方板中心挠度 |w| vs Navier 级数", Math.abs(w), wExact, 0.02);
  checkTrue(w < 0, "挠度方向向下（负）", `w = ${w.toExponential(6)}`);

  // 反力平衡：Σ R_z = +q0·A
  const R = r.reactions;
  let sumR = 0;
  for (let j = 0; j <= n; j++) {
    for (let i = 0; i <= n; i++) {
      if (i === 0 || j === 0 || i === n || j === n) sumR += R[(id(i, j) - 1) * 6 + 2];
    }
  }
  check("Σ 反力 R_z = +q0·A", sumR, q0 * l * l, 1e-9);

  // 端力形状：单元数 × 24 分量
  const off = r.elementForceOffsets;
  checkTrue(
    off.length === eid + 1 && off[0] === 0 && off[eid] === r.elementForces.length,
    "端力 offsets 形状",
    `elements=${eid}, offsets=${off.length}, forces=${r.elementForces.length}, width=${off[1] - off[0]}`
  );
  checkTrue(off[1] - off[0] === 24, "壳单元端力宽度 = 24");
}

// ---- 3. 旧调用兼容：省略第 7 个参数 vs 显式 null ----
{
  const [l, t, E, nu] = [2.0, 0.1, 200e9, 0.3];
  const build = (args7) => {
    const m = new FemModel(6);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, l, 0, 0);
    m.addNode(3, l, 1, 0);
    m.addNode(4, 0, 1, 0);
    if (args7) {
      m.addShell4(1, [1, 2, 3, 4], E, nu, t, 0.0, null);
    } else {
      // 6 参数旧写法：第 7 个参数为 undefined → Option<f64> = None
      m.addShell4(1, [1, 2, 3, 4], E, nu, t, 0.0);
    }
    m.fixNode(1, [0, 1, 2, 3, 4, 5]);
    m.fixNode(4, [0, 1, 2, 3, 4, 5]);
    m.addLoad(2, 2, -1000.0);
    return m.solveStatic().displacements;
  };
  const a = build(false);
  const b = build(true);
  let maxDiff = 0;
  for (let i = 0; i < a.length; i++) maxDiff = Math.max(maxDiff, Math.abs(a[i] - b[i]));
  checkTrue(maxDiff === 0, "addShell4 省略压力参数 == 显式 null（逐位一致）", `maxDiff=${maxDiff}`);
  // 无压力且无荷载时位移应为 0
  const m0 = new FemModel(6);
  m0.addNode(1, 0, 0, 0);
  m0.addNode(2, l, 0, 0);
  m0.addNode(3, l, 1, 0);
  m0.addNode(4, 0, 1, 0);
  m0.addShell4(1, [1, 2, 3, 4], E, nu, t, 0.0);
  m0.fixNode(1, [0, 1, 2, 3, 4, 5]);
  m0.fixNode(4, [0, 1, 2, 3, 4, 5]);
  const u0 = m0.solveStatic().displacements;
  checkTrue(
    u0.every((v) => v === 0),
    "无压力/无荷载位移全零（旧行为不变）"
  );
}

if (failures > 0) {
  console.error(`\n${failures} 项断言失败`);
  process.exit(1);
}
console.log("\n全部通过");

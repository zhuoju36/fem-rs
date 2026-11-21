// 共旋单元 + Newton 非线性静力的 **wasm 冒烟测试**（node）。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-nonlinear.mjs
//
// 断言（对应任务书验收 1 / 5，外加端到端一致性）：
//   1. **刚体旋转 90° 零内力**：整根悬臂按旋转后的构形指定位移 → max|f|/EA < 1e-6；
//   2. **载荷步无关性**：10 步与 40 步的最终位移相对差 < 1e-6；
//   3. **30% 大挠度悬臂**：wasm 结果与 Bisshopp–Drucker 椭圆积分解 < 2%
//      （同一算例在 native 侧的实测误差 3.7e-4，说明 wasm 侧没有精度退化）；
//   4. **API 形状**：端力 CSR 三件套自洽、残差历史长度 = 迭代数 + 步数；
//   5. **能力边界显式报错**：端部释放 / udl / density / 有限剪切面积 → NOT_IMPLEMENTED
//      （共旋单元内核不支持这些参数，静默忽略会给出错误结果）。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;

function ok(name, pass, detail = "") {
  console.log(`${pass ? "ok  " : "FAIL"} ${name}${detail ? "：" + detail : ""}`);
  if (!pass) failures++;
}

function checkRel(name, actual, expected, tol) {
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);
  ok(name, rel <= tol, `实际 ${actual.toExponential(9)}，期望 ${expected.toExponential(9)}，相对误差 ${rel.toExponential(2)}`);
}

function throws(name, fn, code = "NOT_IMPLEMENTED") {
  try {
    fn();
    ok(name, false, "没有抛错");
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    ok(name, msg.includes(code), msg.slice(0, 140));
  }
}

// ============================================================================
// Bisshopp–Drucker 精确解（与 native 测试同一套公式）
// ============================================================================
function simpson(f, a, b, tol = 1e-14, depth = 24) {
  const rec = (a, b, fa, fb, fm, whole, tol, depth) => {
    const m = 0.5 * (a + b);
    const lm = 0.5 * (a + m);
    const rm = 0.5 * (m + b);
    const flm = f(lm);
    const frm = f(rm);
    const left = ((m - a) / 6) * (fa + 4 * flm + fm);
    const right = ((b - m) / 6) * (fm + 4 * frm + fb);
    const delta = left + right - whole;
    if (depth === 0 || Math.abs(delta) <= 15 * tol) return left + right + delta / 15;
    return (
      rec(a, m, fa, fm, flm, left, tol * 0.5, depth - 1) +
      rec(m, b, fm, fb, frm, right, tol * 0.5, depth - 1)
    );
  };
  const m = 0.5 * (a + b);
  const fa = f(a);
  const fb = f(b);
  const fm = f(m);
  return rec(a, b, fa, fb, fm, ((b - a) / 6) * (fa + 4 * fm + fb), tol, depth);
}

/** 第一类不完全椭圆积分 F(k,ψ) */
const ellF = (k, psi) =>
  psi <= 0 ? 0 : simpson((t) => 1 / Math.sqrt(Math.max(0, 1 - k * k * Math.sin(t) ** 2)), 0, psi);
/** 第二类不完全椭圆积分 E(k,ψ) */
const ellE = (k, psi) =>
  psi <= 0 ? 0 : simpson((t) => Math.sqrt(Math.max(0, 1 - k * k * Math.sin(t) ** 2)), 0, psi);

/** 由参数 k 给出 (P, δ, x_tip, φ_tip) */
function elasticaFromK(k, ei, l) {
  const sinPhi = 2 * k * k - 1;
  const psi0 = Math.asin(1 / (Math.SQRT2 * k));
  const dm = ellF(k, Math.PI / 2) - ellF(k, psi0);
  const ke = ellE(k, Math.PI / 2);
  const ee = ellE(k, psi0);
  return [
    (ei * dm * dm) / (l * l),
    l - (2 * l * (ke - ee)) / dm,
    (l * Math.sqrt(Math.max(0, 2 * sinPhi))) / dm,
    Math.asin(sinPhi),
  ];
}

/** 给定期望 δ/L 反解得到 (P, δ, x_tip, φ_tip) */
function elasticaForDeflection(ratio, ei, l) {
  let lo = 1 / Math.SQRT2 + 1e-12;
  let hi = 0.999999999;
  for (let i = 0; i < 200; i++) {
    const mid = 0.5 * (lo + hi);
    if (elasticaFromK(mid, ei, l)[1] / l < ratio) lo = mid;
    else hi = mid;
  }
  return elasticaFromK(0.5 * (lo + hi), ei, l);
}

// ============================================================================
// 常量与建模辅助
// ============================================================================
const E = 2.0e11;
const A = 0.01;
const I = 1.0e-4;
const L = 10.0;

/** 悬臂：n 个共旋 3D 梁柱单元、沿 +x、节点 1 固定 */
function corotCantilever(n) {
  const m = new FemModel(6);
  for (let k = 0; k <= n; k++) m.addNode(k + 1, (k * L) / n, 0, 0);
  for (let k = 0; k < n; k++) {
    // addFrame3DCorotational(id, n1, n2, e, a, iy, iz, j, hinge1, hinge2,
    //                        udl_y, udl_z, density, nu, as_y, as_z)
    m.addFrame3DCorotational(k + 1, k + 1, k + 2, E, A, I, I, 1.0e-4, false, false);
  }
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);
  return m;
}

const maxAbs = (arr) => arr.reduce((a, v) => Math.max(a, Math.abs(v)), 0);

// ============================================================================
// 1. 刚体旋转 90°：单元内力 ≈ 0
// ============================================================================
{
  const n = 4;
  const m = corotCantilever(n);
  const th = Math.PI / 2;
  const [c, s] = [Math.cos(th), Math.sin(th)];
  for (let k = 0; k <= n; k++) {
    const x0 = (k * L) / n;
    m.prescribeNode(k + 1, 0, c * x0 - x0); // ux
    m.prescribeNode(k + 1, 1, s * x0); // uy
    m.prescribeNode(k + 1, 2, 0.0); // uz
    m.prescribeNode(k + 1, 3, 0.0); // θx
    m.prescribeNode(k + 1, 4, 0.0); // θy
    m.prescribeNode(k + 1, 5, th); // θz
  }
  const r = m.solveNonlinear(1, 50, 1e-10);
  const fmax = maxAbs(Array.from(r.elementForces));
  ok(
    "1. 刚体旋转 90° 零内力",
    r.converged && fmax / (E * A) < 1e-6,
    `max|f| = ${fmax.toExponential(3)} N（相对 EA = ${(fmax / (E * A)).toExponential(2)}，限 1e-6）`
  );
  checkRel("   端部位移 = L", r.displacements[(n * 6) + 1], L, 1e-12);

  // ---- 4. API 形状 ----
  const ids = Array.from(r.elementIds);
  const off = Array.from(r.elementForceOffsets);
  const vals = Array.from(r.elementForces);
  const shapeOk =
    ids.length === n &&
    off.length === n + 1 &&
    off[0] === 0 &&
    off[n] === vals.length &&
    ids.every((_, i) => off[i + 1] - off[i] === 12); // 每单元 6 自由度/节点 × 2
  ok("4. 端力 CSR 三件套自洽", shapeOk, `ids=${ids.length}，offsets=${off.length}，values=${vals.length}`);

  const roff = Array.from(r.residualOffsets);
  const rhist = Array.from(r.residualHistory);
  // 本算例全部自由度都被指定（nf=0）⇒ 不做 Newton ⇒ 残差历史为空，
  // offsets 只含首元素 0（这是"给定构形求内力"分支的约定，见 wasm 文档）
  ok(
    "4. 残差历史 CSR 自洽（nf=0 ⇒ 空历史）",
    r.iterations === 0
      ? roff.length === 1 && roff[0] === 0 && rhist.length === 0
      : roff.length === r.steps + 1 && roff[r.steps] === rhist.length,
    `steps=${r.steps}，offsets=${roff.length}，history=${rhist.length}，迭代=${r.iterations}`
  );
  ok(
    "4. 每步迭代数长度 = 步数",
    r.stepIterations.length === r.steps,
    `steps=${r.steps}，stepIterations=${Array.from(r.stepIterations)}`
  );
  ok("4. 载荷因子 = 1", Math.abs(r.loadFactor - 1) < 1e-12, `${r.loadFactor}`);
  // nf = 0（全指定构形）没有切线系统可诊断 ⇒ 诊断数组为空、无失稳标记
  ok(
    "4. nf=0 稳定性诊断为空",
    r.negativePivots.length === 0 &&
      r.instabilityDetected === false &&
      r.snapThroughSuspected === false &&
      r.warning === undefined,
    `negativePivots=${Array.from(r.negativePivots)}，instability=${r.instabilityDetected}，snap=${r.snapThroughSuspected}`
  );
}

// ============================================================================
// 2. 载荷步无关性（δ/L = 10%）
// ============================================================================
{
  const [p] = elasticaForDeflection(0.1, E * I, L);
  const n = 6;
  const m = corotCantilever(n);
  m.addLoad(n + 1, 2, -p);
  const r10 = m.solveNonlinear(10, 50, 1e-12);
  const r40 = m.solveNonlinear(40, 50, 1e-12);
  const u10 = Array.from(r10.displacements);
  const u40 = Array.from(r40.displacements);
  const scale = Math.max(maxAbs(u10), 1e-30);
  const diff = u10.reduce((a, v, i) => Math.max(a, Math.abs(v - u40[i])), 0);
  console.log(
    `     10 步：迭代 ${Array.from(r10.stepIterations)}；40 步：迭代 ${Array.from(r40.stepIterations)}`
  );
  ok(
    "2. 载荷步无关性（10 步 vs 40 步）",
    diff / scale < 1e-6,
    `最大位移差 ${diff.toExponential(3)}（量级 ${scale.toExponential(3)}，相对 ${(diff / scale).toExponential(2)}，限 1e-6）`
  );
  const factorOk = (v) => Math.abs(v - 1) < 1e-12;
  ok(
    "2. 两个解都收敛且载荷因子 = 1",
    r10.converged && r40.converged && factorOk(r10.loadFactor) && factorOk(r40.loadFactor),
    `converged=${r10.converged}/${r40.converged}，λ=${r10.loadFactor}/${r40.loadFactor}`
  );
}

// ============================================================================
// 3. 30% 大挠度悬臂 vs Bisshopp–Drucker
// ============================================================================
{
  const [p, dRef, xRef, phiRef] = elasticaForDeflection(0.3, E * I, L);
  const n = 10;
  const m = corotCantilever(n);
  m.addLoad(n + 1, 2, -p);
  const t0 = Date.now();
  const r = m.solveNonlinear(10, 50, 1e-12);
  const ms = Date.now() - t0;
  const base = n * 6; // 端部节点（0 基位置 n）
  const uz = Math.abs(r.displacements[base + 2]);
  const ux = r.displacements[base];
  const thy = r.displacements[base + 4];
  const relW = Math.abs(uz - dRef) / dRef;
  const relX = Math.abs(ux - (xRef - L)) / Math.abs(xRef - L);
  const relR = Math.abs(Math.abs(thy) - phiRef) / phiRef;
  console.log(
    `     P = ${p.toExponential(6)} N，δ = ${uz.toFixed(6)} m（精确解 ${dRef.toFixed(6)}），` +
      `u_x = ${ux.toFixed(6)} m（精确解 ${(xRef - L).toFixed(6)}），θ_y = ${Math.abs(thy).toFixed(5)} rad，` +
      `迭代 ${Array.from(r.stepIterations).reduce((a, b) => a + b, 0)} 次，${ms} ms`
  );
  ok("3. 30% 挠度 vs Bisshopp–Drucker", relW < 2e-2, `相对误差 ${relW.toExponential(2)}，限 2e-2`);
  ok("3. 端部水平内缩（不可伸长弯曲）", relX < 2e-2, `相对误差 ${relX.toExponential(2)}`);
  ok("3. 端部转角", relR < 2e-2, `相对误差 ${relR.toExponential(2)}`);
  ok(
    "3. 收敛且载荷因子 = 1",
    r.converged && Math.abs(r.loadFactor - 1) < 1e-12,
    `steps=${r.steps}，λ=${r.loadFactor}`
  );
}

// ============================================================================
// 5. 能力边界：不支持的能力必须显式报错
// ============================================================================
{
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  const call = (...tail) =>
    m.addFrame3DCorotational(1, 1, 2, E, A, I, I, 1e-4, false, false, ...tail);
  throws("5. 端部释放（hinge1）显式拒绝", () => m.addFrame3DCorotational(1, 1, 2, E, A, I, I, 1e-4, true, false));
  throws("5. udl_y 显式拒绝", () => call(1000, undefined));
  throws("5. udl_z 显式拒绝", () => call(undefined, -1000));
  throws("5. density 显式拒绝", () => call(undefined, undefined, 7850));
  throws("5. 有限剪切面积 as_y 显式拒绝", () => call(undefined, undefined, undefined, 0.3, 1e-3));
  // 省略 / Infinity 都要能通过（Infinity = Euler–Bernoulli，与共旋局部刚度等价）
  try {
    call(undefined, undefined, undefined, undefined, Infinity, Infinity);
    ok("5. as_y/as_z = Infinity（Euler–Bernoulli）可用", true);
  } catch (e) {
    ok("5. as_y/as_z = Infinity（Euler–Bernoulli）可用", false, String(e));
  }
  throws(
    "5. 共旋桁架 density 显式拒绝",
    () => m.addTrussCorotational(2, 1, 2, E, A, 7850)
  );
  // 正常桁架可加
  try {
    m.addTrussCorotational(3, 1, 2, E, A);
    ok("5. 共旋桁架（无 density）可用", true);
  } catch (e) {
    ok("5. 共旋桁架（无 density）可用", false, String(e));
  }
}

// ============================================================================
// 6. 线性入口未受影响（同一个模型走 solveStatic）
// ============================================================================
{
  const m = new FemModel(3);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame2D(1, 1, 2, E, A, I, false, false);
  m.fixNode(1, [0, 1, 2]);
  m.addLoad(2, 1, -1000);
  const r = m.solveStatic();
  const expect = (-1000 * L ** 3) / (3 * E * I);
  checkRel("6. 线性悬臂（solveStatic）未受影响", r.displacements[4], expect, 1e-10);
}

// ============================================================================
// 7. 稳定性诊断字段（wasm 暴露）
// ============================================================================
{
  const [p] = elasticaForDeflection(0.3, E * I, L);
  const n = 10;
  const m = corotCantilever(n);
  m.addLoad(n + 1, 2, -p);
  const r = m.solveNonlinear(10, 50, 1e-12);
  const piv = Array.from(r.negativePivots);
  ok(
    "7. negativePivots 是 Uint32Array 且长度 = 步数",
    r.negativePivots instanceof Uint32Array && piv.length === r.steps,
    `length=${piv.length}，steps=${r.steps}`
  );
  ok(
    "7. 单调稳定路径负主元全 0",
    piv.every((v) => v === 0),
    `negativePivots=${piv}`
  );
  ok(
    "7. 未误报失稳 / 跳支",
    r.instabilityDetected === false && r.snapThroughSuspected === false,
    `instability=${r.instabilityDetected}，snap=${r.snapThroughSuspected}`
  );
  ok(
    "7. 稳定结果无 warning（undefined）",
    r.warning === undefined,
    `warning=${r.warning}`
  );
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
process.exit(failures === 0 ? 0 : 1);

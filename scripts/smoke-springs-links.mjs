// 弹簧支座 / 指定位移 / 线性 Link 的 wasm 冒烟测试（Node）。
//
// 构建：
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
// 运行：
//   node scripts/smoke-springs-links.mjs
//
// 断言（全部为解析解）：
//   1. 悬臂梁 + 端部竖向弹簧：u = P/(k + 3EI/L³)，弹簧力 = k·u，支反力 = −k·u；
//   2. 轴向杆强制位移 δ：两端反力 = ∓EAδ/L；
//   3. Link(k3) ↔ 节点弹簧：位移/端力/支反力一致；
//   4. Link(k6) 扭转：T = kθ·Δθ，端力矩等值反号；
//   5. 错误路径：负刚度、约束+弹簧冲突显式抛 INVALID_MODEL。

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

function expectError(name, fn, code) {
  try {
    fn();
    console.log(`FAIL ${name}: 应抛 ${code}，实际没有抛错`);
    failures++;
  } catch (e) {
    const ok = String(e.message ?? e).includes(code);
    console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${String(e.message ?? e).slice(0, 90)}`);
    if (!ok) failures++;
  }
}

// ---- 1. 悬臂梁 + 端部竖向弹簧：串联刚度 P/(k + 3EI/L³) ----
{
  const [E, A, I, L, P, k] = [200e9, 0.01, 1e-3, 5.0, 1000.0, 1e7];
  const m = new FemModel(3); // 2D 框架：u, v, θz
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame2D(1, 1, 2, E, A, I, false, false, null, null);
  m.fixNode(1, [0, 1, 2]);
  m.addSpring(2, 1, k);
  m.addLoad(2, 1, -P);
  const r = m.solveStatic();

  const expected = -P / (k + (3 * E * I) / L ** 3);
  check("端部竖向位移 u = P/(k+3EI/L³)", r.displacements[4], expected, 1e-10);
  check("弹簧力 k·u（结构→地面）", r.springForces[4], k * expected, 1e-12);
  check("弹簧支座反力 −k·u（地面→结构）", r.reactions[4], -k * expected, 1e-12);
  check("根部+弹簧竖向反力 = P", r.reactions[1] + r.reactions[4], P, 1e-10);
}

// ---- 2. 轴向杆强制位移 δ：反力 = EAδ/L ----
{
  const [E, A, L, delta] = [200e9, 0.01, 5.0, 1e-3];
  const m = new FemModel(1);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addTruss(1, 1, 2, E, A);
  m.fixNode(1, [0]);
  m.setConstraint(2, 0, delta);
  const r = m.solveStatic();

  const force = (E * A * delta) / L;
  check("强制位移被精确满足", r.displacements[1], delta, 1e-15);
  check("固定端反力 −EAδ/L", r.reactions[0], -force, 1e-12);
  check("指定端反力 +EAδ/L", r.reactions[1], force, 1e-12);
}

// ---- 3. Link(k3) ↔ 节点弹簧 等价 ----
{
  const [k3, P] = [4e6, 1000.0];
  const m = new FemModel(6);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 0, 0, 0); // 与节点1 重合
  m.addLink(1, 1, 2, 0, 0, k3, 0, 0, 0); // 只连全局 Z 平动
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);
  m.fixNode(2, [0, 1, 3, 4, 5]); // k=0 的自由度没有刚度，必须约束
  m.addLoad(2, 2, P);
  const r = m.solveStatic();

  const off = r.elementForceOffsets;
  const okShape = off.length === 2 && off[0] === 0 && off[1] === 12;
  console.log(`${okShape ? "ok  " : "FAIL"} Link 端力形状: offsets=${Array.from(off)} (12 元组)`);
  if (!okShape) failures++;

  check("Link 位移 u = P/k3", r.displacements[8], P / k3, 1e-14);
  check("Link 节点1 端力 −P", r.elementForces[2], -P, 1e-14);
  check("Link 节点2 端力 +P", r.elementForces[8], P, 1e-14);
  check("地支座反力 −P", r.reactions[2], -P, 1e-14);
}

// ---- 4. Link(k6) 扭转：T = kθ·Δθ ----
{
  const [kTheta, T] = [5e5, 1000.0];
  const m = new FemModel(6);
  m.addNode(3, 0, 0, 0);
  m.addNode(4, 0, 0, 0);
  m.addLink(1, 3, 4, 0, 0, 0, 0, 0, kTheta);
  m.fixNode(3, [0, 1, 2, 3, 4, 5]);
  m.fixNode(4, [0, 1, 2, 3, 4]);
  m.addLoad(4, 5, T);
  const r = m.solveStatic();

  check("Δθ = T/kθ", r.displacements[11], T / kTheta, 1e-15);
  check("节点3 端力矩 −T", r.elementForces[5], -T, 1e-14);
  check("节点4 端力矩 +T", r.elementForces[11], T, 1e-14);
  check("固结端扭矩反力 −T", r.reactions[5], -T, 1e-14);
}

// ---- 5. 错误路径 ----
{
  const m = new FemModel(3);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 1, 0, 0);
  expectError("负弹簧刚度被拒绝", () => m.addSpring(2, 1, -1.0), "INVALID_MODEL");
  m.fixNode(1, [0, 1, 2]);
  expectError("约束自由度上加弹簧被拒绝", () => m.addSpring(1, 1, 1e7), "INVALID_MODEL");

  const ml = new FemModel(6);
  ml.addNode(1, 0, 0, 0);
  ml.addNode(2, 0, 0, 0);
  expectError("Link 负刚度被拒绝", () => ml.addLink(1, 1, 2, -1, 0, 0, 0, 0, 0), "INVALID_MODEL");

  // 约束 + 弹簧：先弹簧后约束也要拒绝
  const m2 = new FemModel(3);
  m2.addNode(1, 0, 0, 0);
  m2.addNode(2, 1, 0, 0);
  m2.addSpring(2, 1, 1e7);
  expectError("已有弹簧再设约束被拒绝", () => m2.setConstraint(2, 1, 0), "INVALID_MODEL");
}

console.log(failures === 0 ? "\n全部通过 ✅" : `\n${failures} 项失败 ❌`);
process.exit(failures === 0 ? 0 : 1);

// addLoad（累加）/ setLoad（覆盖）的 wasm 端到端冒烟测试（Node）。
//
// 构建：
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
// 运行：
//   node scripts/smoke-load-semantics.mjs
//
// 背景：旧版 `addLoad` 用 `HashMap::insert` **覆盖**同一 `(node, comp)` 的荷载，
// 但名字和内核装配口径（`f_applied[d] += value`）都是"累加"。bio 侧 4 单元悬臂
// 逐条施加折算节点力时，竖向反力从正确的 400 静默变成 250（位移只有 70%）。
// 修复后 `addLoad` 累加，并新增 `setLoad` 作为显式覆盖入口。
//
// 断言：
//   1. 累加：同一自由度两次 addLoad(100) ⇒ 荷载 200（位移 1e-12）；
//   2. 等价性：addLoad(100)×2 与 addLoad(200) 的位移/反力**逐位相同**；
//   3. setLoad 覆盖：addLoad(100) 后 setLoad(300) ⇒ 300；再 addLoad(50) ⇒ 350；
//   4. 越界错误码：未知 node → UNKNOWN_NODE；comp >= ndf → DIMENSION_MISMATCH；
//      NaN / ±Infinity → INVALID_MODEL；setLoad 同口径；
//      校验失败不修改已有荷载。
//
// 模型：2D 桁架（ndf = 2），节点 1 固定，节点 2 只放开轴向（x）。
// 轴向刚度 EA/L = 200e9 × 0.01 / 2 = 1e9 N/m ⇒ u = F / 1e9。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;

function ok(what, pass, detail = "") {
  console.log(`${pass ? "ok  " : "FAIL"} ${what}${detail ? "：" + detail : ""}`);
  if (!pass) failures++;
}

function checkRel(name, actual, expected, tol) {
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-300);
  ok(
    name,
    rel <= tol,
    `实际 ${actual.toExponential(9)}，期望 ${expected.toExponential(9)}，相对误差 ${rel.toExponential(2)}`
  );
}

/** 逐位比较两个 Float64Array（IEEE-754 位模式，不做数值容差）。 */
function bitsEqual(a, b) {
  if (a.length !== b.length) return false;
  const ua = new Uint32Array(a.buffer, a.byteOffset, a.length * 2);
  const ub = new Uint32Array(b.buffer, b.byteOffset, b.length * 2);
  for (let i = 0; i < ua.length; i++) {
    if (ua[i] !== ub[i]) return false;
  }
  return true;
}

/** 期望抛出带指定稳定错误码的异常。 */
function expectError(name, fn, code) {
  try {
    fn();
    ok(name, false, `没有抛错，期望 [${code}]`);
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    ok(name, msg.includes(`[${code}]`), msg.slice(0, 130));
  }
}

// ---- 模型：EA/L = 1e9，节点 2 轴向自由度索引 = 2（ndf = 2） ----
const E = 200e9;
const A = 0.01;
const L = 2.0;
const K_AXIAL = (E * A) / L; // 1e9 N/m
const AXIAL_DOF = 2;

function model() {
  const m = new FemModel(2);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addTruss(1, 1, 2, E, A);
  m.fixNode(1, [0, 1]);
  m.fixNode(2, [1]);
  return m;
}

// ============================================================================
console.log("\n== 1. addLoad 累加：两次 100 ⇒ 200 ==");
// ============================================================================
{
  const m = model();
  m.addLoad(2, 0, 100);
  m.addLoad(2, 0, 100);
  const r = m.solveStatic();
  // u = 200 / 1e9 = 2e-7；修复前（覆盖）只会得到 1e-7
  checkRel("1a 位移 u = 200/EA·L", r.displacements[AXIAL_DOF], 200 / K_AXIAL, 1e-12);
  checkRel("1b 固定端反力 R = −200", r.reactions[0], -200, 1e-12);
  ok(
    "1c 不是覆盖（u ≠ 100/EA·L）",
    Math.abs(r.displacements[AXIAL_DOF] - 100 / K_AXIAL) > 1e-9,
    `u = ${r.displacements[AXIAL_DOF].toExponential(9)}`
  );
}

// ============================================================================
console.log("\n== 2. 等价性：addLoad(100)×2 与 addLoad(200) 逐位相同 ==");
// ============================================================================
{
  const twice = model();
  twice.addLoad(2, 0, 100);
  twice.addLoad(2, 0, 100);
  const rt = twice.solveStatic();

  const once = model();
  once.addLoad(2, 0, 200);
  const ro = once.solveStatic();

  ok("2a 位移逐位相同（to_bits）", bitsEqual(rt.displacements, ro.displacements));
  ok("2b 反力逐位相同（to_bits）", bitsEqual(rt.reactions, ro.reactions));
  ok("2c 单元端力逐位相同（to_bits）", bitsEqual(rt.elementForces, ro.elementForces));
}

// ============================================================================
console.log("\n== 3. setLoad 覆盖：addLoad(100) → setLoad(300) → addLoad(50) ==");
// ============================================================================
{
  const m = model();
  m.addLoad(2, 0, 100);
  m.setLoad(2, 0, 300);
  const r1 = m.solveStatic();
  // 覆盖为 300（若是累加会得到 400）
  checkRel("3a setLoad 覆盖为 300", r1.displacements[AXIAL_DOF], 300 / K_AXIAL, 1e-12);
  checkRel("3b 覆盖后反力 = −300", r1.reactions[0], -300, 1e-12);

  // 覆盖后继续 addLoad：从 300 累加到 350
  m.addLoad(2, 0, 50);
  const r2 = m.solveStatic();
  checkRel("3c 覆盖后 addLoad 继续累加 ⇒ 350", r2.displacements[AXIAL_DOF], 350 / K_AXIAL, 1e-12);
  checkRel("3d 反力 = −350", r2.reactions[0], -350, 1e-12);
}

// ============================================================================
console.log("\n== 4. 参数校验：错误码 + 失败不修改已有荷载 ==");
// ============================================================================
{
  const m = model();
  // 未知节点
  expectError("4a addLoad 未知 node → UNKNOWN_NODE", () => m.addLoad(99, 0, 1), "UNKNOWN_NODE");
  // 分量越界（ndf = 2）
  expectError(
    "4b addLoad comp >= ndf → DIMENSION_MISMATCH",
    () => m.addLoad(2, 2, 1),
    "DIMENSION_MISMATCH"
  );
  // 非有限值
  expectError("4c addLoad NaN → INVALID_MODEL", () => m.addLoad(2, 0, Number.NaN), "INVALID_MODEL");
  expectError(
    "4d addLoad +Infinity → INVALID_MODEL",
    () => m.addLoad(2, 0, Number.POSITIVE_INFINITY),
    "INVALID_MODEL"
  );
  expectError(
    "4e addLoad −Infinity → INVALID_MODEL",
    () => m.addLoad(2, 0, Number.NEGATIVE_INFINITY),
    "INVALID_MODEL"
  );

  // setLoad 同口径
  expectError("4f setLoad 未知 node → UNKNOWN_NODE", () => m.setLoad(99, 0, 1), "UNKNOWN_NODE");
  expectError(
    "4g setLoad comp >= ndf → DIMENSION_MISMATCH",
    () => m.setLoad(2, 2, 1),
    "DIMENSION_MISMATCH"
  );
  expectError("4h setLoad NaN → INVALID_MODEL", () => m.setLoad(2, 0, Number.NaN), "INVALID_MODEL");

  // 校验失败不得修改已有荷载：合法 addLoad(100) 之后连做一串失败调用，
  // 位移仍必须是 100/EA·L（若校验失败仍 insert，会变成别的值或直接抛在 solve）
  m.addLoad(2, 0, 100);
  for (const fn of [
    () => m.addLoad(99, 0, 1e6),
    () => m.addLoad(2, 2, 1e6),
    () => m.addLoad(2, 0, Number.NaN),
    () => m.setLoad(99, 0, 1e6),
    () => m.setLoad(2, 0, Number.NaN),
  ]) {
    try {
      fn();
    } catch {
      /* 预期抛错 */
    }
  }
  const r = m.solveStatic();
  checkRel(
    "4i 失败的调用未修改荷载（仍为 100）",
    r.displacements[AXIAL_DOF],
    100 / K_AXIAL,
    1e-12
  );
  checkRel("4j 反力仍为 −100", r.reactions[0], -100, 1e-12);

  // 合法调用不抛错
  let legalOk = true;
  try {
    const okm = model();
    okm.addLoad(2, 0, 1);
    okm.setLoad(2, 0, 2);
    okm.addLoad(2, 0, 3);
  } catch {
    legalOk = false;
  }
  ok("4k 合法 addLoad/setLoad 不抛错", legalOk);
}

// ============================================================================
// 补充：既有的"每个自由度只调一次 addLoad"路径数值不变
// ============================================================================
console.log("\n== 5. 单次 addLoad 与显式荷载向量数值一致（1e-12） ==");
{
  const m = model();
  m.addLoad(2, 0, 123.456);
  const r = m.solveStatic();
  checkRel("5a 单次 addLoad 数值不变", r.displacements[AXIAL_DOF], 123.456 / K_AXIAL, 1e-12);
}

if (failures > 0) {
  console.error(`\n${failures} 项断言失败`);
  process.exit(1);
}
console.log("\n全部通过");

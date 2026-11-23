// 施工阶段**自重** `beginStage(gravity)` + 单元 `density` 的 wasm 冒烟测试（node）。
//
//   export PATH="$HOME/.cargo/bin:$PATH"
//   export CARGO_TARGET_DIR=.../stgfix/target
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-staged-density.mjs
//
// 背景缺陷：`StagedElem::build` 从不调 `with_density(...)`，`Frame3D::self_weight`
// 在 `density <= 0` 时返回零 —— `beginStage(9.8)` 会**静默丢掉整阶段自重**。
//
// 断言：
//   1. 三类支持密度的单元（Frame3D / Truss / Cable）：阶段自重反力 = ρ·A·L·g
//      （相对误差 ≤ 1e-9）；**不传 density 时反力为 0**（证明是 density 生效，
//      也防止回归成"静默丢荷载"）；
//   2. 与"把自重折算成结点力"的模型一致（位移/反力 1e-9）—— 不丢荷载的硬证据；
//   3. 多阶段：阶段 2 只计入**本阶段新激活**单元的自重（总反力 = 2·ρ·A·L·g，
//      不是 4 倍）；
//   4. 三类不支持自重的单元（共旋梁柱 / 共旋桁架 / 集中塑性铰）在 density>0 且
//      gravity≠0 时**显式抛 NOT_IMPLEMENTED**（含"不支持自重"），gravity=0 时可用；
//   5. `density` 是可选末位参数（旧调用不变），负值/非有限值报 INVALID_MODEL。

import { StagedFemModel } from "../crates/fem-wasm/pkg/femrs.js";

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

function checkClose(name, actual, expected, tol) {
  const scale = Math.max(Math.abs(expected), 1);
  ok(
    name,
    Math.abs(actual - expected) <= tol * scale,
    `实际 ${actual.toExponential(9)}，期望 ${expected.toExponential(9)}`,
  );
}

function throws(name, fn, needles) {
  const list = Array.isArray(needles) ? needles : [needles];
  try {
    fn();
    ok(name, false, "没有抛错");
  } catch (e) {
    const msg = String(e && e.message ? e.message : e);
    const missing = list.filter((needle) => !msg.includes(needle));
    ok(name, missing.length === 0, missing.length ? `消息缺少 ${missing.join(" / ")}：${msg.slice(0, 200)}` : msg.slice(0, 160));
  }
}

const E = 200e9;
const A = 0.01;
const I = 1e-4;
const J = 1e-4;
const NU = 0.3;
const RHO = 7850;
const G = 9.81;
const L = 3;
const WEIGHT = RHO * A * L * G; // ρ·A·L·g

// ============================================================================
// 1. 三类支持密度的单元：阶段自重反力 = ρ·A·L·g
// ============================================================================
{
  const st = new StagedFemModel(6);
  st.addNode(1, 0, 0, 0);
  st.addNode(2, 0, 0, L);
  st.fixNode(1, [0, 1, 2, 3, 4, 5]);
  st.beginStage(G);
  st.addFrame3D(1, 1, 2, E, A, I, I, J, NU, RHO);
  const r = st.solve(40, 1e-10, 4);
  checkRel("1. Frame3D 柱底反力 Rz = ρALg", r.finalReactions[2], WEIGHT, 1e-9);
  checkClose("1. Frame3D 柱底 Rx ≈ 0", r.finalReactions[0], 0, 1e-9);
  checkClose("1. Frame3D 柱底 My ≈ 0", r.finalReactions[4], 0, 1e-9);

  // 不传 density（旧调用）：无质量 ⇒ 反力为 0。与上面成对，钉住"不是静默丢荷载"。
  const st0 = new StagedFemModel(6);
  st0.addNode(1, 0, 0, 0);
  st0.addNode(2, 0, 0, L);
  st0.fixNode(1, [0, 1, 2, 3, 4, 5]);
  st0.beginStage(G);
  st0.addFrame3D(1, 1, 2, E, A, I, I, J, NU); // 省略 density
  const r0 = st0.solve(40, 1e-10, 4);
  checkClose("1. Frame3D 省略 density ⇒ 无自重（反力 0）", r0.finalReactions[2], 0, 1e-12);
}
{
  const st = new StagedFemModel(3);
  st.addNode(1, 0, 0, 0);
  st.addNode(2, 0, 0, L);
  st.fixNode(1, [0, 1, 2]);
  st.fixNode(2, [0, 1]); // 单根竖直桁架只有轴向刚度
  st.beginStage(G);
  st.addTruss(1, 1, 2, E, A, RHO);
  const r = st.solve(40, 1e-10, 4);
  checkRel("1. Truss 柱底反力 Rz = ρALg", r.finalReactions[2], WEIGHT, 1e-9);
}
{
  // 索只受拉：必须悬挂（顶端固定、下端自由），自重把索拉紧。
  const st = new StagedFemModel(3);
  st.addNode(1, 0, 0, L);
  st.addNode(2, 0, 0, 0);
  st.fixNode(1, [0, 1, 2]);
  st.beginStage(G);
  st.addCable(1, 1, 2, E, A, 0, RHO);
  const r = st.solve(60, 1e-10, 8);
  checkRel("1. Cable 顶端反力 Rz = ρALg", r.finalReactions[2], WEIGHT, 1e-9);
  ok(
    "1. Cable 自由端向下位移（受拉而非松弛）",
    r.finalDisplacements[3 + 2] < 0,
    `u2z = ${r.finalDisplacements[5].toExponential(6)} m`,
  );
}

// ============================================================================
// 2. 与"把自重折算成结点力"一致（不丢荷载的硬证据）
// ============================================================================
{
  // 竖直 Frame3D 柱：自重的等效结点力 = 两端各 −ρALg/2（轴向均布荷载精确半分）。
  const st = new StagedFemModel(6);
  st.addNode(1, 0, 0, 0);
  st.addNode(2, 0, 0, L);
  st.fixNode(1, [0, 1, 2, 3, 4, 5]);
  st.beginStage(G);
  st.addFrame3D(1, 1, 2, E, A, I, I, J, NU, RHO);
  const r = st.solve(40, 1e-10, 4);

  const sn = new StagedFemModel(6);
  sn.addNode(1, 0, 0, 0);
  sn.addNode(2, 0, 0, L);
  sn.fixNode(1, [0, 1, 2, 3, 4, 5]);
  sn.beginStage(0);
  sn.addFrame3D(1, 1, 2, E, A, I, I, J, NU); // 无密度：自重已折成外力
  sn.addLoad(1, 2, -WEIGHT / 2);
  sn.addLoad(2, 2, -WEIGHT / 2);
  const rn = sn.solve(40, 1e-10, 4);

  let maxDu = 0;
  let maxDr = 0;
  for (let i = 0; i < r.dofs; i++) {
    maxDu = Math.max(maxDu, Math.abs(r.finalDisplacements[i] - rn.finalDisplacements[i]));
    maxDr = Math.max(maxDr, Math.abs(r.finalReactions[i] - rn.finalReactions[i]));
  }
  const uscale = Math.max(...Array.from(r.finalDisplacements).map(Math.abs), 1e-30);
  const rscale = Math.max(...Array.from(r.finalReactions).map(Math.abs), 1);
  ok(
    "2. 自重 vs 折算结点力：位移一致（1e-9）",
    maxDu <= 1e-9 * uscale,
    `max|Δu| = ${maxDu.toExponential(3)}`,
  );
  ok(
    "2. 自重 vs 折算结点力：反力一致（1e-9）",
    maxDr <= 1e-9 * rscale,
    `max|ΔR| = ${maxDr.toExponential(3)}`,
  );
  // 两者的端力**不同**是刻意的：Frame3D 的端力会扣掉自身的分布自重一致荷载
  // （f_phys = K·u − f_sw），而纯结点力模型里单元不知道这份分布荷载。
  // 反力/位移一致才是"不丢荷载"的证据；端力口径在下一条断言里单独钉住。
  // 端力是**构件端面**的物理内力（`f_phys = K·u − f_sw`）：柱底轴力 = 整个
  // 柱重（压缩），柱顶自由端 = 0。折算结点力的模型里单元不知道分布荷载，
  // 端力口径不同——所以"不丢荷载"用位移/反力断言，端力口径单独钉住。
  const seg = r.elementForces.slice(r.elementForceOffsets[0], r.elementForceOffsets[1]);
  checkRel("2. 自重模型柱底轴力 = ρALg（物理内力）", Math.abs(seg[0]), WEIGHT, 1e-9);
  checkClose("2. 自重模型柱顶轴力 ≈ 0（自由端）", seg[6], 0, 1e-9);
}

// ============================================================================
// 3. 多阶段：只计入本阶段新激活单元的自重（不重复计数）
// ============================================================================
{
  const st = new StagedFemModel(6);
  st.addNode(1, 0, 0, 0);
  st.addNode(2, 0, 0, L);
  st.addNode(3, 0, 0, 2 * L);
  st.fixNode(1, [0, 1, 2, 3, 4, 5]);
  st.beginStage(G);
  st.addFrame3D(1, 1, 2, E, A, I, I, J, NU, RHO);
  st.beginStage(G);
  st.addFrame3D(2, 2, 3, E, A, I, I, J, NU, RHO);
  const r = st.solve(40, 1e-10, 4);
  checkRel(
    "3. 阶段 2 总反力 = 2·ρALg（阶段 1 自重不重复）",
    r.finalReactions[2],
    2 * WEIGHT,
    1e-9,
  );
  // 阶段 1 反力 = 1 根柱重；阶段 2 = 2 根
  const d = r.dofs;
  checkRel("3. 阶段 1 反力 = 1·ρALg", r.reactions[2], WEIGHT, 1e-9);
  checkRel("3. 阶段 2 反力 = 2·ρALg", r.reactions[d + 2], 2 * WEIGHT, 1e-9);
}

// ============================================================================
// 4. 不支持自重的单元：显式 NOT_IMPLEMENTED（绝不静默）
// ============================================================================
{
  const mk = () => {
    const st = new StagedFemModel(6);
    st.addNode(1, 0, 0, 0);
    st.addNode(2, 0, 0, L);
    st.fixNode(1, [0, 1, 2, 3, 4, 5]);
    st.beginStage(G);
    return st;
  };
  {
    const st = mk();
    st.addFrame3DCorotational(1, 1, 2, E, A, I, I, J, NU, RHO);
    throws("4. 共旋梁柱 + density + gravity ⇒ NOT_IMPLEMENTED", () => st.solve(40, 1e-10, 4), [
      "NOT_IMPLEMENTED",
      "共旋",
      "不支持自重",
    ]);
  }
  {
    const st = mk();
    st.addTrussCorotational(1, 1, 2, E, A, RHO);
    throws("4. 共旋桁架 + density + gravity ⇒ NOT_IMPLEMENTED", () => st.solve(40, 1e-10, 4), [
      "NOT_IMPLEMENTED",
      "共旋",
      "不支持自重",
    ]);
  }
  {
    const st = mk();
    st.addFrame3DPlastic(1, 1, 2, E, A, I, I, J, NU, 1e9, 1e9, 1e9, 1e9, 0.02, RHO);
    throws("4. 塑性铰 + density + gravity ⇒ NOT_IMPLEMENTED", () => st.solve(40, 1e-10, 4), [
      "NOT_IMPLEMENTED",
      "塑性铰",
      "不支持自重",
    ]);
  }
  // gravity = 0：密度只是"潜在自重"，保持可用（不报错）。
  {
    const st = new StagedFemModel(6);
    st.addNode(1, 0, 0, 0);
    st.addNode(2, 0, 0, L);
    st.fixNode(1, [0, 1, 2, 3, 4, 5]);
    st.beginStage(0);
    st.addFrame3DCorotational(1, 1, 2, E, A, I, I, J, NU, RHO);
    const r = st.solve(40, 1e-10, 4);
    ok(
      "4. 共旋梁柱 + gravity=0 ⇒ 可用（反力全 0）",
      r.converged && Array.from(r.finalReactions).every((v) => v === 0),
    );
  }
}

// ============================================================================
// 5. density 参数校验 / 向后兼容
// ============================================================================
{
  const mk = () => {
    const st = new StagedFemModel(6);
    st.addNode(1, 0, 0, 0);
    st.addNode(2, 0, 0, L);
    st.beginStage(0);
    return st;
  };
  {
    const st = mk();
    throws("5. 负 density ⇒ INVALID_MODEL", () => st.addFrame3D(1, 1, 2, E, A, I, I, J, NU, -1), "INVALID_MODEL");
  }
  {
    const st = mk();
    throws("5. NaN density ⇒ INVALID_MODEL", () => st.addTruss(1, 1, 2, E, A, Number.NaN), "INVALID_MODEL");
  }
  {
    // 旧调用（不传 density）在全部 6 个 add* 上仍然有效
    const st = mk();
    st.addFrame3D(1, 1, 2, E, A, I, I, J, NU);
    st.addFrame3DCorotational(2, 1, 2, E, A, I, I, J, NU);
    st.addFrame3DPlastic(3, 1, 2, E, A, I, I, J, NU, 1e9, 1e9, 1e9, 1e9, 0.02);
    st.addTruss(4, 1, 2, E, A);
    st.addTrussCorotational(5, 1, 2, E, A);
    st.addCable(6, 1, 2, E, A, 0);
    const r = st.solve(20, 1e-10, 1);
    ok("5. 六个 add* 的旧调用（省略 density）仍然有效", r.converged);
  }
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
process.exit(failures === 0 ? 0 : 1);

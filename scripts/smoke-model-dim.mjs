// 模型几何空间维数 dim 的 wasm 端到端冒烟测试（Node）。
//
// 构建：
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
// 运行：
//   node scripts/smoke-model-dim.mjs
//
// 背景：ndf = 3 既可能是 3D 桁架（分量 0/1/2 = u/v/w），也可能是 2D 框架
// （0/1/2 = u/v/θz）。旧 wasm 只能靠 ndf 推维数，2D 框架里 addTruss 会按 3D
// 取 [0,1,2]，于是自重落到 θz、集中质量摊到含 θz 的三个分量、纯桁架节点的 θz
// 被标"已使用" → SingularMatrix。
//
// 本次改造：`newWithDim(ndf, dim)` 显式声明几何维数；`dim` 只读属性；
// addTruss / addTrussCorotational 按 `min(ndf, dim)` 取平动分量；addTruss 增加
// 可选 density（自重/集中质量）。
//
// 断言：
//   1. dim 元数据：new(ndf) 推导 min(ndf,3)、newWithDim(ndf,dim) 显式声明、
//      非法 dim（0/4/>ndf）→ INVALID_MODEL；
//   2. 2D 框架 + 桁架自重（ndf=3, dim=2）：θz 反力 = 0、ΣRy = 总重、竖向位移
//      解析对拍 1e-9、集中质量不落 θz；并与旧 new FemModel(3) 的 3D 行为对比
//      （竖向反力 0、θz 反力非零）；
//   3. 纯桁架（ndf=3, dim=2）：不再 SingularMatrix、nSystemDofs 正确；
//      旧 3D 行为下同一几何 MATRIX_SINGULAR；
//   4. ndf=3, dim=3：与旧 new FemModel(3) 的位移/反力/质量**逐位相等**（===）；
//   5. ndf=6, dim=3：与旧 new FemModel(6) 逐位相等，转角自由度剔除；
//   6. addFrame2D：显式 dim=3 拒绝（消息指引 dim=2）、dim=2 可用、旧 new(3) 兼容。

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
    `实际 ${actual.toExponential(9)}，期望 ${expected.toExponential(9)}，相对误差 ${rel.toExponential(2)}`
  );
}

function expectError(name, fn, code, mustContain = []) {
  try {
    fn();
    ok(name, false, `应抛 ${code}，实际没有抛错`);
  } catch (e) {
    const msg = String(e.message ?? e);
    const codeOk = msg.includes(code);
    const textOk = mustContain.every((s) => msg.includes(s));
    ok(name, codeOk && textOk, msg.slice(0, 160));
  }
}

function arraysEqual(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) {
    if (a[i] !== b[i]) return false;
  }
  return true;
}

const E = 200e9;
const A_FRAME = 0.01;
const I_FRAME = 1e-4;
const A_BRACE = 1e-3;
const RHO = 7850.0;
const G = 9.81;
const H = 3.0;
const L = 4.0;
const HANG = 1.5;

// ---- 1. dim 元数据 ----
{
  ok("new(1).dim = 1", new FemModel(1).dim === 1);
  ok("new(2).dim = 2", new FemModel(2).dim === 2);
  ok("new(3).dim = 3（旧行为：3D 桁架）", new FemModel(3).dim === 3);
  ok("new(6).dim = 3", new FemModel(6).dim === 3);
  ok("newWithDim(3,2).dim = 2", FemModel.newWithDim(3, 2).dim === 2);
  ok("newWithDim(6,3).dim = 3", FemModel.newWithDim(6, 3).dim === 3);
  ok("newWithDim(2,1).dim = 1", FemModel.newWithDim(2, 1).dim === 1);

  expectError("dim=0 → INVALID_MODEL", () => FemModel.newWithDim(3, 0), "INVALID_MODEL");
  expectError("dim=4 → INVALID_MODEL", () => FemModel.newWithDim(3, 4), "INVALID_MODEL");
  expectError("dim>ndf → INVALID_MODEL", () => FemModel.newWithDim(2, 3), "INVALID_MODEL");
  expectError("ndf=1,dim=2 → INVALID_MODEL", () => FemModel.newWithDim(1, 2), "INVALID_MODEL");
}

// ---- 2. 2D 框架 + 桁架自重：θz 不再吃自重（dim=2 vs 旧 dim=3）----
// 门式刚架 A(0,0) B(0,H) C(L,H) D(L,0) + 两根竖向吊杆 B→E、C→F。
function frameWithHangers(dim2) {
  const m = dim2 ? FemModel.newWithDim(3, 2) : new FemModel(3);
  m.addNode(1, 0, 0, 0); // A
  m.addNode(2, 0, H, 0); // B
  m.addNode(3, L, H, 0); // C
  m.addNode(4, L, 0, 0); // D
  m.addNode(5, 0, H - HANG, 0); // E
  m.addNode(6, L, H - HANG, 0); // F
  m.addFrame2D(1, 1, 2, E, A_FRAME, I_FRAME, false, false);
  m.addFrame2D(2, 2, 3, E, A_FRAME, I_FRAME, false, false);
  m.addFrame2D(3, 4, 3, E, A_FRAME, I_FRAME, false, false);
  m.addTruss(4, 2, 5, E, A_BRACE, RHO); // B→E
  m.addTruss(5, 3, 6, E, A_BRACE, RHO); // C→F
  m.fixNode(1, [0, 1, 2]);
  m.fixNode(4, [0, 1, 2]);
  if (dim2) {
    m.fixNode(5, [0]);
    m.fixNode(6, [0]);
  } else {
    // 旧 3D 语义下吊点 θz 被桁架"使用"但无刚度：必须约束才可解
    m.fixNode(5, [0, 2]);
    m.fixNode(6, [0, 2]);
  }
  return m;
}

{
  const w = RHO * A_BRACE * HANG * G; // 单根吊杆总重
  const totalWeight = 2 * w;
  const m = frameWithHangers(true);
  ok("dim=2 模型 dim 属性 = 2", m.dim === 2);

  const r = m.solveStaticWithGravity(G);
  // 2a. θz 反力 = 0（自重不再落到转角）
  const scale = totalWeight * (L + H);
  ok(
    "dim=2：柱脚 A 的 θz 反力 = 0",
    Math.abs(r.reactions[2]) <= 1e-15 * scale,
    `实际 ${r.reactions[2].toExponential(3)} N·m`
  );
  ok(
    "dim=2：柱脚 D 的 θz 反力 = 0",
    Math.abs(r.reactions[11]) <= 1e-15 * scale,
    `实际 ${r.reactions[11].toExponential(3)} N·m`
  );
  // 2b. 竖向反力之和 = 总重
  checkRel("dim=2：ΣRy = 桁架总重", r.reactions[1] + r.reactions[10], totalWeight, 1e-12);
  ok("dim=2：nSystemDofs = 16（2 个吊点 θz 未使用）", r.nSystemDofs === 16, `实际 ${r.nSystemDofs}`);
  // 2c. 竖向位移解析对拍
  const expectedB = (-w * H) / (E * A_FRAME);
  checkRel("dim=2：u_y(B) = −w·H/(E·A)", r.displacements[4], expectedB, 1e-9);
  const expectedE = expectedB - ((w / 2) * HANG) / (E * A_BRACE);
  checkRel("dim=2：u_y(E) = u_y(B) − 吊杆伸长", r.displacements[13], expectedE, 1e-9);
  // 2d. 集中质量不落 θz
  ok("dim=2：θz 无集中质量", r.mass[2] === 0 && r.mass[8] === 0 && r.mass[14] === 0, "");
  ok("dim=2：平动有集中质量", r.mass[4] > 0 && r.mass[7] > 0, "");
  // mass 口径：每个平动分量各 half = ρAL/2，2 根吊杆 × 2 节点 × 2 分量
  const half = 0.5 * RHO * A_BRACE * HANG;
  checkRel("dim=2：质量向量总和 = 8·half", r.mass.reduce((a, b) => a + b, 0), 8 * half, 1e-15);

  // 2e. 对比：旧 new FemModel(3)（dim 未声明 → 3D 桁架）自重落到 θz
  const ml = frameWithHangers(false);
  const rl = ml.solveStaticWithGravity(G);
  ok(
    "旧 dim=3：竖向反力 ≈ 0（自重落 θz）",
    Math.abs(rl.reactions[1] + rl.reactions[10]) <= 1e-12 * totalWeight,
    `实际 ${(rl.reactions[1] + rl.reactions[10]).toExponential(3)} N`
  );
  ok(
    "旧 dim=3：柱脚 θz 反力非零",
    Math.abs(rl.reactions[2]) > 1.0,
    `实际 ${rl.reactions[2].toExponential(3)} N·m`
  );
  ok("旧 dim=3：θz 分到集中质量", rl.mass[8] > 0, `mass[8] = ${rl.mass[8]}`);
}

// ---- 3. 纯桁架 dim=2 不再奇异；旧 3D 行为确实 MATRIX_SINGULAR ----
{
  const m = FemModel.newWithDim(3, 2);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 0, -L, 0);
  m.addTruss(1, 1, 2, E, A_BRACE, RHO);
  m.fixNode(1, [0, 1]); // θz 是未使用自由度，不能约束（会被拒绝）
  m.fixNode(2, [0]); // roller

  const r = m.solveStaticWithGravity(G);
  ok("dim=2 纯桁架：可解（不再 SingularMatrix）", true);
  ok("dim=2 纯桁架：nSystemDofs = 4", r.nSystemDofs === 4, `实际 ${r.nSystemDofs}`);
  ok("dim=2 纯桁架：θz 反力 = 0", r.reactions[2] === 0);
  ok("dim=2 纯桁架：θz 无质量", r.mass[2] === 0 && r.mass[5] === 0);
  const expected = (-RHO * G * L * L) / (2 * E);
  checkRel("dim=2 纯桁架：u_y = −ρgL²/(2E)", r.displacements[4], expected, 1e-12);

  // 旧 3D 语义：θz 被标"已使用"、零刚度 → 奇异
  const ml = new FemModel(3);
  ml.addNode(1, 0, 0, 0);
  ml.addNode(2, 0, -L, 0);
  ml.addTruss(1, 1, 2, E, A_BRACE, RHO);
  ml.fixNode(1, [0, 1, 2]);
  ml.fixNode(2, [0]);
  expectError(
    "旧 dim=3 纯桁架：MATRIX_SINGULAR",
    () => ml.solveStaticWithGravity(G),
    "MATRIX_SINGULAR"
  );
}

// ---- 4. ndf=3, dim=3：与旧 new(3) 逐位一致 ----
{
  const [e, a, p] = [E, A_FRAME, 1000.0];
  const build = (m) => {
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 3, 4, 12);
    m.addTruss(1, 1, 2, e, a, RHO);
    m.fixNode(1, [0, 1, 2]);
    m.fixNode(2, [1, 2]);
    return m;
  };
  const legacy = build(new FemModel(3));
  const explicit = build(FemModel.newWithDim(3, 3));
  const addLoadBoth = (m) => {
    m.addLoad(2, 0, p);
    return m;
  };
  const ra = addLoadBoth(legacy).solveStatic();
  const rb = addLoadBoth(explicit).solveStatic();
  ok("3/3：位移与旧 new(3) 逐位一致", arraysEqual(ra.displacements, rb.displacements));
  ok("3/3：反力与旧 new(3) 逐位一致", arraysEqual(ra.reactions, rb.reactions));
  ok("3/3：质量与旧 new(3) 逐位一致", arraysEqual(ra.mass, rb.mass));
  const l = Math.sqrt(3 * 3 + 4 * 4 + 12 * 12);
  const cx = 3 / l;
  checkRel("3/3：u_x = P·L/(E·A·c_x²)", ra.displacements[3], (p * l) / (e * a * cx * cx), 1e-12);
}

// ---- 5. ndf=6, dim=3：与旧 new(6) 逐位一致，转角剔除 ----
{
  const [e, a, p] = [E, A_BRACE, 1000.0];
  const build = (m) => {
    m.addNode(1, 0, 0, 0);
    m.addNode(2, 5, 0, 0);
    m.addTruss(1, 1, 2, e, a, RHO);
    m.fixNode(1, [0, 1, 2]);
    m.fixNode(2, [1, 2]);
    m.addLoad(2, 0, p);
    return m;
  };
  const ra = build(new FemModel(6)).solveStatic();
  const rb = build(FemModel.newWithDim(6, 3)).solveStatic();
  ok("6/3：位移与旧 new(6) 逐位一致", arraysEqual(ra.displacements, rb.displacements));
  ok("6/3：反力与旧 new(6) 逐位一致", arraysEqual(ra.reactions, rb.reactions));
  ok("6/3：质量与旧 new(6) 逐位一致", arraysEqual(ra.mass, rb.mass));
  ok("6/3：nSystemDofs = 6（转角剔除）", ra.nSystemDofs === 6, `实际 ${ra.nSystemDofs}`);
  checkRel("6/3：u_x = P·L/(E·A)", ra.displacements[6], (p * 5) / (e * a), 1e-12);
  ok(
    "6/3：转角自由度位移为 0",
    [3, 4, 5, 9, 10, 11].every((i) => ra.displacements[i] === 0)
  );
  ok("6/3：转角自由度无质量", [3, 4, 5, 9, 10, 11].every((i) => ra.mass[i] === 0));
}

// ---- 6. addFrame2D 的 dim 守卫 ----
{
  const expectFrame2DError = (model, label, extra = []) =>
    expectError(
      label,
      () => {
        model.addNode(1, 0, 0, 0);
        model.addNode(2, L, 0, 0);
        model.addFrame2D(1, 1, 2, E, A_FRAME, I_FRAME, false, false);
      },
      "INVALID_MODEL",
      extra
    );

  expectFrame2DError(FemModel.newWithDim(3, 3), "显式 dim=3 + addFrame2D → INVALID_MODEL", [
    "dim",
    "Frame3D",
  ]);
  expectFrame2DError(new FemModel(6), "ndf=6 + addFrame2D → INVALID_MODEL", ["θz"]);

  // dim=2 可用
  const m = FemModel.newWithDim(3, 2);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, L, 0, 0);
  m.addFrame2D(1, 1, 2, E, A_FRAME, I_FRAME, false, false);
  ok("dim=2 + addFrame2D 正常", true);

  // 旧 new(3) 保持兼容（dim 未声明）
  const ml = new FemModel(3);
  ml.addNode(1, 0, 0, 0);
  ml.addNode(2, L, 0, 0);
  ml.addFrame2D(1, 1, 2, E, A_FRAME, I_FRAME, false, false);
  ok("旧 new(3) + addFrame2D 兼容", true);
}

console.log(failures === 0 ? "\n全部通过" : `\n${failures} 项失败`);
process.exitCode = failures === 0 ? 0 : 1;

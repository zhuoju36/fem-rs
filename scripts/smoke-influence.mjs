// 影响线 / 移动荷载包络的 wasm 冒烟测试（Node）。
//
// 构建：
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
// 运行：
//   node scripts/smoke-influence.mjs
//
// 断言：
//   1. 简支梁（10 单元 / 11 结点，跨中为结点 6）影响线：
//      R_A(x) = 1 − x/L、R_B(x) = x/L、M_mid(x) = min(x, L−x)/2（P=1 向下）；
//      ΣR = 1；跨中峰值 = L/4；
//   2. **分解复用**：返回的 `factorizations = 1`、`substitutions = 路径点数`；
//   3. 移动荷载包络：10 结点（跨中为结点 6，非均匀布点 ⇒ 峰值位置唯一）上
//      2 辆车（相距 2 结点、各 1 N）→ 跨中弯矩峰值 = 2L/5、`maxAt = 4`；
//      越界车辆计入 `truncatedPositions = 2`；并由影响线叠加独立复算一次；
//   4. 重力语义：`gravity ≠ 0` 的包络 = 自重态 + `gravity = 0` 的包络（逐响应平移）；
//   5. 错误路径：空路径 / 分量越界 / 未知结点 / 未知单元 / 端力下标越界 /
//      空 convoy / 车辆全部越界 / 非法响应对象/N 元组 / 非有限幅值；
//   6. 既有 `addLoad` 荷载不影响影响线（影响线 / 包络不读 `self.loads`）。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;

function check(name, actual, expected, tol, absScale = 1) {
  const ok =
    Number.isFinite(actual) &&
    Math.abs(actual - expected) <= tol * Math.max(absScale, Math.abs(expected));
  const rel =
    Math.abs(actual - expected) / Math.max(Math.abs(expected), absScale, 1e-300);
  console.log(
    `${ok ? "ok  " : "FAIL"} ${name}: 实际 ${Number(actual).toExponential(8)} ` +
      `期望 ${Number(expected).toExponential(8)} (相对误差 ${rel.toExponential(2)})`
  );
  if (!ok) failures++;
}

function checkEq(name, actual, expected) {
  const ok = actual === expected;
  console.log(`${ok ? "ok  " : "FAIL"} ${name}: 实际 ${actual} 期望 ${expected}`);
  if (!ok) failures++;
}

function expectError(name, fn, code) {
  try {
    fn();
    console.log(`FAIL ${name}: 应抛 ${code}，实际没有抛错`);
    failures++;
  } catch (e) {
    const msg = String(e.message ?? e);
    const ok = msg.includes(code);
    console.log(`${ok ? "ok  " : "FAIL"} ${name}: ${msg.slice(0, 120)}`);
    if (!ok) failures++;
  }
}

const E = 200e9;
const A = 0.01;
const I = 1e-3;
const L = 10.0;
const NE = 10; // 10 单元 / 11 结点：跨中 = 结点 6
const NODES = NE + 1;
const PATH = Array.from({ length: NODES }, (_, i) => i + 1);
const S = L / NE; // 结点间距

/// 单位向下荷载在 x 时、固定截面 a 的弯矩（P = 1，下缘受拉为正）。
function momentInfluence(x, a) {
  return x <= a ? (x * (L - a)) / L : (a * (L - x)) / L;
}
function midspanMoment(x) {
  return momentInfluence(x, L / 2);
}

function buildBeam({ rho = 0 } = {}) {
  const m = new FemModel(3);
  for (let i = 0; i < NODES; i++) m.addNode(i + 1, i * S, 0, 0);
  for (let e = 0; e < NE; e++) {
    if (rho > 0) {
      m.addFrame2D(e + 1, e + 1, e + 2, E, A, I, false, false, undefined, rho);
    } else {
      m.addFrame2D(e + 1, e + 1, e + 2, E, A, I, false, false);
    }
  }
  m.fixNode(1, [0, 1]);
  m.fixNode(NODES, [1]);
  return m;
}

/// 10 结点、跨中为结点 6 的简支梁；前 5 段 L/10、后 4 段 L/8（非均匀布点）。
/// 非均匀布点让 2 辆车（偏移 0、2）的跨中弯矩峰值位置**唯一**（k = 3）。
const TEN_XS = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.625, 0.75, 0.875, 1.0].map((f) => f * L);
const TEN_NODES = TEN_XS.length;
function buildTenNodeBeam() {
  const m = new FemModel(3);
  TEN_XS.forEach((x, i) => m.addNode(i + 1, x, 0, 0));
  for (let e = 0; e < TEN_NODES - 1; e++) {
    m.addFrame2D(e + 1, e + 1, e + 2, E, A, I, false, false);
  }
  m.fixNode(1, [0, 1]);
  m.fixNode(TEN_NODES, [1]);
  return m;
}

// ---------------------------------------------------------------------------
// 1. 影响线：R_A、R_B、M_mid
// ---------------------------------------------------------------------------
{
  const m = buildBeam();
  // 既有荷载不应影响影响线（影响线不读 self.loads）
  m.addLoad(2, 1, -12345.0);
  const responses = [
    { kind: "reaction", node: 1, comp: 1 },
    { kind: "reaction", node: NODES, comp: 1 },
    { kind: "endForce", element: 5, index: 5 }, // 单元 5 右端 = 跨中正弯矩
  ];
  const lines = m.solveInfluenceLines(Uint32Array.from(PATH), 1, -1.0, responses);
  checkEq("influence: 返回单元素数组", lines.length, 1);
  const line = lines[0];
  checkEq("influence: stations 长度 = 路径点数", line.stations.length, NODES);
  checkEq("influence: values 长度 = 路径点数", line.values.length, NODES);
  checkEq("influence: 每个位置响应数", line.values[0].length, responses.length);

  let maxM = -Infinity;
  for (let k = 0; k < NODES; k++) {
    const x = k * S;
    const ra = line.values[k][0];
    const rb = line.values[k][1];
    const mm = line.values[k][2];
    check(`influence: R_A(x=${x}) = 1 − x/L`, ra, 1 - x / L, 1e-12);
    check(`influence: R_B(x=${x}) = x/L`, rb, x / L, 1e-12);
    check(`influence: ΣR(x=${x}) = 1`, ra + rb, 1.0, 1e-12);
    check(`influence: M_mid(x=${x}) = min(x,L−x)/2`, mm, midspanMoment(x), 1e-12, 1e-3);
    maxM = Math.max(maxM, mm);
  }
  check("influence: 跨中弯矩峰值 = L/4", maxM, L / 4, 1e-12, 1e-3);
  checkEq("influence: factorizations = 1", line.factorizations, 1);
  checkEq("influence: substitutions = 路径点数", line.substitutions, NODES);

  // 省略 gravity 与显式 0 必须一致
  const line0 = m.solveInfluenceLines(Uint32Array.from(PATH), 1, -1.0, responses, 0.0)[0];
  for (let k = 0; k < NODES; k++) {
    for (let r = 0; r < responses.length; r++) {
      checkEq(
        `influence: 省略 gravity 与 0 一致 (k=${k}, r=${r})`,
        line.values[k][r],
        line0.values[k][r]
      );
    }
  }
}

// ---------------------------------------------------------------------------
// 2. 移动荷载包络（跨中弯矩）
// ---------------------------------------------------------------------------
{
  const m = buildTenNodeBeam();
  const path = Array.from({ length: TEN_NODES }, (_, i) => i + 1);
  const responses = [{ kind: "endForce", element: 5, index: 5 }];
  const convoy = [
    [0, 1.0],
    [2, 1.0],
  ];
  const env = m.solveMovingEnvelope(Uint32Array.from(path), 1, -1.0, convoy, responses);

  // 手算：M(3) = M_mid(0.3L) + M_mid(0.5L) = 0.15L + 0.25L = 0.4L = 2L/5（唯一峰值）
  check("envelope: 跨中弯矩峰值 = 2L/5", env.max[0], (2 * L) / 5, 1e-12, 1e-3);
  check("envelope: 最小跨中弯矩 = 0", env.min[0], 0.0, 1e-15, 1e-6);
  checkEq("envelope: maxAt = 4", env.maxAt[0], 4);
  checkEq("envelope: minAt = 10", env.minAt[0], 10);
  checkEq("envelope: truncatedPositions = 2", env.truncatedPositions, 2);
  checkEq("envelope: stations 长度 = 路径点数", env.stations.length, TEN_NODES);
  checkEq("envelope: factorizations = 1", env.factorizations, 1);
  checkEq("envelope: substitutions = 参与位置数", env.substitutions, TEN_NODES);

  // maxAt 位置确实取到最大值
  const row = env.stations.indexOf(env.maxAt[0]);
  check("envelope: maxAt 位置值 = max", env.values[row][0], env.max[0], 1e-15, 1e-6);

  // 由影响线叠加独立复算
  const line = m.solveInfluenceLines(Uint32Array.from(path), 1, -1.0, responses)[0];
  let viaIl = -Infinity;
  for (let k = 0; k < TEN_NODES; k++) {
    let v = 0.0;
    for (const [off, mag] of convoy) {
      if (k + off < TEN_NODES) v += line.values[k + off][0] * mag;
    }
    viaIl = Math.max(viaIl, v);
  }
  check("envelope: 与影响线叠加一致", env.max[0], viaIl, 1e-12, 1e-6);
}

// ---------------------------------------------------------------------------
// 3. 重力语义：包络 = 自重态 + gravity=0 包络
// ---------------------------------------------------------------------------
{
  const m = buildBeam({ rho: 7850.0 });
  const gravity = 9.81;
  const responses = [
    { kind: "reaction", node: 1, comp: 1 },
    { kind: "endForce", element: 5, index: 5 },
  ];
  const convoy = [
    [0, 1.0],
    [2, 1.0],
  ];
  const envG = m.solveMovingEnvelope(Uint32Array.from(PATH), 1, -1.0, convoy, responses, gravity);
  const env0 = m.solveMovingEnvelope(Uint32Array.from(PATH), 1, -1.0, convoy, responses, 0.0);

  // 自重态：solveStaticWithGravity 的 R_A 与跨中弯矩
  const st = m.solveStaticWithGravity(gravity);
  const baseRA = st.reactions[1]; // 结点 1 位置 0 × ndf 3 + 分量 1
  const ids = st.elementIds;
  const offs = st.elementForceOffsets;
  const ef = st.elementForces;
  const e5 = Array.from(ids).indexOf(5);
  const baseM = ef[offs[e5] + 5];
  check(
    "gravity: env.max[R_A] = 自重态 R_A + env0.max[R_A]",
    envG.max[0],
    baseRA + env0.max[0],
    1e-9,
    1e-6
  );
  check(
    "gravity: env.max[M] = 自重态 M + env0.max[M]",
    envG.max[1],
    baseM + env0.max[1],
    1e-9,
    1e-6
  );
  check(
    "gravity: env.min[R_A] = 自重态 R_A + env0.min[R_A]",
    envG.min[0],
    baseRA + env0.min[0],
    1e-9,
    1e-6
  );
  checkEq("gravity: maxAt 不变", envG.maxAt[0], env0.maxAt[0]);
  checkEq("gravity: minAt 不变", envG.minAt[0], env0.minAt[0]);
}

// ---------------------------------------------------------------------------
// 4. 错误路径
// ---------------------------------------------------------------------------
{
  const m = buildBeam();
  const okResp = [{ kind: "reaction", node: 1, comp: 1 }];

  expectError(
    "空路径 → INVALID_MODEL",
    () => m.solveInfluenceLines(Uint32Array.from([]), 1, -1.0, okResp),
    "INVALID_MODEL"
  );
  expectError(
    "分量越界 → DIMENSION_MISMATCH",
    () => m.solveInfluenceLines(Uint32Array.from(PATH), 3, -1.0, okResp),
    "DIMENSION_MISMATCH"
  );
  expectError(
    "未知路径结点 → UNKNOWN_NODE",
    () => m.solveInfluenceLines(Uint32Array.from([999]), 1, -1.0, okResp),
    "UNKNOWN_NODE"
  );
  expectError(
    "未知响应结点 → UNKNOWN_NODE",
    () =>
      m.solveInfluenceLines(Uint32Array.from([1]), 1, -1.0, [
        { kind: "displacement", node: 999, comp: 0 },
      ]),
    "UNKNOWN_NODE"
  );
  expectError(
    "未知响应单元 → UNKNOWN_ELEMENT",
    () =>
      m.solveInfluenceLines(Uint32Array.from([1]), 1, -1.0, [
        { kind: "endForce", element: 999, index: 0 },
      ]),
    "UNKNOWN_ELEMENT"
  );
  expectError(
    "端力下标越界 → DIMENSION_MISMATCH",
    () =>
      m.solveInfluenceLines(Uint32Array.from([1]), 1, -1.0, [
        { kind: "endForce", element: 1, index: 6 },
      ]),
    "DIMENSION_MISMATCH"
  );
  expectError(
    "未知响应 kind → INVALID_MODEL",
    () =>
      m.solveInfluenceLines(Uint32Array.from([1]), 1, -1.0, [{ kind: "bogus" }]),
    "INVALID_MODEL"
  );
  expectError(
    "responses 不是数组 → INVALID_MODEL",
    () => m.solveInfluenceLines(Uint32Array.from([1]), 1, -1.0, { kind: "reaction" }),
    "INVALID_MODEL"
  );
  expectError(
    "空 convoy → INVALID_MODEL",
    () => m.solveMovingEnvelope(Uint32Array.from(PATH), 1, -1.0, [], okResp),
    "INVALID_MODEL"
  );
  expectError(
    "车辆全部越界 → INVALID_MODEL",
    () => m.solveMovingEnvelope(Uint32Array.from([1, 2]), 1, -1.0, [[2, 1]], okResp),
    "INVALID_MODEL"
  );
  expectError(
    "convoy 元素不是二元组 → INVALID_MODEL",
    () => m.solveMovingEnvelope(Uint32Array.from(PATH), 1, -1.0, [[0]], okResp),
    "INVALID_MODEL"
  );
  expectError(
    "车辆幅值非有限 → INVALID_MODEL",
    () =>
      m.solveMovingEnvelope(Uint32Array.from(PATH), 1, -1.0, [[0, Infinity]], okResp),
    "INVALID_MODEL"
  );
  expectError(
    "sign 非有限 → INVALID_MODEL",
    () => m.solveInfluenceLines(Uint32Array.from(PATH), 1, NaN, okResp),
    "INVALID_MODEL"
  );
}

if (failures > 0) {
  console.error(`\n${failures} 项失败`);
  process.exit(1);
}
console.log("\n全部通过：影响线 / 移动荷载包络 wasm 接口与解析对拍一致");

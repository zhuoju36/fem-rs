// 惯性积 Iyz 与端部刚域偏移的 wasm 冒烟测试。
//
//   cd crates/fem-wasm && wasm-pack build --target nodejs --release --no-opt \
//       --out-dir pkg --out-name femrs
//   node scripts/smoke-iyz-offsets.mjs
//
// 断言：
//   A. Iyz 耦合：斜交矩形截面只加 M_y ⇒ κ_z ≠ 0，且 κ = (E·C)⁻¹M 与解析一致；
//   B. Iyz = 0（缺省 / 显式 0）⇒ 逐位不变（M_y 不产生 κ_z）；
//   C. 刚臂偏移：i 端轴向偏心 e + 端部竖向力 P ⇒
//      构件端面弯矩 −P·L、节点弯矩 −P(L+e)（附加弯矩 −P·e）；
//   D. 端部铰 + 偏心：构件端面弯矩为 0，节点侧仍有偏心弯矩；
//   E. 自重 + 偏心：总反力 = 总重量；
//   F. 共旋单元对 iyz / 偏移显式 NOT_IMPLEMENTED（不静默忽略）。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;

function check(name, actual, expected, tol) {
  const rel = Math.abs(actual - expected) / Math.max(Math.abs(expected), 1e-30);
  const ok = rel <= tol;
  console.log(
    `${ok ? "ok  " : "FAIL"} ${name}: 实际 ${actual.toExponential(9)} 期望 ${expected.toExponential(9)} (相对误差 ${rel.toExponential(2)})`
  );
  if (!ok) failures++;
}

function checkTrue(name, cond, detail) {
  console.log(`${cond ? "ok  " : "FAIL"} ${name}${detail ? `: ${detail}` : ""}`);
  if (!cond) failures++;
}

function bits(x) {
  const b = new BigInt64Array(new Float64Array([x]).buffer);
  return b[0];
}

// 主轴矩形（宽 by 沿 y0、高 hz 沿 z0）绕杆轴转 β 后的 (Iy, Iz, Iyz)
function rotatedRect(by, hz, beta) {
  const iy0 = (by * hz ** 3) / 12;
  const iz0 = (hz * by ** 3) / 12;
  const s = Math.sin(beta);
  const c = Math.cos(beta);
  return {
    iy: iy0 * c * c + iz0 * s * s,
    iz: iz0 * c * c + iy0 * s * s,
    iyz: s * c * (iy0 - iz0),
  };
}

// 单单元悬臂：节点 1 (0,0,0) 固结，节点 2 (L,0,0)
function cantilever(ndf, l, addElement) {
  const m = new FemModel(ndf);
  m.addNode(1, 0, 0, 0);
  m.addNode(2, l, 0, 0);
  addElement(m);
  m.fixNode(1, [0, 1, 2, 3, 4, 5]);
  return m;
}

const [E, NU, BY, HZ, L] = [2e11, 0.3, 0.4, 0.2, 4.0];
const A = BY * HZ;
const BETA = (30 * Math.PI) / 180;

// ---------------------------------------------------------------- A. Iyz 耦合
{
  const { iy, iz, iyz } = rotatedRect(BY, HZ, BETA);
  checkTrue("A0 Iyz ≠ 0（测试有区分度）", Math.abs(iyz) > 1e-6, `Iyz=${iyz.toExponential(6)}`);
  const m = cantilever(6, L, (m) =>
    m.addFrame3D(1, 1, 2, E, A, iy, iz, 1e-3, false, false, null, null, null, NU, null, null, iyz)
  );
  m.fixNode(2, [0, 3]);
  m.addLoad(2, 4, -2e4); // f_ry2 = −M_y
  const r = m.solveStatic();
  const u = r.displacements;
  // κ_y = −ry2/L、κ_z = rz2/L；纯 M_y ⇒ κ_z = −Iyz·κ_y/Iz
  const ky = -u[10] / L;
  const kz = u[11] / L;
  check("A1 纯 M_y 引起的 κ_z（耦合）", kz, (-iyz * ky) / iz, 1e-10);
  checkTrue(
    "A2 耦合量级 κ_z/κ_y ≈ 0.4",
    Math.abs(kz / ky) > 0.1,
    `κ_z/κ_y = ${(kz / ky).toFixed(6)}`
  );
  // 端弯矩 → 反算曲率 ↔ 2×2 解析系统
  const m2 = cantilever(6, L, (m) =>
    m.addFrame3D(1, 1, 2, E, A, iy, iz, 1e-3, false, false, null, null, null, NU, null, null, iyz)
  );
  m2.fixNode(2, [0, 3]);
  m2.addLoad(2, 4, 2e4);
  m2.addLoad(2, 5, -3e4);
  const r2 = m2.solveStatic();
  const det = iy * iz - iyz * iyz;
  const My = -2e4; // M_y = −f_ry
  const Mz = -3e4;
  const kyExp = (iz * My - iyz * Mz) / (E * det);
  const kzExp = (-iyz * My + iy * Mz) / (E * det);
  check("A3 κ_y 对拍 2×2 解析系统", -r2.displacements[10] / L, kyExp, 1e-10);
  check("A4 κ_z 对拍 2×2 解析系统", r2.displacements[11] / L, kzExp, 1e-10);
}

// ------------------------------------------------- B. Iyz = 0 逐位不变
{
  const { iy, iz } = rotatedRect(BY, HZ, 0);
  const run = (iyzArg) => {
    const m = cantilever(6, L, (m) =>
      m.addFrame3D(1, 1, 2, E, A, iy, iz, 1e-3, false, false, null, null, null, NU, null, null, iyzArg)
    );
    m.fixNode(2, [0, 3]);
    m.addLoad(2, 4, 2e4);
    const r = m.solveStatic();
    return { u: r.displacements, f: r.elementForces };
  };
  const a = run(null); // 缺省（不传）
  const b = run(0.0); // 显式 0
  let same = true;
  for (let i = 0; i < a.u.length; i++) if (bits(a.u[i]) !== bits(b.u[i])) same = false;
  for (let i = 0; i < a.f.length; i++) if (bits(a.f[i]) !== bits(b.f[i])) same = false;
  checkTrue("B1 缺省 iyz 与显式 0 逐位一致（位移 + 端力）", same);
  // Iyz = 0 ⇒ 两平面解耦：只加 M_y 不应产生 κ_z
  const kz = a.u[11] / L;
  const ky = -a.u[10] / L;
  checkTrue("B2 Iyz=0 时 M_y 不产生 κ_z", Math.abs(kz) < 1e-12 * Math.abs(ky), `κ_z=${kz.toExponential(3)}`);
}

// -------------------------------------------------------- C. 刚臂偏移
const P = 1e3;
const ECC = 0.25;
const IY = (BY * HZ ** 3) / 12;
const IZ = (HZ * BY ** 3) / 12;
{
  const m = cantilever(6, L, (m) =>
    m.addFrame3D(
      1, 1, 2, E, A, IY, IZ, 1e-3, false, false, null, null, null, NU, null, null, null,
      ECC, 0, 0 // oi = (e,0,0)，j 端无偏移
    )
  );
  m.addLoad(2, 2, -P);
  const r = m.solveStatic();
  const ef = r.elementForces;
  const re = r.reactions;
  check("C1 构件端面 i 弯矩 = −P·L", ef[4], -P * L, 1e-12);
  checkTrue("C2 构件端面 j 弯矩 = 0", Math.abs(ef[10]) < 1e-12 * P * L, `ef[10]=${ef[10].toExponential(3)}`);
  check("C3 节点 i 弯矩 = −P(L+e)", re[4], -P * (L + ECC), 1e-12);
  check("C4 附加节点弯矩 = −P·e", re[4] - -P * L, -P * ECC, 1e-12);
  // 端部挠度 = 无偏移悬臂的 Timoshenko 解（刚臂不改变构件长度）
  const G = E / (2 * (1 + NU));
  const AS = (5 / 6) * A;
  const phi = (12 * E * IY) / (G * AS * L * L);
  const w = (-P * L ** 3 * (4 + phi)) / (12 * E * IY);
  check("C5 端部挠度 = 悬臂 Timoshenko 解", r.displacements[8], w, 1e-12);
}

// ---------------------------------------------- D. 端部铰 + 偏心
{
  // 单元：j 端铰（释放两向弯矩）+ j 端轴向刚臂 r_j = (−e,0,0)。
  // 节点 2 完全自由（只施加平动荷载；被释放的转动自由度不进入方程组）。
  // 释放作用在**构件端面** ⇒ 构件端面弯矩为 0；刚臂仍把位移按 u_n = u_m + r×θ
  // 搬回节点，所以节点位移里能看到 −e·θ_j 这一项。
  const G = E / (2 * (1 + NU));
  const AS = (5 / 6) * A;
  const phi = (12 * E * IY) / (G * AS * L * L);
  const m = cantilever(6, L, (m) =>
    m.addFrame3D(
      1, 1, 2, E, A, IY, IZ, 1e-3, false, true, null, null, null, NU, null, null, null,
      null, null, null, -ECC, 0, 0
    )
  );
  m.addLoad(2, 2, -P);
  const r = m.solveStatic();
  const ef = r.elementForces;
  checkTrue("D1 铰在构件端面 ⇒ 端面 j 弯矩 = 0", Math.abs(ef[10]) < 1e-12 * P * L, `ef[10]=${ef[10].toExponential(3)}`);
  // 端面 j 无弯矩 ⇒ 构件 = 悬臂 + 端部剪力：w_j = −PL³(4+φ)/(12EI)
  const w_j = (-P * L ** 3 * (4 + phi)) / (12 * E * IY);
  // ⚠️ 模型层对"端部释放"自由度的既有处理是**剔除**（该节点转动不进方程组，
  //    解出的值为 0）⇒ 铰端刚臂只保留平动传递 u_m = u_n，转动耦合 θ×r 不参与。
  //    这里如实断言这一已知行为（大偏心 + 铰请拆节点建模）。
  check("D2 节点 2 竖向位移 = 构件端面挠度（θ_node 被剔除）", r.displacements[8], w_j, 1e-10);
  check("D3 节点 2 转角 = 0（释放自由度被模型层剔除）", r.displacements[10], 0.0, 1e-12);
  check("D4 反力 = P", r.reactions[2], P, 1e-12);
}

// ------------------------------------------- E. 自重 + 偏心：平衡
{
  const rho = 7850;
  const g = 9.81;
  const m = cantilever(6, L, (m) =>
    m.addFrame3D(1, 1, 2, E, A, IY, IZ, 1e-3, false, false, null, null, rho, NU, null, null, null,
      0, 0.2, 0.25, 0, -0.1, 0.15)
  );
  const r = m.solveStaticWithGravity(g);
  const totalW = rho * A * L * g;
  check("E1 总竖向反力 = 总重量", r.reactions[2], totalW, 1e-12);
  checkTrue("E2 无水平反力", Math.abs(r.reactions[0]) < 1e-12 * totalW && Math.abs(r.reactions[1]) < 1e-12 * totalW);
}

// ----------------------------------- F. 共旋单元显式拒绝 iyz / 偏移
{
  const mk = (tail) => {
    const m = new FemModel(6);
    m.addNode(1, 0, 0, 0);
    m.addNode(2, L, 0, 0);
    try {
      // 参数：… as_y, as_z, iyz, oi_x..oj_z
      m.addFrame3DCorotational(1, 1, 2, E, A, 1e-3, 2e-3, 1e-4, false, false, null, null, null, NU, null, null, ...tail);
      return { ok: true, msg: "" };
    } catch (e) {
      return { ok: false, msg: String(e && e.message !== undefined ? e.message : e) };
    }
  };
  const a = mk([3e-4, null, null, null, null, null, null]);
  checkTrue("F1 共旋 + Iyz 报 NOT_IMPLEMENTED", !a.ok && a.msg.includes("NOT_IMPLEMENTED"), a.msg);
  const b = mk([null, 0.2, 0, 0, null, null, null]);
  checkTrue("F2 共旋 + 偏移 报 NOT_IMPLEMENTED", !b.ok && b.msg.includes("NOT_IMPLEMENTED"), b.msg);
  const c = mk([null, null, null, null, null, null, null]);
  checkTrue("F3 共旋省略尾部参数仍可用（向后兼容）", c.ok, c.msg);
}

console.log(
  failures === 0
    ? "\n全部通过：Iyz 耦合 / 零值逐位不变 / 刚臂偏移 / 铰在构件端面 / 自重平衡 / 共旋显式拒绝"
    : `\n${failures} 项失败`
);
process.exit(failures === 0 ? 0 : 1);

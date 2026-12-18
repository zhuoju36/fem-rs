// 弹性悬链线索单元 wasm 冒烟测试（node）：
//   1. Irvine 水平弹性悬链线闭式解析对拍（中点垂度、支座水平张力与竖向反力）；
//   2. setCatenaryDistributedLoad + catenaryResults + sampleCatenaryPoints；
//   3. 线性静力 / 模态等非支持路径显式报 NOT_IMPLEMENTED。

import { FemModel } from "../crates/fem-wasm/pkg/femrs.js";

let failures = 0;
function ok(name, pass, detail = "") {
  console.log(`${pass ? "ok  " : "FAIL"} ${name}${detail ? "：" + detail : ""}`);
  if (!pass) failures++;
}
const rel = (a, b) => Math.abs(a - b) / Math.max(Math.abs(b), 1e-300);

const E = 2.0e11;
const A = 1.0e-3;
const Q = 1_000.0;
const LS = 102.0;
const H_TRUE = 120_000.0;
const V_TRUE = 0.5 * Q * LS;
const L_SPAN = (2.0 * H_TRUE / Q) * Math.asinh(V_TRUE / H_TRUE) + (H_TRUE * LS) / (E * A);
const SAG_TRUE =
  (H_TRUE / Q) * (Math.hypot(V_TRUE / H_TRUE, 1.0) - 1.0) + (Q * LS * LS) / (8.0 * E * A);

const m = new FemModel(2);
m.addNode(1, 0, 0, 0);
m.addNode(2, 0.5 * L_SPAN, 0, 0);
m.addNode(3, L_SPAN, 0, 0);
m.fixNode(1, new Uint32Array([0, 1]));
m.fixNode(3, new Uint32Array([0, 1]));

m.addCatenaryCable(1, 1, 2, E, A, 0.5 * LS, 7850, 0, -Q, 0);
m.addCatenaryCableFromStrain(2, 2, 3, E, A, LS / L_SPAN - 1.0, 7850, 0, 0, 0);
m.setCatenaryDistributedLoad(2, 0, -Q, 0, true);

const res = m.solveNonlinear(10, 60, 1e-11);
ok("悬链线非线性静力收敛", res.converged);
const midUy = res.displacements[3];
ok(
  "Irvine 中点垂度精度 (<1e-9)",
  rel(-midUy, SAG_TRUE) < 1e-9,
  `actual=${(-midUy).toFixed(8)} vs analytic=${SAG_TRUE.toFixed(8)}`
);

const r1x = res.reactions[0];
const r1y = res.reactions[1];
const r3x = res.reactions[4];
const r3y = res.reactions[5];
ok(
  "支座反力与水平张力/总荷载精确平衡 (<1e-9)",
  rel(-r1x, H_TRUE) < 1e-9 &&
    rel(r3x, H_TRUE) < 1e-9 &&
    rel(r1y, V_TRUE) < 1e-9 &&
    rel(r3y, V_TRUE) < 1e-9,
  `R1=(${r1x.toFixed(2)}, ${r1y.toFixed(2)}), R3=(${r3x.toFixed(2)}, ${r3y.toFixed(2)})`
);

const cat = m.catenaryResults(res.displacements);
ok("catenaryResults 返回 2 单元且均未松弛", cat.length === 2 && !cat[0].slack && !cat[1].slack);
ok(
  "最小张力匹配水平张力 H",
  rel(cat[0].minTension, H_TRUE) < 1e-9,
  `minTension=${cat[0].minTension.toFixed(2)}`
);

const pts = m.sampleCatenaryPoints(1, res.displacements, 5);
ok(
  "sampleCatenaryPoints 5 点曲线坐标匹配中点位置",
  pts.length === 15 && Math.abs(pts[13] - midUy) < 1e-10
);

let linearRejected = false;
try {
  m.solveStatic();
} catch (e) {
  linearRejected = String(e).includes("NOT_IMPLEMENTED");
}
ok("solveStatic 对悬链线索显式报 NOT_IMPLEMENTED", linearRejected);

if (failures > 0) {
  process.exit(1);
}

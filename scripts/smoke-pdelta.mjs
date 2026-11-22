// P-Δ 二阶分析冒烟：悬臂柱轴压 + 横向力的放大系数，与 1/(1−P/P_cr) 对拍。
// 用法：node scripts/smoke-pdelta.mjs
import { createRequire } from 'node:module'
const require = createRequire(import.meta.url)
const femrs = require('../crates/fem-wasm/pkg/femrs.js')

const E = 3.0e10, I = 2.133e-3, L = 4, A = 0.16
const Pcr = (Math.PI * Math.PI * E * I) / (4 * L * L)
const H = 10000

function trial(axial) {
  const model = new femrs.FemModel(6)
  model.addNode(1, 0, 0, 0)
  model.addNode(2, 0, 0, L)
  model.addFrame3D(1, 1, 2, E, A, I, I, 2 * I, false, false, undefined, undefined, 2500, 0.2,
    undefined, undefined, 0, 0, 0, 0, 0, 0, 0)
  model.fixNode(1, [0, 1, 2, 3, 4, 5])
  model.addLoad(2, 0, H)
  model.addLoad(2, 2, -axial)
  const lin = model.solveStatic()
  const pd = model.solvePDelta(0, 1e-10)
  return { lin: lin.displacements[6], pd: pd.displacements[6], it: pd.iterations, conv: pd.converged, near: pd.nearCritical }
}

let failures = 0
const check = (label, ok, detail) => {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${label}${detail ? `: ${detail}` : ''}`)
  if (!ok) failures += 1
}

console.log(`P_cr = ${Pcr.toExponential(4)} N\n`)
for (const f of [0, 0.2, 0.5, 0.9]) {
  const r = trial(f * Pcr)
  const ratio = r.pd / r.lin
  const theory = 1 / (1 - f)
  const err = Math.abs(ratio - theory) / theory
  // 判据随 P/P_cr 递增放宽：放大系数本身是近似（1/(1−P/P_cr) 是连续梁的解析式，
  // 有限元 P-Δ 用离散 K_g），越接近临界相对误差越大。P/P_cr → 0 时必须几乎精确。
  const limit = f <= 0.2 ? 0.01 : f <= 0.5 ? 0.01 : 0.05
  check(`P/P_cr=${f} 放大系数 ${ratio.toFixed(4)} vs ${theory.toFixed(4)}（误差 ${(err * 100).toFixed(2)}% ≤ ${limit * 100}%，${r.it} 轮）`, err < limit)
}

const over = trial(1.05 * Pcr)
check('P=1.05·P_cr 不收敛且 nearCritical=true', over.conv === false && over.near === true,
  `conv=${over.conv} near=${over.near}`)

console.log(failures === 0 ? '\n全部通过' : `\n${failures} 项失败`)
process.exit(failures === 0 ? 0 : 1)

/**
 * femrs TypeScript 调用示例。
 *
 * 目标 API 形态（v1.0 冻结后的样子）：
 *   - 批量建模型：一次传入坐标/连接数组，避免上万次跨界调用
 *   - 求解返回 Float64Array，零解析开销
 *   - 错误带稳定错误码，可判别处理
 */
import init, { FemModel } from "femrs";

async function main() {
  await init();

  // ---- 两跨门式刚架：框架单元 + 自重 + 整体平衡 -------------------------
  const E = 200e9, A = 0.01, I = 1e-3, RHO = 2500, G = 9.81;
  const H = 4.0, S = 5.0;

  const f = new FemModel(3); // 2D 框架：u, v, θz
  const nodes: [number, number][] = [
    [0, 0], [S, 0], [2 * S, 0],
    [0, H], [S, H], [2 * S, H],
  ];
  nodes.forEach(([x, y], i) => f.addNode(i + 1, x, y, 0));

  // 立柱 1-4、2-5、3-6；横梁 4-5、5-6
  const members: [number, number][] = [[1, 4], [2, 5], [3, 6], [4, 5], [5, 6]];
  members.forEach(([n1, n2], k) => {
    // id, n1, n2, E, A, I, hinge1, hinge2, udl, density
    f.addFrame2D(k + 1, n1, n2, E, A, I, false, false, undefined, RHO);
  });
  // 柱脚固结
  [1, 2, 3].forEach((n) => f.fixNode(n, [0, 1, 2]));

  const res = f.solveStaticWithGravity(G);

  let sumRy = 0, sumRx = 0;
  for (let i = 0; i < res.nDofs; i++) {
    if (i % 3 === 1) sumRy += res.reactions[i];
    if (i % 3 === 0) sumRx += res.reactions[i];
  }
  const totalWeight = RHO * A * (3 * H + 2 * S) * G;
  console.log(`门式刚架 ΣRy = ${sumRy.toFixed(3)} N，总重量 = ${totalWeight.toFixed(3)} N`);
  console.log(`整体平衡相对误差 = ${Math.abs(sumRy - totalWeight) / totalWeight}`);
  console.log(`ΣRx = ${sumRx.toExponential(3)} N（应为 0）`);

  // ---- 单杆受拉：与解析解对照 -------------------------------------------
  const m = new FemModel(1); // ndf = 1 → 一维模型
  m.addNode(1, 0, 0, 0);
  m.addNode(2, 5, 0, 0);
  m.addTruss(1, 1, 2, 200e9, 0.01); // id, n1, n2, E, A
  m.fixNode(1, [0]);
  m.addLoad(2, 0, 1000); // node, comp, value

  const r = m.solveStatic();
  const u = r.displacements[1];
  const analytic = (1000 * 5) / (200e9 * 0.01);
  console.log(`节点2 位移 = ${u.toExponential(6)} m，解析解 = ${analytic.toExponential(6)} m`);
  console.log(`相对误差 = ${(Math.abs(u - analytic) / analytic).toExponential(3)}`);
  console.log(`节点1 反力 = ${r.reactions[0].toFixed(6)} N（应为 -1000）`);

  // ---- 大模型：应改用批量接口（v1.0 API 规划中） --------------------------
  // const coords = new Float64Array([...]);   // [x0,y0,z0, x1,y1,z1, ...]
  // const conn   = new Uint32Array([...]);     // [n0,n1, n1,n2, ...]
  // m.setNodes(coords, 3);
  // m.setElements(conn, 3, { type: "truss", material: 0, area: 0.01 });
}

main().catch((e) => {
  console.error("求解失败：", e);
  process.exit(1);
});

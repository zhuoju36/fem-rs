# 覆盖率报告（femrs）

> 数据截至 **2026-11-28**，由 `cargo tarpaulin --workspace` 在本机生成。
> 原始报告（HTML / LCOV / JSON）在 `coverage/`，属构建产物，默认不提交。

## 结果

| 指标 | 数值 |
|---|---|
| 行覆盖 | **89.42%**（29,632 / 33,137） |
| 测试 | `cargo test --workspace` **656 passed / 2 ignored** |

## 重新生成

```bash
# 首次安装（不需要 pkg-config/OpenSSL）
cargo install cargo-tarpaulin --locked --no-default-features

# 在仓库根目录
./scripts/coverage.sh
# 或
cargo tarpaulin --workspace --out Json --out Lcov --out Html --output-dir coverage
```

打开 `coverage/tarpaulin-report.html` 查看逐文件明细。

## 说明

- 覆盖率是**本机实测**，不是 CI 门禁；新增代码后请重新生成再更新 README 徽章；
- `fem-wasm/src/lib.rs` 在原生测试下只有 **152/1293**（11.7%）：wasm 导出/边界代码需要
  wasm 目标测试才能覆盖；核心数值代码主要在 `fem-core` / `fem-linalg`；
- 2 个 ignored 是 `fem-linalg` 的 doctest 示例（`SparseSolver` / `AmgSolver` 用法），
  不是跳过的单元测试；
- 测试数来自 `cargo test --workspace`（656 passed / 2 ignored doctest）。

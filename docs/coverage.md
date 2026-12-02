# 覆盖率报告（fem-rs）

> 原始报告（HTML / LCOV / JSON）输出到 `coverage/`，属构建产物，默认不提交。

## 当前状态

| 指标 | 数值 |
|---|---|
| 行覆盖 | 待本机 Rust 环境运行 `cargo tarpaulin --workspace` 实测后填入 |
| 单元测试 | `cargo test --workspace` **656 passed / 2 ignored**（基线 `9947214`） |
| WASM 冒烟 | `scripts/smoke-*.mjs`（30 个 Node.js WASM 端到端冒烟脚本） |

## 重新生成

```bash
# 首次安装（不需要 pkg-config / OpenSSL）
cargo install cargo-tarpaulin --locked --no-default-features

# 在仓库根目录
./scripts/coverage.sh
# 或
cargo tarpaulin --workspace --out Json --out Lcov --out Html --output-dir coverage
```

打开 `coverage/tarpaulin-report.html` 查看逐文件明细，并将最新行覆盖率更新至 `README.md` 顶部徽章。

## 说明

- 覆盖率以**本机实测**为准，绝不估算或编造；新增核心特性后请重新生成并更新 `README.md` 徽章；
- `crates/fem-wasm/src/lib.rs` 中仅面向 `wasm32` 的绑定胶水代码在原生 tarpaulin 下不计入命中，由 `scripts/smoke-*.mjs` 在 Node.js WASM 环境中端到端验证。

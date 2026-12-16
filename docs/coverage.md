# 覆盖率报告（fem-rs）

> 原始报告（HTML / LCOV / JSON）输出到 `coverage/`，属构建产物，默认不提交。

## 当前状态

| 指标 | 数值 |
|---|---|
| 行覆盖 | 由 GitHub Actions `coverage` job（`cargo-llvm-cov --workspace`）每次推送 / PR 自动生成并汇总到 Job Summary，同时打包产物 `femrs-coverage`（`lcov.info`、`coverage.json`、`html/`、`summary.txt`）；实测后也可填入 `README.md` 顶部徽章 |
| 单元测试 | `cargo test --workspace` **737 passed / 0 ignored** |
| WASM 绑定测试 | `crates/fem-wasm`：19 个原生 `#[test]` + 13 个 `wasm32` `#[wasm_bindgen_test]`（`wasm-bindgen-test-runner`） |
| WASM 冒烟 | `scripts/smoke-*.mjs`（32 个 Node.js WASM 端到端冒烟脚本） |

## CI 自动覆盖率与徽章更新

[`.github/workflows/ci.yml`](../.github/workflows/ci.yml) 中的 `coverage` job 会在每次推送到 `main`、PR 或手动 `workflow_dispatch` 时运行：

1. 安装 `llvm-tools-preview` 与 `cargo-llvm-cov`；
2. 执行 `cargo llvm-cov --workspace` 生成 `lcov.info`、`coverage.json`、`html/` 与 `summary.txt`；
3. 将汇总表写入 GitHub Actions Job Summary，并上传 `femrs-coverage` 工件（保留 14 天）；
4. 当运行分支为 `main`（非 PR）时，通过 [`scripts/generate-badges.mjs`](../scripts/generate-badges.mjs) 生成 `coverage.json` 与 `tests.json` 并自动更新孤立分支 `badges`，供 `README.md` / `README.en.md` 顶部 Shields.io 徽章实时读取（不污染 `main` 提交历史）。

## 本地生成（可选）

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
- `crates/fem-wasm/src/lib.rs` 中仅面向 `wasm32` 的绑定胶水代码在原生 tarpaulin 下不计入命中，由 `cargo test -p fem-wasm --target wasm32-unknown-unknown`（`wasm-bindgen-test-runner`）与 `scripts/smoke-*.mjs` 在 Node.js WASM 环境中端到端验证。

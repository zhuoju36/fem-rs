#!/usr/bin/env bash
set -euo pipefail

# 生成 fem-rs 工作区覆盖率报告（输出到 coverage/，不提交到 git）
# 依赖：cargo install cargo-tarpaulin --locked --no-default-features
cargo tarpaulin \
  --workspace \
  --out Json \
  --out Lcov \
  --out Html \
  --output-dir coverage

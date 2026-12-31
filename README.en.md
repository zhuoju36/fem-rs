# fem-rs

[简体中文](README.md) | English

[![CI](https://github.com/zhuoju36/fem-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/zhuoju36/fem-rs/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/zhuoju36/fem-rs/badges/coverage.json)](docs/coverage.md)
[![tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/zhuoju36/fem-rs/badges/tests.json)](#test-cases--benchmark-verification)

**High-Performance Pure-Rust Structural FEM Kernel → Native Sidecar / WebAssembly → TypeScript**

> **Performance Highlights (Pure Rust, Zero C/Fortran Dependencies — Outperforming Official C++ OpenSees 3.8.0)**:
> - **67,500-DOF 2D Frame Static**: **220–258 ms** pure solve (**344 ms** including full 44,700-element end-force & reaction recovery), **99.3 MB** peak RSS — **2.8×–4.4× faster** and **38%–58% less RAM** than OpenSees 3.8.0's fastest solver `SparseSYM` (`969 ms / 161 MB`);
> - **21,600-DOF 3D Space Frame Static**: **50–68 ms** pure solve (**91 ms** with full end forces), **28.0 MB** peak RSS — **3.2×–5.8× faster** and **62.5% less RAM** than OpenSees `SparseSYM` (`291 ms / 74.7 MB`);
> - **10,800-DOF Modal Analysis (10 modes)**: **395 ms** vs OpenSees ARPACK `671 ms` (**1.7× faster**, 8-digit frequency match);
> - **500-Step Newmark-β Transient Dynamics**: **73 ms** vs OpenSees `SparseSYM -factorOnce` `542 ms` (**7.4× faster**, 11-digit displacement match).
> - See **[Performance & OpenSees 3.8.0 Benchmarks](#performance--opensees-380-benchmarks)** below with one-command reproduction scripts.

Supported today: **Truss / 2D Frame / 3D Space Frame / Planar Elements (`Quad4`, `Tri3`) / Solid Elements (`Hex8`, `Tet4`)**,
**Linear Static · Modal Analysis · Transient Dynamics (Newmark) · Nonlinear Transient (HHT-α + Newton) · Steady-State Harmonic · Material Nonlinearity (1D, 3D J2, Link constitutive laws) · Geometric Nonlinearity (Corotational / Total Lagrangian) · Arc-Length · P-Δ · Staged Construction · Eigenvalue Buckling**,
covering **bars, catenary cables, frames, planar continua, solids, plates, and shells**,
with end releases (**6 independent flags per end on `frame3d`, 12 total**; see [docs/frame3d-releases.md](./docs/frame3d-releases.md)), distributed loads, self-weight, prescribed displacements (support settlements), **nodal spring supports**, **Links (extended linear + nonlinear: multi-linear elastic/plastic, gap, hook, damper, Wen, rubber/friction isolators)**, lumped masses, and a built-in **Supernodal Left-Looking `LDLᵀ` + Quotient-Graph AMD** solver plus **multi-case linear static batch solving** (one factorization, multi-column RHS: WASM `FemStaticBatch` / sidecar `solve.batch`, see [ADR-0003](./docs/adr/0003-linear-multi-rhs-batch.md)) — serving both as a high-speed native calculation engine and a lean WebAssembly kernel for in-browser 100k-DOF analysis (see [ADR-0002](./docs/adr/0002-link-suite-and-nonlinear-dynamics.md)).

A tightly scoped structural finite-element kernel written in Rust, compilable to WebAssembly for direct JS/TS invocation as well as native high-performance execution.

> See **[ROADMAP.md](./ROADMAP.md)** for full design details, milestones, acceptance criteria, and the risk register.

---

## Feasibility & High-Performance Architecture

1. **Pure-Rust supernodal sparse direct solver with zero C/Fortran dependencies.**
   - `fem-linalg` implements a native Rust **Supernodal Left-Looking `LDLᵀ`** factorization paired with **Quotient-Graph Approximate Minimum Degree (AMD)** ordering (supervariable merging + assembly-tree postordering), sharing `u32` row indices per supernode, scattering directly into `l_val` with zero matrix copy, and executing 4-column unrolled contiguous SIMD block updates for both SPD and symmetric indefinite tangent systems.
   - General unsymmetric sparse LU and AMG iterative solvers are provided by pure-Rust [`algebra_linear`](https://crates.io/crates/algebra_linear) 2.1.1, compiling identically for both native and `wasm32`.

2. **Symbolic reuse, zero-copy assembly, and zero-dependency native parallelism.**
   - `LdltSymbolic` caches elimination trees, supernode structure, and CSC→`l_val` scatter maps across nonlinear Newton, arc-length, staged construction, and P-Δ iterations.
   - Zero-copy bucket-sorted CSC assembly (`CooAssembler::into_csc`) with lower-triangle direct assembly eliminates intermediate memory overhead; modal and buckling subspace iteration parallelize multi-RHS triangular solves and sparse matvecs via zero-dependency `std::thread::scope` on native while keeping `wasm32` completely dependency-free.

3. **`f64` on `wasm32` is strictly IEEE 754** — no x87 extended precision, no FMA contraction, and no vectorized reordering → **bit-exact reproducible results**, making it an even cleaner regression baseline than native x86.

## Reliability

1. Rigorously cross-checked against mature open-source solvers (such as OpenSees).
2. Modern CI build pipeline with automated test quality gates.
3. Validated against an extensive suite of classical analytical and benchmark problems.

## Repository Layout

```
femrs/
├── crates/
│   ├── fem-core/     # Kernel: model, elements (truss/2D & 3D frame/shell/solid), release condensation, assembly, analysis
│   ├── fem-linalg/   # algebra_linear adapter layer (sparse LU / LDL^T / eigendecomposition)
│   ├── fem-wasm/     # wasm-bindgen bindings
│   └── fem-cli/      # Native CLI: self-checks, benchmarks, OpenSees reference comparison
├── examples/ts-app/  # TypeScript usage example
└── ROADMAP.md        # Project roadmap
```

## Quick Start

> For users in China where `static.rust-lang.org` and `index.crates.io` may time out:
> ```bash
> export RUSTUP_DIST_SERVER=https://mirrors.tuna.tsinghua.edu.cn/rustup
> export RUSTUP_UPDATE_ROOT=https://mirrors.tuna.tsinghua.edu.cn/rustup/rustup
> # Configure sparse index in ~/.cargo/config.toml:
> #   [source.crates-io] replace-with = "tuna"
> #   [source.tuna] registry = "sparse+https://mirrors.tuna.tsinghua.edu.cn/crates.io-index/"
> ```

```bash
# Dependencies
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
rustup target add wasm32-unknown-unknown
cargo install wasm-bindgen-cli --version 0.2.130 --locked
cargo install wasm-pack --locked

# Native checks
cargo test --workspace
cargo run -p fem-cli

# WASM
cargo test -p fem-wasm --target wasm32-unknown-unknown   # Run WASM tests in Node.js
wasm-pack build crates/fem-wasm --target web --release     # Build .wasm (currently 233 KB)
```

## Test Cases & Benchmark Verification

Current workspace automated test baseline: `cargo test --workspace` **1037 passed / 0 ignored**, plus `fem-wasm` `wasm32` tests (`cargo test -p fem-wasm --target wasm32-unknown-unknown`: 21 wasm32 tests) and **32** Node.js WASM end-to-end smoke scripts (`scripts/smoke-*.mjs`). Below is a summary of representative analytical and reference benchmarks across analysis paths and element families:

### 1. Linear Static, Frame End Releases, Springs, Prescribed Displacements & Links

| Benchmark | Analytical / Reference Solution | Measured Result / Error | Notes |
|---|---|---|---|
| Truss / 2D & 3D Frame (8 classical benchmarks) | Euler–Bernoulli / Timoshenko deflections & internal forces | All passed, global equilibrium `ΣR + ΣF = 0` | Includes distributed, self-weight & point loads |
| `Frame3D` 12-switch end releases (incl. cantilever release) | Timoshenko deflection, released end force = 0 | Released forces identically 0; displacements match analytical | See [docs/frame3d-releases.md](./docs/frame3d-releases.md) |
| Axial bar fixed at one end, prescribed displacement `δ` | Reaction `R = -EAδ/L` | Relative error **< 1e-12** | Prescribed displacement & reaction sign convention |
| Two-span continuous beam with center settlement `δ` | Center support reaction `R = -6EIδ/L³` | Relative error **< 1e-10** | Support settlement static verification |
| Cantilever tip vertical spring under load `P` | Tip displacement `P/(k + 3EI/L³)` | Relative error **< 1e-10** | Nodal spring stiffness & reaction check |
| Zero-length `Link` (`k3 = k` translational / `k6 = kθ` rotational) | Equivalent to nodal spring; `T = kθ·Δθ` | Relative error **< 1e-14** | 12-component end force equilibrium |
| Beam + tip spring + center support settlement | Linear superposition principle | Component-wise **< 1e-12** | Combined boundary condition verification |
| Nonlinear `frame3d` + uniform heating (free expansion) | `u = α·ΔT·L = 1.2e-3 m` | `1.200000000e-3 m` (relative error **0**) | See [docs/audit-nonlinear-load-double-counting.md](./docs/audit-nonlinear-load-double-counting.md) |

### 2. Plate/Shell and Pure Plate / Pure Membrane Elements (Quad MITC4/Q4 & Tri DKT/CST)

| Benchmark | Analytical / Reference Solution | Measured Result / Error | Notes |
|---|---|---|---|
| Simply supported square plate under uniform load (`Shell4` MITC4) | Navier solution `0.00406 qL⁴/D` | **< 6%** (free of shear locking) | General thick/thin quad shell |
| Simply supported square plate under uniform load (`plate3` DKT, n=8) | Navier solution `0.00406 qL⁴/D` | **0.90%** | Triangular plate element |
| Cantilever plate strip (`Shell4` / `plate3`) | Analytical beam-plate solution | `Shell4` **< 5%**; `plate3` **0.84%** | Bending convergence check |
| Inclined pure plate (normal `(1,1,1)/√3`, 4×4 / 10×10) | Matches horizontal reference model | 4×4 rel. diff **0**; 10×10 rel. diff **3.53e-13** | Auto nodal local basis on inclined surfaces ([docs/plate-membrane.md](./docs/plate-membrane.md)) |
| Inclined pure plate first 6 modal frequencies vs horizontal ref | `f1 = 9.269478794 Hz` | **< 1e-8** (mode shapes rotated back to global) | Inclined dynamic consistency |
| Inclined pure membrane in-plane displacements vs horizontal ref | Matches per-node in local coordinates | `max|Δ| = 1.016e-20` | Auto out-of-plane DOF constraint |
| Pure membrane uniform heating `Δt = 30 K` (fully constrained) | `σ = -EαΔt/(1-ν) = -1.028571e8 Pa` | Relative error **1.45e-16** | Membrane thermal stress benchmark |
| Plate / membrane rigid-body rotation (4 arbitrary axes/angles, incl. 143°) | Zero internal force | `max|f| ≤ 1e-9·‖K‖·|u|` | Corotational frame objectivity check |
| Cantilever strip large deflection: corotational vs linear (16 segments) | Distinct geometric nonlinearity | Linear `-1.859093` → Corotational `-1.976929` (**+6.34%**); inclined/vertical vs horizontal **< 1e-7** | `plate4_corotational` / `plate3_corotational` |

### 3. Continuum & 3D Solid Elements (`Quad4` / `Tri3` / `Hex8` / `Tet4` / `Hex8TL` / `Hex8J2`)

| Benchmark | Analytical / Reference Solution | Measured Result / Error | Notes |
|---|---|---|---|
| `Quad4` / `Tri3` / `Hex8` / `Tet4` Patch Test | Distorted mesh reproduces constant strain field exactly | **Exact pass** | Element completeness & compatibility |
| `Hex8TL` 30° rigid-body rotation (Total Lagrangian) | Zero internal force | `max|R| = 1.0e-5 N` (vs linear `4.8e10 N`) | Large-rotation objectivity ([docs/solid-elements.md](./docs/solid-elements.md)) |
| `Hex8TL` uniaxial finite strain & variational consistency | `(1+ε)·S_zz·A`; internal force = energy gradient, tangent = force FD | Uniaxial analytical **< 1e-12**; gradient/tangent **< 1e-8** | Full `B = B_L + B_NL` |
| `Hex8TL` cantilever large deflection (`PL²/EI = 3`) vs Elastica | `w = 6.032534 m` | `nx=8/12/16` convergence order `p=1.50`, Richardson extrapolation **6.032534 m (0.00%)** | Geometrically nonlinear solid benchmark |
| `Hex8` / `Tet4` surface pressure (cube at 1 MPa) | Resultant `q·A`, reaction `-1.000000e6 N` | Relative error **1.2e-16**, `σxx = 1 MPa` | All 6 hex faces & 4 tet faces |
| `Hex8` / `Tet4` uniform thermal load (free / uniaxial / constrained) | Free zero stress; uniaxial `-EαΔt`; constrained `-EαΔt/(1-2ν)` | Displacement **< 1e-10**; uniaxial `-9.60e7 Pa`, constrained `-1.50e8 Pa` | Solid thermoelastic verification |
| Solid-to-beam rigid link (`addRigidLink` MPC) | Matches continuous beam component-by-component, `M = P·L/2 = 5.000e5 N·m` | Displacement diff **0**, deflection error **0%** | Mixed-DOF coupling |

### 4. Geometric Nonlinearity, Arc-Length & Material Nonlinearity (1D & 3D J2 Plasticity)

| Benchmark | Analytical / Reference Solution | Measured Result / Error | Notes |
|---|---|---|---|
| `TrussCorotational` von Mises truss | Exact analytical equilibrium (43% geometric effect) | Equilibrium **< 1e-8**, analytical vs numerical tangent **< 1e-5** | Large-displacement corotational truss |
| 2D / 3D corotational beam-column pure bending (`θ = 1 rad`) | Circular arc with exact curvature `M/EI` | 60° / 0.6 rad rigid zero force; exact circular arc | 2D / 3D large-rotation beam-column |
| Arc-length (Crisfield) `Hex8TL` 30 steps | Matches nonlinear static solution at `λ = 1` | `w = 1.907021 m` vs `1.911014 m` (**0.2%**) | Path-following past `λ = 1` |
| `TrussPlastic` 1D isotropic-hardening bar | Analytical elastoplastic displacement | Relative error **< 1e-8** | Newton increment + auto bisection |
| `Hex8J2` uniaxial perfect plasticity / linear hardening | `σ = fy` / `σ = E(fy+Hε)/(E+H)` | Perfect plasticity **5e-16**; hardening **2e-16** | Radial return mapping + consistent tangent |
| `Hex8J2` tension–unload–compression cycle (`5e-3 → 3e-3 → -5e-3`) | Elastic unload slope `E`, constant `εp`, reverse yield | Unloading **1e-15**; reverse `σ`/`εp` **1e-15 / 8e-16** | Plastic strain tensor update + bit-exact rollback |
| `Hex8J2` cantilever solid plasticity (`2.0·P_lim`) | Clear plastic softening + monotonic mesh convergence | Fine mesh `w = 0.2623 m` vs elastic `0.1399 m` (**+87%**) | See [docs/solid-elements.md](./docs/solid-elements.md) |

### 4b. Orthotropic Materials Across 1D / 2D / 3D Elements

* **Constitutive Models**: `Orthotropic2D` (4 in-plane constants + explicit out-of-plane `e3/nu13/nu23` for plane strain + `[alpha1, alpha2]`, arbitrary angle rotation), `Orthotropic3D` (9 independent elastic constants + Sylvester positive-definiteness check + `[alpha1, alpha2, alpha3]`, arbitrary Euler / orthonormal basis `mat_axes` transformation), and `BimodularElastic1D` (asymmetric tension/compression 1D modulus).
* **Element Support**: 1D (`Frame3D` decoupled `G_y / G_z / G_torsion`, `Frame3DCorotational`, `TrussPlastic` bimodular), 2D (`Quad4` / `Tri3` / `Shell4` MITC4 with decoupled `(G13, G23)` & full `D16/D26` bending-twist coupling / `Shell3` / `Plate*` / `Membrane*` / `TensionMembrane4` + corotational shells/plates/membranes), and 3D (`Hex8` / `Tet4` / `Hex8TL` + rotated local stress recovery).
* **JS/TS & Sidecar Bindings**: `fem-wasm` exposes `addTrussBimodular`, `setFrame3DOrthoShear`, `setElementShearModulus`, `setElementOrthotropic2D`, `setElementOrthotropic3D`; `femrs --sidecar` NDJSON accepts `ortho`, `gY`/`gZ`/`gTorsion`, `quad4`/`tri3`/`hex8`/`tet4` specs.

### 4c. Elastic Catenary Cable Element (`CatenaryCable`, ADR-0001)

* **Element Formulation**: 2D/3D exact elastic catenary cable element ([`docs/adr/0001-catenary-cable-element.md`](./docs/adr/0001-catenary-cable-element.md)) supporting global proportional distributed loads (`distributed_load`) and constant dead loads (`dead_load`) along unstressed arc length `L_s`, local damped-Newton compatibility solving, analytical flexibility inversion consistent tangent `K_t = J⁻¹`, zero-load straight taut/slack degeneration, and curve sampling (`sample_points`).
* **Verification**: Matches Irvine closed-form elastic catenary horizontal tension & midspan sag (`< 1e-10`), 3D central-difference tangent check (`< 1e-7`), monotonic convergence of 4/16/64 straight `Cable` segments toward a single `CatenaryCable` (`< 1e-3`), and global equilibrium `ΣR + ΣF + ΣW = 0`.
* **JS/TS & Sidecar Bindings**: `fem-wasm` exposes `addCatenaryCable`, `addCatenaryCableFromStrain`, `setCatenaryDistributedLoad`, `catenaryResults`, and `sampleCatenaryPoints`; `femrs --sidecar` protocol v2 exposes matching ops and `query(kind="catenary")`.
* **Staged construction**: `CatenaryCable` can be activated stage by stage in nonlinear construction stages. At birth the unstressed length is rebased to the actual installed chord, and stage gravity is applied as a constant distributed dead load along the unstressed arc (`StagedFemModel.addCatenaryCable*` / `setCatenaryDistributedLoad`). Stage end forces are exported with the staged result; the native sidecar staged program does not support catenary yet.

### 5. Modal, Buckling & Transient Dynamics (Newmark-β)

| Benchmark | Analytical / Reference Solution | Measured Result / Error | Notes |
|---|---|---|---|
| Modal analysis (SDOF / cantilever / simply supported / axial bar) | Analytical frequencies `ω = √(k/m)` etc. | SDOF **1e-10**; continuum/frame **2–3%** | Subspace iteration + static condensation of massless DOFs |
| Eigenvalue buckling (pinned / cantilever / 3D frame column / square plate) | `π²EI/L²`, `π²EI/(4L²)`, `4π²D/L²` | Pinned column **< 2%**; plate & 3D column pass; pure tension rejects explicitly | Continues from static / combo / nonlinear stress state |
| Newmark-β transient dynamics (SDOF step & damped decay) | Analytical step response & Rayleigh damping envelope | Matches analytical; undamped energy drift **< 1e-6** | Average acceleration + constant/linear/harmonic histories |

### 6. WASM Performance Baseline & Regression Stability

| Benchmark / Metric | Model Scale | Measured Time (Browser WASM) | Notes |
|---|---|---|---|
| 1D / 2D truss grid linear static | **100,000 DOF** | **1.2 s** | Fill-in ~1.33, wasm/native ratio 0.65–1.68× |
| 2D frame grid (symmetric sparse LDLᵀ) | **30,000 DOF** | **16 s** (~2.6 s for 10k DOF) | **2.5–3.6×** speedup over sparse LU |
| 3D space frame grid (symmetric sparse LDLᵀ) | **9,600 DOF** | **1.1 s** (~0.8 s for 5k DOF) | See [PERF.md](./PERF.md) |
| Legacy model bit-exact regression (WASM & Native) | 7 shell + 8 solid legacy hashes | **0 bit diff** vs `2bcfd0f` | Strict IEEE 754 reproducibility |

## Performance & OpenSees 3.8.0 Benchmarks

![fem-rs vs OpenSees 3.8.0 Benchmark](docs/images/benchmark-vs-opensees.png)

Measured on the same machine (AMD EPYC 9754 2 vCPU, Linux x86_64) using identical meshes, sections, boundary conditions, and loads, comparing `fem-rs` (`--profile release-native`, Supernodal `LDLᵀ` + Quotient-Graph AMD) against official **OpenSees 3.8.0** (C++ engine invoked via external `openseespy`, timing **C++ solve calls only** and excluding Python model-construction loops). Every benchmark compares `fem-rs` against **OpenSees's fastest solver** (`SparseSYM` / `UmfPack` / `Mumps` / `BandSPD`):

### 1. Linear Static Analysis (Speed & Peak RSS)

> Note: `fem-rs` "Total" time includes **full element end-force + reaction recovery** (44,700 elements on `frame-grid 150`); OpenSees `analyze(1)` computes nodal displacements only, corresponding to `fem-rs` "Pure Solve (`asm+sym+num`)".

| Case | DOFs | Accuracy Match | `fem-rs` Pure / Total | OpenSees 3.8 Fastest | OpenSees `UmfPack` | Speedup vs Fastest |
|---|---:|---|---:|---:|---:|---:|
| `truss-chain 100k` | 100,000 | 9 digits | 88.7 / **256.6 ms** | 287.7 ms (`BandSPD`) | 445.0 ms | **1.1× (Pure 3.2×)** |
| `truss-grid 150` | 45,000 | 11 digits | 32.8 / **82.9 ms** | 355.7 ms (`SparseSYM`) | 412.1 ms | **4.3× (Pure 10.8×)** |
| `frame-grid 50` | 7,500 | 11 digits | 11.9 / **18.4 ms** | 35.5 ms (`SparseSYM`) | 48.4 ms | **1.9× (Pure 3.0×)** |
| `frame-grid 100` | 30,000 | 11 digits | 72.0 / **99.3 ms** | 273.3 ms (`SparseSYM`) | 390.8 ms | **2.8× (Pure 3.8×)** |
| **`frame-grid 150`** | **67,500** | **11 digits** | **258.4 / 344.1 ms** | **968.6 ms** (`SparseSYM`) | 1,299.3 ms (`Mumps` 1,224 ms) | **2.8× (Pure 3.7×)** |
| `frame3d-grid 40` | 9,600 | 9 digits | 24.1 / **34.9 ms** | 89.3 ms (`SparseSYM`) | 121.8 ms (`Mumps` 148 ms) | **2.6× (Pure 3.7×)** |
| **`frame3d-grid 60`** | **21,600** | **9 digits** | **67.5 / 91.3 ms** | **291.4 ms** (`SparseSYM`) | 432.6 ms (`Mumps` 458 ms) | **3.2× (Pure 4.3×)** |

**Isolated-Process Peak Memory (VmHWM / RSS):**

| Case | `fem-rs` | OpenSees `SparseSYM` | OpenSees `Mumps` | OpenSees `UmfPack` | RAM Saved |
|---|---:|---:|---:|---:|---:|
| **`frame-grid 150`** (67.5k DOF) | **99.3 MB** | 161.1 MB | 222.7 MB | 234.2 MB | **-38.4% to -57.6%** |
| **`frame3d-grid 60`** (21.6k DOF) | **28.0 MB** | 74.7 MB | — | 96.0 MB | **-62.5% to -70.8%** |

### 2. Modal, Corotational Nonlinear & Newmark-β Transient Dynamics

| Analysis & Case | Accuracy Match | `fem-rs` | OpenSees 3.8 Fastest | Speedup |
|---|---|---:|---:|---:|
| **Modal (10 modes)** `frame-grid 40` (4,800 DOF) | `f₁/f₅/f₁₀` **8 digits** | **165.2 ms** | 169.9 ms (`eigen`) | **1.03×** |
| **Modal (10 modes)** `frame-grid 60` (10,800 DOF) | `f₁/f₅/f₁₀` **8 digits** | **394.6 ms** | 671.1 ms (`eigen`) | **1.70×** |
| **Corotational NL** `10×15` frame (20 steps / 60 it) | Roof disp `~1.5e-5` | **39.7 ms** | 47.5 ms (`SparseSYM`) / 88.8 ms (`UmfPack`) | **1.20×** (vs UmfPack **2.24×**) |
| **Corotational NL** `15×20` frame (20 steps / 60 it) | Roof disp `~1.3e-5` | **87.6 ms** | 99.7 ms (`SparseSYM`) / 189.3 ms (`UmfPack`) | **1.14×** (vs UmfPack **2.16×**) |
| **Newmark-β** `frame-grid 25` (500 steps) | Final disp **11 digits** | **73.4 ms** | 541.5 ms (`SparseSYM -factorOnce`) | **7.4×** (vs default **27.4×**) |
| **Newmark-β** `frame-grid 40` (200 steps) | Final disp **11 digits** | **95.1 ms** | 652.1 ms (`SparseSYM -factorOnce`) | **6.9×** (vs default **30.0×**) |

### Reproduction (Zero OpenSees Source Included)

```bash
# 1) Run fem-rs native benchmark suite (crates/fem-cli/examples/bench_compare.rs)
cargo run -p fem-cli --profile release-native --example bench_compare -- all
cargo run -p fem-cli --profile release-native --example bench_compare -- rss_fg150
cargo run -p fem-cli --profile release-native --example bench_compare -- rss_f3d60

# 2) (Optional) Install openseespy in an isolated venv and run scripts/bench-compare-opensees.py
python3 -m venv .venv && .venv/bin/pip install openseespy
.venv/bin/python scripts/bench-compare-opensees.py all
.venv/bin/python scripts/bench-compare-opensees.py rss_fg150 SparseSYM
```

**Browser WASM**: The exact same pure-Rust Supernodal `LDLᵀ` and Quotient-Graph AMD ordering compile directly to `wasm32` (with `[profile.release]` kept at `opt-level = "z"` for compact bundle size). See [PERF.md](./PERF.md) for historical notes.

## License

This project is open-sourced under the **[MIT License](LICENSE)**.

All code is independently implemented and contains no code from other open-source projects. Finite-element formulations follow standard published textbooks (Hughes / Taylor & McKenna / Bathe).

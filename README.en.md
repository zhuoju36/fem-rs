# fem-rs

[简体中文](README.md) | English

[![CI](https://github.com/zhuoju36/fem-rs/actions/workflows/ci.yml/badge.svg)](https://github.com/zhuoju36/fem-rs/actions/workflows/ci.yml)
[![license](https://img.shields.io/badge/license-MIT-blue)](LICENSE)
[![coverage](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/zhuoju36/fem-rs/badges/coverage.json)](docs/coverage.md)
[![tests](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/zhuoju36/fem-rs/badges/tests.json)](#test-cases--benchmark-verification)

**Rust Structural Finite Element Kernel → WASM → TypeScript**

Supported today: **Truss / 2D Frame / 3D Space Frame / Planar Elements (`Quad4`, `Tri3`) / Solid Elements (`Hex8`, `Tet4`)**,
**Linear Static · Modal Analysis · Transient Dynamics (Newmark) · Material Nonlinearity (1D & 3D J2 Plasticity) · Geometric Nonlinearity (Corotational / Total Lagrangian) · Eigenvalue Buckling**,
covering **bars, frames, planar continua, solids, plates, and shells**,
with end releases (**6 independent flags per end on `frame3d`, 12 total**; see [docs/frame3d-releases.md](./docs/frame3d-releases.md)), distributed loads, self-weight, prescribed displacements (support settlements), **nodal spring supports**, **linear links**, lumped masses, and four solvers — capable of running 100k-DOF static analysis directly inside the browser.

A tightly scoped structural finite-element kernel written in Rust, compilable to WebAssembly for direct JS/TS invocation as well as native high-performance execution.

> See **[ROADMAP.md](./ROADMAP.md)** for full design details, milestones, acceptance criteria, and the risk register.

---

## Feasibility

1. **Sparse solvers require zero external C libraries.**
   [`algebra_linear`](https://crates.io/crates/algebra_linear) 2.1.1 is a pure-Rust BLAS/LAPACK/sparse LU/AMG implementation whose `Cargo.toml` explicitly includes a `cfg(all(target_arch = "wasm32", target_os = "unknown"))` target section with built-in sequential WASM fallbacks. Sparse LU, COLAMD fill-reducing ordering, and dense eigendecomposition (`dsyev`) all run natively on `wasm32`.

2. **Symbolic factorization is reusable.**
   `SparseLu::analyze()` performs symbolic analysis once (with automatic COLAMD ordering and structural fingerprinting), after which each Newton iteration or load step only calls `factorize()` + `solve()` — the key to bringing OpenSees-class performance into the browser.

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

Current workspace automated test baseline: `cargo test --workspace` **737 passed / 0 ignored**, plus `fem-wasm` `wasm32` tests (`cargo test -p fem-wasm --target wasm32-unknown-unknown`: 13 `#[wasm_bindgen_test]` + 19 native `#[test]`) and **32** Node.js WASM end-to-end smoke scripts (`scripts/smoke-*.mjs`). Below is a summary of representative analytical and reference benchmarks across analysis paths and element families:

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

## Performance

**WASM is an ideal target for this kernel**: the wasm/native runtime ratio is 0.65–1.68×, and memory usage stays well below the 4 GB limit. The real bottleneck is **fill-in of sparse direct factorization** (26.6× for 2D frame meshes), not WebAssembly itself.

With **symmetric LDL^T factorization**, frame factorization time dropped to 1/2.5–1/3.6 of the original LU time: in-browser 30k-DOF 2D frames dropped from 40 s to **16 s**, and 9.6k-DOF 3D frames dropped from 3.9 s to **1.1 s**. Practical interactive browser scales: 100k-DOF truss (1.2 s) / 30k-DOF 2D frame (16 s) / 10k-DOF 3D frame (1.1 s). See [PERF.md](./PERF.md) for full benchmarks.

## License

This project is open-sourced under the **[MIT License](LICENSE)**.

All code is independently implemented and contains no code from other open-source projects. Finite-element formulations follow standard published textbooks (Hughes / Taylor & McKenna / Bathe).

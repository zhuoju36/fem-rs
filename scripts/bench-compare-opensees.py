#!/usr/bin/env python3
"""OpenSees benchmark companion script for cross-checking `fem-rs`.

This script contains **no OpenSees source code**; it only calls the public
Python API of an externally installed `openseespy` package at runtime and
constructs the exact same 4 benchmark suites as
`crates/fem-cli/examples/bench_compare.rs`:

1. Linear static (truss-chain, truss-grid, frame-grid, frame3d-grid)
2. Modal analysis (first 10 eigenvalues / natural frequencies)
3. Nonlinear static (2D corotational frame, 20 load steps)
4. Linear transient dynamics (Newmark-beta with Rayleigh damping)

Fairness notes:
- Only C++ solve time (`ops.analyze` / `ops.eigen`) is timed; Python node and
  element creation loops are excluded.
- Multiple OpenSees solvers (`SparseSYM`, `UmfPack`, `Mumps`, `BandSPD`) and
  `Linear -factorOnce` for transient dynamics are tested so `fem-rs` is always
  compared against OpenSees's fastest solver per problem.

Usage:
    # Install openseespy in an isolated virtual environment (Python 3.12+)
    python3 -m venv .venv && .venv/bin/pip install openseespy

    # Run all 4 benchmark suites
    .venv/bin/python scripts/bench-compare-opensees.py all

    # Measure isolated-process Peak RSS on large grids (Linux /proc/self/status)
    .venv/bin/python scripts/bench-compare-opensees.py rss_fg150 SparseSYM
    .venv/bin/python scripts/bench-compare-opensees.py rss_f3d60 SparseSYM
"""

import math
import sys
import time

try:
    import openseespy.opensees as ops
except ImportError as exc:
    sys.stderr.write(
        "openseespy is not installed. Install it in an isolated venv first:\n"
        "  python3 -m venv .venv && .venv/bin/pip install openseespy\n"
    )
    raise SystemExit(1) from exc


def peak_rss_mb() -> float:
    """Return process peak RSS (VmHWM) in MiB on Linux, or 0.0 elsewhere."""
    try:
        with open("/proc/self/status", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def build_truss_chain(n: int) -> int:
    ops.wipe()
    ops.model("basic", "-ndm", 1, "-ndf", 1)
    for i in range(n):
        ops.node(i + 1, float(i))
    ops.fix(1, 1)
    ops.uniaxialMaterial("Elastic", 1, 200e9)
    for i in range(n - 1):
        ops.element("Truss", i + 1, i + 1, i + 2, 0.01, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    ops.load(n, 1000.0)
    return n


def build_truss_grid(n: int) -> int:
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 2)

    def nid(i: int, j: int) -> int:
        return j * n + i + 1

    for j in range(n):
        for i in range(n):
            ops.node(nid(i, j), float(i), float(j))
    for j in range(n):
        for i in range(n):
            fx = 1 if i == 0 else 0
            fy = 1 if j == 0 else 0
            if fx or fy:
                ops.fix(nid(i, j), fx, fy)
    ops.uniaxialMaterial("Elastic", 1, 200e9)
    eid = 0
    for j in range(n):
        for i in range(n):
            if i + 1 < n:
                eid += 1
                ops.element("Truss", eid, nid(i, j), nid(i + 1, j), 0.01, 1)
            if j + 1 < n:
                eid += 1
                ops.element("Truss", eid, nid(i, j), nid(i, j + 1), 0.01, 1)
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for i in range(n):
        ops.load(nid(i, n - 1), 0.0, -100.0)
    return nid(n - 1, n - 1)


def build_frame_grid(n: int) -> int:
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)

    def nid(i: int, j: int) -> int:
        return j * n + i + 1

    for j in range(n):
        for i in range(n):
            ops.node(nid(i, j), float(i), float(j))
    for i in range(n):
        ops.fix(nid(i, 0), 1, 1, 1 if i == 0 else 0)
    ops.geomTransf("Linear", 1)
    e, a, inertia = 200e9, 0.01, 1.0e-3
    eid = 0
    for j in range(n):
        for i in range(n):
            if i + 1 < n:
                eid += 1
                ops.element(
                    "elasticBeamColumn", eid, nid(i, j), nid(i + 1, j), a, e, inertia, 1
                )
            if j + 1 < n:
                eid += 1
                ops.element(
                    "elasticBeamColumn", eid, nid(i, j), nid(i, j + 1), a, e, inertia, 1
                )
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for i in range(n):
        ops.load(nid(i, n - 1), 0.0, -100.0, 0.0)
    return nid(n - 1, n - 1)


def build_frame3d_grid(n: int) -> int:
    ops.wipe()
    ops.model("basic", "-ndm", 3, "-ndf", 6)

    def nid(i: int, j: int) -> int:
        return j * n + i + 1

    for j in range(n):
        for i in range(n):
            ops.node(nid(i, j), float(i), float(j), 0.0)
    for i in range(n):
        if i == 0:
            ops.fix(nid(i, 0), 1, 1, 1, 1, 1, 1)
        else:
            ops.fix(nid(i, 0), 1, 1, 1, 0, 0, 0)
    # Match fem-rs Frame3D default local-y = global +Z bending inertia assignment
    ops.geomTransf("Linear", 1, 0.0, 0.0, 1.0)
    e, nu, a, iy, iz, j_tors = 200e9, 0.3, 0.01, 2.0e-3, 1.0e-3, 1.0e-4
    g = e / (2.0 * (1.0 + nu))
    eid = 0
    for j in range(n):
        for i in range(n):
            if i + 1 < n:
                eid += 1
                ops.element(
                    "elasticBeamColumn",
                    eid,
                    nid(i, j),
                    nid(i + 1, j),
                    a,
                    e,
                    g,
                    j_tors,
                    iy,
                    iz,
                    1,
                )
            if j + 1 < n:
                eid += 1
                ops.element(
                    "elasticBeamColumn",
                    eid,
                    nid(i, j),
                    nid(i, j + 1),
                    a,
                    e,
                    g,
                    j_tors,
                    iy,
                    iz,
                    1,
                )
    ops.timeSeries("Linear", 1)
    ops.pattern("Plain", 1, 1)
    for i in range(n):
        ops.load(nid(i, n - 1), 0.0, 0.0, -100.0, 0.0, 0.0, 0.0)
    return nid(n - 1, n - 1)


def run_linear_case(kind: str, n: int, solvers: list[tuple[str, str]]) -> None:
    builders = {
        "truss-chain": build_truss_chain,
        "truss-grid": build_truss_grid,
        "frame-grid": build_frame_grid,
        "frame3d-grid": build_frame3d_grid,
    }
    for sys_name, num in solvers:
        t_build0 = time.perf_counter()
        probe = builders[kind](n)
        t_build = (time.perf_counter() - t_build0) * 1e3
        t0 = time.perf_counter()
        ops.constraints("Plain")
        ops.numberer(num)
        ops.system(sys_name)
        ops.algorithm("Linear")
        ops.integrator("LoadControl", 1.0)
        ops.analysis("Static")
        ok = ops.analyze(1)
        dt = (time.perf_counter() - t0) * 1e3
        disp = ops.nodeDisp(probe)
        val = max(abs(x) for x in disp) if isinstance(disp, list) else abs(disp)
        print(
            f"LIN | {kind:12s} n={n:<6d} | {sys_name:9s}({num:3s}) | ok={ok} "
            f"| solve={dt:8.2f} ms (build={t_build:6.1f} ms) | probe_u={val:.10e}"
        )


def run_modal_case(n: int, q: int = 10) -> None:
    ops.wipe()
    ops.model("basic", "-ndm", 2, "-ndf", 3)

    def nid(i: int, j: int) -> int:
        return j * n + i + 1

    for j in range(n):
        for i in range(n):
            ops.node(nid(i, j), float(i), float(j))
            if j > 0:
                ops.mass(nid(i, j), 1000.0, 1000.0, 0.0)
    for i in range(n):
        ops.fix(nid(i, 0), 1, 1, 1)
    ops.geomTransf("Linear", 1)
    e, a, inertia = 200e9, 0.01, 1.0e-3
    eid = 0
    for j in range(n):
        for i in range(n):
            if i + 1 < n:
                eid += 1
                ops.element(
                    "elasticBeamColumn", eid, nid(i, j), nid(i + 1, j), a, e, inertia, 1
                )
            if j + 1 < n:
                eid += 1
                ops.element(
                    "elasticBeamColumn", eid, nid(i, j), nid(i, j + 1), a, e, inertia, 1
                )
    t0 = time.perf_counter()
    eigs = ops.eigen(q)
    dt = (time.perf_counter() - t0) * 1e3
    freqs = [math.sqrt(max(lam, 0.0)) / (2.0 * math.pi) for lam in eigs]
    print(
        f"MOD | frame-grid n={n:<4d} q={q:<2d} | OpenSees eigen() "
        f"| solve={dt:8.2f} ms | f1={freqs[0]:.8f} f5={freqs[4]:.8f} f10={freqs[9]:.8f}"
    )


def run_nonlinear_case(
    nx: int, ny: int, load_steps: int = 20, lat_load: float = 2.0e6
) -> None:
    for sys_name in ["SparseSYM", "UmfPack"]:
        ops.wipe()
        ops.model("basic", "-ndm", 2, "-ndf", 3)

        def nid(i: int, j: int) -> int:
            return j * nx + i + 1

        for j in range(ny + 1):
            for i in range(nx):
                ops.node(nid(i, j), float(i) * 4.0, float(j) * 3.0)
        for i in range(nx):
            ops.fix(nid(i, 0), 1, 1, 1)
        ops.geomTransf("Corotational", 1)
        e, a, inertia = 200e9, 0.01, 2.0e-4
        eid = 0
        for j in range(ny + 1):
            for i in range(nx):
                if j > 0 and i + 1 < nx:
                    eid += 1
                    ops.element(
                        "elasticBeamColumn",
                        eid,
                        nid(i, j),
                        nid(i + 1, j),
                        a,
                        e,
                        inertia,
                        1,
                    )
                if j < ny:
                    eid += 1
                    ops.element(
                        "elasticBeamColumn",
                        eid,
                        nid(i, j),
                        nid(i, j + 1),
                        a,
                        e,
                        inertia,
                        1,
                    )
        ops.timeSeries("Linear", 1)
        ops.pattern("Plain", 1, 1)
        for j in range(1, ny + 1):
            ops.load(nid(0, j), lat_load / ny, 0.0, 0.0)

        t0 = time.perf_counter()
        ops.constraints("Plain")
        ops.numberer("AMD")
        ops.system(sys_name)
        ops.test("NormDispIncr", 1e-10, 30)
        ops.algorithm("Newton")
        ops.integrator("LoadControl", 1.0 / load_steps)
        ops.analysis("Static")
        tot_it = 0
        ok = 0
        for _ in range(load_steps):
            ok = ops.analyze(1)
            if ok != 0:
                break
            tot_it += ops.testIter()
        dt = (time.perf_counter() - t0) * 1e3
        ux = ops.nodeDisp(nid(nx - 1, ny), 1)
        uy = ops.nodeDisp(nid(nx - 1, ny), 2)
        print(
            f"NL  | frame {nx}x{ny} ({load_steps} steps) | {sys_name:9s} ({tot_it:3d} it) "
            f"| ok={ok} | solve={dt:8.2f} ms | roof ux={ux:.8f} uy={uy:.8f}"
        )


def run_transient_case(n: int, steps: int = 500, dt_step: float = 0.005) -> None:
    for sys_name in ["SparseSYM", "UmfPack"]:
        for factor_once in [True, False]:
            ops.wipe()
            ops.model("basic", "-ndm", 2, "-ndf", 3)

            def nid(i: int, j: int) -> int:
                return j * n + i + 1

            for j in range(n):
                for i in range(n):
                    ops.node(nid(i, j), float(i), float(j))
                    if j > 0:
                        ops.mass(nid(i, j), 1000.0, 1000.0, 0.0)
            for i in range(n):
                ops.fix(nid(i, 0), 1, 1, 1)
            ops.geomTransf("Linear", 1)
            e, a, inertia = 200e9, 0.01, 1.0e-3
            eid = 0
            for j in range(n):
                for i in range(n):
                    if i + 1 < n:
                        eid += 1
                        ops.element(
                            "elasticBeamColumn",
                            eid,
                            nid(i, j),
                            nid(i + 1, j),
                            a,
                            e,
                            inertia,
                            1,
                        )
                    if j + 1 < n:
                        eid += 1
                        ops.element(
                            "elasticBeamColumn",
                            eid,
                            nid(i, j),
                            nid(i, j + 1),
                            a,
                            e,
                            inertia,
                            1,
                        )
            ops.timeSeries("Trig", 1, 0.0, 100.0, 0.5)
            ops.pattern("Plain", 1, 1)
            for i in range(n):
                ops.load(nid(i, n - 1), 1000.0, 0.0, 0.0)
            ops.rayleigh(0.1, 0.0, 0.002, 0.0)

            t0 = time.perf_counter()
            ops.constraints("Plain")
            ops.numberer("AMD")
            ops.system(sys_name)
            if factor_once:
                ops.algorithm("Linear", "-factorOnce")
            else:
                ops.algorithm("Linear")
            ops.integrator("Newmark", 0.5, 0.25)
            ops.analysis("Transient")
            ok = ops.analyze(steps, dt_step)
            dt = (time.perf_counter() - t0) * 1e3
            ux = ops.nodeDisp(nid(n - 1, n - 1), 1)
            tag = "factorOnce" if factor_once else "default"
            print(
                f"TRN | frame-grid n={n:<3d} ({steps} steps) | {sys_name:9s} ({tag:10s}) "
                f"| ok={ok} | solve={dt:8.2f} ms | final ux={ux:.10e}"
            )


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "all"
    if mode == "rss_fg150":
        sys_name = sys.argv[2] if len(sys.argv) > 2 else "SparseSYM"
        run_linear_case("frame-grid", 150, [(sys_name, "AMD")])
        print(f"RSS_MB={peak_rss_mb():.1f}")
        return
    if mode == "rss_f3d60":
        sys_name = sys.argv[2] if len(sys.argv) > 2 else "SparseSYM"
        run_linear_case("frame3d-grid", 60, [(sys_name, "AMD")])
        print(f"RSS_MB={peak_rss_mb():.1f}")
        return

    print("=== 1. LINEAR STATIC ===")
    run_linear_case("truss-chain", 10000, [("UmfPack", "AMD"), ("BandSPD", "RCM")])
    run_linear_case("truss-chain", 100000, [("UmfPack", "AMD"), ("BandSPD", "RCM")])
    run_linear_case("truss-grid", 100, [("SparseSYM", "AMD"), ("UmfPack", "AMD")])
    run_linear_case("truss-grid", 150, [("SparseSYM", "AMD"), ("UmfPack", "AMD")])
    run_linear_case(
        "frame-grid", 50, [("SparseSYM", "AMD"), ("UmfPack", "AMD"), ("Mumps", "AMD")]
    )
    run_linear_case(
        "frame-grid", 100, [("SparseSYM", "AMD"), ("UmfPack", "AMD"), ("Mumps", "AMD")]
    )
    run_linear_case(
        "frame-grid", 150, [("SparseSYM", "AMD"), ("UmfPack", "AMD"), ("Mumps", "AMD")]
    )
    run_linear_case(
        "frame3d-grid", 40, [("SparseSYM", "AMD"), ("UmfPack", "AMD"), ("Mumps", "AMD")]
    )
    run_linear_case(
        "frame3d-grid", 60, [("SparseSYM", "AMD"), ("UmfPack", "AMD"), ("Mumps", "AMD")]
    )
    print("=== 2. MODAL ===")
    run_modal_case(40, 10)
    run_modal_case(60, 10)
    print("=== 3. NONLINEAR COROTATIONAL ===")
    run_nonlinear_case(10, 15, 20, 2.0e6)
    run_nonlinear_case(15, 20, 20, 2.0e6)
    print("=== 4. TRANSIENT NEWMARK ===")
    run_transient_case(25, 500, 0.005)
    run_transient_case(40, 200, 0.005)


if __name__ == "__main__":
    main()

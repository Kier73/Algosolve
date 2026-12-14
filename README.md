# AlgoSolve v9.3

A standalone **C11 + OpenMP** and **Python** algebraic, geometric, and combinatorial problem-solving engine uniting **20 registered strategies** (`Perspective1`–`Perspective19` + `meta_loop_perspective`), native **C11 + OpenMP** frontier kernels (cross-platform GCC/Clang/MSVC via `setuptools`), the universal **`RadialCascade` (`radial_solve`)** breathing-sphere router with **closed-loop Bayesian runtime calibration** (`InvariantRuntimeCalibrator`), the **v9.0–v9.2 Radial Boolean & Dimensional Cascade Engine**, **3 Vantage-Point engines**, and an uncapped **`InvariantTaxonomy`**.

## Core Idea

Instead of treating hard combinatorial, algebraic, and dynamical instances as opaque search trees, AlgoSolve measures the **intrinsic geometry and algebraic invariants** of a problem first, strips zero-curvature algebraic structure exactly, and routes residual obstructions to the matching solver regime:

- **Shell Curvature Probe (`RadialCascade`):** Expands concentric geodesic balls $B_G(v_0, R)$ around the highest-degree hub $v_0$ and measures shell area-to-volume ratios $\kappa(R) = A(R) / V(R)$ to separate Euclidean / low-Cheeger shells, symmetric polarity NAE-3 cores, cardinality bottlenecks, and hyperbolic expanders.
- **Zero-Curvature Algebraic Absorption:** Eliminates exact $\mathbb{F}_2$ XOR / parity systems, Clifford / moving-frame matroids, Horn / 2-SAT components, and exact $\mathbb{F}_2$ / $\mathbb{Q}$ Koopman–Darboux conservation laws before geometric search.
- **Dimensional Cascade & Droplet Fusion (`radial_boolean.py`):** Lifts binary spins $s_i \in \{-1, +1\}$ into higher-dimensional hyperspheres $S^{d-1}$ ($d \in \{16, 8, 4, 2\}$) with Cavity–Onsager damping and staged symmetry breaking $S^{15} \to S^7 \to S^3 \to S^1 \to \mathbb{Z}_2$, fused with C11 collective droplet ejection chains to tunnel around spin-glass and signed-interference walls.
- **Fail-Closed $\mathcal{K}_3$ Verification:** Every witness (SAT model, $k$-coloring, Ramsey coloring, $\mathbb{F}_2$ tensor decomposition, cubic Gauss sum, or UNSAT certificate) is independently verified before returning, with unseen obstructions logged into `InvariantTaxonomy`.

## Quickstart

```bash
# Install and automatically compile native C11 + OpenMP kernels (Linux / macOS / Windows MSVC)
pip install -e .
# Or build manually via Makefile (Linux / macOS / MinGW)
make clean && make

# Run the full 63-test verification suite (45 core + 11 closed-loop routing + 7 Virtual Layer/VL-Math bridge tests)
python -m pytest -v tests/

# Run the built-in CLI self-test
python algosolve_cli.py selftest

# Run the external baseline benchmark suite (vs CaDiCaL 1.9.5, Glucose 4, Z3, HiGHS MILP, SA)
python benchmarks/external_baselines.py

# Run the universal RadialCascade solver on any DIMACS .cnf file
python algosolve_cli.py hypervisor instance.cnf --dimacs --radial
```

> **Cross-Platform Native Build:** `setup.py` automatically compiles `src/algosolve_kernels.c` into `algosolve/libalgosolve.{so,dylib,dll}` on Linux (GCC), macOS (Clang/libomp), and Windows (MSVC `/std:c11 /openmp:llvm` or MinGW), verified via GitHub Actions CI (`.github/workflows/ci.yml`). See [`docs/BUILD_AND_TEST.md`](docs/BUILD_AND_TEST.md).

## Python API

```python
from algosolve import (
    radial_solve,
    meta_loop_perspective,
    mirror_negotiator_perspective,
    syzygy_teleport_f2,
    primal_dual_repulsion_ramsey,
    curvature_guided_concept_eval,
    RadialBallSolver,
    solve_radial_cascade_spin_c11,
    solve_spin_glass_cascade_droplet,
    delsarte_krawtchouk_refute,
    DEFAULT_INVARIANT_TAXONOMY,
)

# Universal entry point across CNF, k-coloring hypergraphs, and Ramsey R(s, t)
res = radial_solve({"n_vars": n, "clauses": clauses})
print(res.status, res.verified, res.perspective, res.metrics["radial_shell"])
```

## Highlights (Verified in `tests/test_algosolve.py` — 45/45 Passing)

| Domain / Benchmark | Engine / Kernel | Verified Result |
|---|---|---|
| 10,000-var 3-SAT ($\alpha = 4.26$) | C11+OpenMP ProbSAT (`Perspective5`) | SAT verified in ~150 ms |
| 10,000-var unplanted 3-SAT ($\alpha = 4.20$) | C11+OpenMP SP Decimation (`Perspective5`) | SAT verified in ~2.4 s |
| Pythagorean Triples ($N = 7{,}000$) | NAE-3 2-Core Peeling (`Perspective11`) | SAT verified in ~0.7 s |
| Pigeonhole $\text{PHP}(40, 39)$ | Boundary Lift (`Perspective18`) | +1 slot SAT in ~180 ms |
| Pigeonhole $\text{PHP}(25, 24)$ / $\text{PHP}(101, 100)$ | `RadialBallSolver` / `delsarte_krawtchouk_refute` | 0-decision UNSAT in < 7 ms |
| $\text{CC}(8, 5, 4)$ Tseitin/Clique-Coloring | Auto Extended-Frege (`RadialCascade`) | UNSAT in ~10 ms (130 conflicts) |
| $\mathbb{F}_2$ Matrix Mult $\langle 3,3,3 \rangle$ | C11 Flip-Graph (`syzygy_teleport_f2`) | Exact rank 23 verified |
| Ramsey $R(5,5)$ on $K_{42}$ | C11 Bitmask Tabu-Mirror (`Perspective19`) | SAT verified in ~28 ms |
| Walsh–Hadamard $k=8$ ($N=256$) | C11 Octonionic Cascade $S^7 \to \mathbb{Z}_2$ | Exact global opt $-0.7500$ in ~165 ms |
| 3D Edwards–Anderson Spin Glass ($10^3$) | Fused $S^{15}$ Cascade + Collective Droplet | $e_0 = -1.7740$ (613/3000 frust) in ~525 ms |

## Documentation

- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) — Mathematical & systems architecture (RadialCascade, Radial Boolean Engine, Algebraic/Koopman engines, $\mathcal{K}_3$ firewall)
- [`docs/PERSPECTIVES.md`](docs/PERSPECTIVES.md) — Complete catalog of all 20 registered strategies (`Perspective1`–`Perspective19` + `MetaLoop`) and native C11+OpenMP kernels
- [`docs/BUILD_AND_TEST.md`](docs/BUILD_AND_TEST.md) — Build instructions, platform notes, CLI reference, and test suite guide
- [`docs/reports/external_baselines_and_closed_loop_routing.md`](docs/reports/external_baselines_and_closed_loop_routing.md) — v9.3 head-to-head external baseline benchmarks (CaDiCaL 1.9.5, Glucose 4, Z3, HiGHS MILP, SA) & closed-loop calibrator report
- [`docs/reports/`](docs/reports/) — Research logs, discovery reports, and the Complexity Dynamics Log (Entries 01–35)
- [`docs/figures/`](docs/figures/) — Phase-transition and frontier atlas plots
- [`benchmarks/telemetry/`](benchmarks/telemetry/) — Raw JSON benchmark telemetry across Phases 2–10

## Repository Layout

```text
.
├── Makefile
├── LICENSE
├── README.md
├── pyproject.toml
├── algosolve_cli.py
├── src/
│   └── algosolve_kernels.c          # C11 + OpenMP native frontier kernels
├── algosolve/
│   ├── __init__.py
│   ├── _native.py                   # Cross-platform ctypes bindings
│   ├── radial_cascade.py            # Universal 5-stage RadialCascade router
│   ├── radial_boolean.py            # v9.0–v9.2 Radial Boolean & Dimensional Cascade
│   ├── vantage_points.py            # Syzygy, Primal-Dual, Curvature-Guided EF
│   ├── invariant_taxonomy.py        # Open runtime obstruction registry
│   ├── perspectives.py              # Hypervisor & Perspective1–19 registry
│   ├── perspective_metaloop.py      # Cooperative blackboard MetaLoop
│   ├── perspective*.py              # Specialized perspective modules
│   ├── routing_calibrator.py        # Closed-loop Bayesian ridge runtime predictor
│   ├── sv_bridge.py                 # Drop-in structural-vision BF16LinearRealizer
│   ├── vl_bridge.py                 # Virtual Layer (VLRouter / capsule) & VL-Math cert bridge
│   └── *.py                         # GF(2), SAT, cubic, Clifford+T, Koopman, ODE, Hankel
├── tests/
│   ├── test_algosolve.py            # 45 end-to-end verified core tests
│   ├── test_closed_loop_routing.py  # 11 closed-loop routing & calibrator tests
│   └── test_vl_bridge.py            # Virtual Layer & VL-Math contract bridge tests
├── docs/
│   ├── ARCHITECTURE.md
│   ├── PERSPECTIVES.md
│   ├── BUILD_AND_TEST.md
│   ├── figures/                     # Frontier & phase-transition atlases
│   └── reports/                     # Markdown research reports & dynamics logs
└── benchmarks/
    └── telemetry/                   # JSON benchmark telemetry
```

## License

MIT — see [`LICENSE`](LICENSE).

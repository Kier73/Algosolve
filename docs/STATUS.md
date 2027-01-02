# AlgoSolve v9.3 — Benchmark Highlights and Component Status

This document preserves the measured benchmark highlights and milestone record moved out of `README.md`. All timings below are cold-computed (uncached) measurements from the listed test and benchmark scripts; absolute wall-clock times depend on host CPU core count and compiler flags.

## Verified Benchmark Highlights (`tests/test_algosolve.py` & `benchmarks/external_baselines.py`)

| Domain / Instance | Input Size / Scope | Engine / Kernel | Verification Script | Reported Result (Cold Computed) |
|---|---|---|---|---|
| 3-SAT at threshold ($\alpha = 4.26$) | 10,000 vars | C11+OpenMP ProbSAT (`Perspective5`) | `tests/test_algosolve.py` | SAT verified in ~150 ms |
| Unplanted 3-SAT ($\alpha = 4.20$) | 10,000 vars | C11+OpenMP SP Decimation (`Perspective5`) | `tests/test_algosolve.py` | SAT verified in ~2.4 s |
| Pythagorean Triples | $N = 7{,}000$ | NAE-3 2-Core Peeling (`Perspective11`) | `tests/test_algosolve.py` | SAT verified in ~0.7 s |
| Pigeonhole $\text{PHP}(40, 39)$ | 1,560 vars (+1 slot lift) | Boundary Lift (`Perspective18`) | `tests/test_algosolve.py` | +1 slot SAT in ~180 ms |
| Pigeonhole $\text{PHP}(25, 24)$ / $\text{PHP}(101, 100)$ | 600 / 10,100 vars | `RadialBallSolver` / `delsarte_krawtchouk_refute` | `tests/test_algosolve.py` | 0-decision UNSAT in < 7 ms |
| Tseitin / Clique-Coloring $\text{CC}(8, 5, 4)$ | Bounded instance | Auto Extended-Frege (`RadialCascade`) | `tests/test_algosolve.py` | UNSAT in ~10 ms (130 conflicts) |
| $\mathbb{F}_2$ Matrix Multiplication $\langle 3,3,3 \rangle$ | $3 \times 3$ over $\mathbb{F}_2$ | C11 Flip-Graph (`syzygy_teleport_f2`) | `tests/test_algosolve.py` | Exact rank 23 verified |
| Ramsey $R(5, 5)$ lower-bound coloring | $K_{42}$ (861 edges) | C11 Bitmask Tabu-Mirror (`Perspective19`) | `tests/test_algosolve.py` | SAT verified in ~28 ms |
| Walsh–Hadamard spin instance | $k = 8$ ($N = 256$) | C11 Octonionic Cascade $S^7 \to \mathbb{Z}_2$ | `tests/test_algosolve.py` | Exact global optimum $-0.7500$ in ~165 ms |
| 3D Edwards–Anderson Spin Glass | $10^3$ lattice (3,000 bonds) | Fused $S^{15}$ Cascade + Collective Droplet | `tests/test_algosolve.py` | $e_0 = -1.7740$ (613/3,000 frustrated) in ~525 ms |

## External Baselines and Telemetry

- Head-to-head external baseline comparison against CaDiCaL 1.9.5, Glucose 4, Z3, HiGHS MILP, and simulated annealing: [reports/external_baselines_and_closed_loop_routing.md](reports/external_baselines_and_closed_loop_routing.md) (`python benchmarks/external_baselines.py`).
- Raw JSON telemetry across Phases 2–10: `benchmarks/telemetry/`.
- Proof-factory discovery record: [../DISCOVERY_LOG_PROOF_FACTORY.md](../DISCOVERY_LOG_PROOF_FACTORY.md).
- Native build guide: [BUILD_AND_TEST.md](BUILD_AND_TEST.md).

# AlgoSolve

AlgoSolve compiles and runs C11+OpenMP and Python solvers for Boolean satisfiability, combinatorial coloring, and algebraic decomposition problems. It accepts DIMACS CNF formulas, hypergraph specifications, and finite-field tensor instances, and it outputs verified models, UNSAT certificates, and zero-float capability receipts.

| Field | Value |
|---|---|
| Ecosystem role | Combinatorial, algebraic, and SAT/CSP solver with LRAT proof factory (`algosolve.lrat-symbreak-proof-factory`). |
| Status | Verified (`v9.3`; 81 tests pass locally; CLI selftest passes). |
| Runtime | Python >=3.10 (`numpy>=1.24`, `scipy>=1.10`) and C11+OpenMP shared library (`libalgosolve.{so,dylib,dll}`). |
| Verification | `python -m pytest tests/ -q && python algosolve_cli.py selftest` |
| Upstream / Downstream | Standalone solver root -> `VL-64-main`, `The Virtual Layer`, `VL-Math`. |

## Implemented Behavior

- Runs the `RadialCascade` router (`algosolve/radial_cascade.py`) across 20 registered solver perspectives (`Perspective1` through `Perspective19` plus `meta_loop_perspective`).
- Compiles native C11+OpenMP frontier kernels (`src/algosolve_kernels.c`) for ProbSAT, survey-propagation decimation, NAE-3 peeling, flip-graph tensor search, tabu-mirror Ramsey coloring, and spin-glass cascades.
- Refutes Pigeonhole Principle instances with exact rational Delsarte-Krawtchouk certificates (`delsarte_krawtchouk_refute`) and emits symmetry-breaking LRAT proofs (`algosolve/lrat_proof_factory.py`).
- Checks every returned model, coloring, tensor rank decomposition, and UNSAT proof under a fail-closed Kleene K3 verification gate before output.
- Updates strategy selection weights with `InvariantRuntimeCalibrator` (`algosolve/routing_calibrator.py`) and logs unseen obstructions in `InvariantTaxonomy`.
- Exports Virtual Layer and `VL-Math` bridges (`algosolve/vl_bridge.py`, `algosolve/sv_bridge.py`) and the 15-key capability manifest (`capabilities/algosolve.lrat-symbreak-proof-factory.capability.json`).

## Scope and Non-Claims

- This repository does not establish complexity-class separations (`P` vs. `NP` or `BQP`).
- Reported timings in [docs/STATUS.md](docs/STATUS.md) apply only to the stated cold-computed instances, input sizes, and host hardware.
- External baseline scripts (`benchmarks/external_baselines.py`) require optional third-party solvers to be installed on the host.
- Native C11 performance requires a working GCC, Clang, or MSVC toolchain with OpenMP; pure-Python fallbacks run slower on large instances.

## Verification

Build the native C11+OpenMP shared library and run the full verification suite from the repository root:

```sh
python -m pip install -e .
python -m pytest tests/ -q
python algosolve_cli.py selftest
```

Observed results on cold local runs:

- `python -m pytest tests/ -q`: `81 passed` (`0 failed`).
- `python algosolve_cli.py selftest`: returns JSON with `"selftest": "PASS"`, verifying cold-computed `sat_php65` (`UNSAT`), `cubic_14q` (`exact_sum: 224`), and `circuit_32q_T70` (`peak_w: 20`).

Optional POSIX manual build for the C11 shared library:

```sh
make clean && make
```

## Architecture and Entrypoints

| Path | Responsibility | Primary Interface / Output |
|---|---|---|
| `src/algosolve_kernels.c` | Native C11+OpenMP combinatorial and algebraic kernels | `algosolve/libalgosolve.{so,dylib,dll}` |
| `algosolve/_native.py` | Cross-platform `ctypes` loader for native kernels | Python wrapper functions |
| `algosolve/radial_cascade.py` | Five-stage shell-curvature probe and strategy router | `radial_solve(problem)` -> verified result |
| `algosolve/radial_boolean.py` | Hypersphere spin cascade and droplet ejection solver | `solve_radial_cascade_spin_c11`, `solve_spin_glass_cascade_droplet` |
| `algosolve/perspectives.py` | Hypervisor registry for `Perspective1`–`Perspective19` and `MetaLoop` | `meta_loop_perspective` |
| `algosolve/routing_calibrator.py` | Closed-loop monotone Bayesian runtime calibrator | `InvariantRuntimeCalibrator` |
| `algosolve/vl_bridge.py` | Virtual Layer router/capsule and `VL-Math` certificate bridge | Bridge functions and receipts |
| `algosolve_cli.py` | Command-line solver and self-test driver | `selftest`, `hypervisor` subcommands |
| `capabilities/` | Capability envelope for the LRAT symmetry-breaking factory | `algosolve.lrat-symbreak-proof-factory.capability.json` |
| `docs/THEORY.md` | Mathematical model, curvature probe, and cascade framing | Reference documentation |
| `docs/STATUS.md` | Scoped cold-computed benchmark highlights and reports index | Reference documentation |

## Terminology

| Virtual Layer Term | Standard Equivalent | Meaning in This Repo |
|---|---|---|
| Kleene K3 Guard | Three-valued (`TRUE`/`FALSE`/`UNKNOWN`) verification logic | Rejects unverified or indeterminate solver outputs before returning. |
| Capability Envelope | Signed, typed cross-repo artifact manifest | 15-key zero-float JSON manifest in `capabilities/` declaring inputs, outputs, and SHA-256 artifact pins. |
| Receipt | Content-addressed cryptographic audit record | Canonical SHA-256-hashed JSON proof or routing report emitted by solver bridges. |
| Virtual Ground | Versioned state-transition or constraint contract | Declared algebraic or combinatorial domain passed into `vl_bridge.py`. |

## Related Repositories

- `The Virtual Layer`: Consumes `algosolve` through `adapters/algosolve_bridge/` for SAT/CSP and `Q*` obstruction routing.
- `VL-64-main`: Depends on `algosolve.lrat-symbreak-proof-factory` for `<4 KB` independent LRAT verification.
- `VL-Math`: Verifies LRAT handoff artifacts in `tools/test_algosolve_handoff.py` and defines the monotone calibration law in `AdaptiveRouting.lean`.
- `Structural-Vision-main`: Interoperates with `algosolve/sv_bridge.py`.
- Theory, full architecture, and benchmark tables live in [docs/THEORY.md](docs/THEORY.md), [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md), [docs/PERSPECTIVES.md](docs/PERSPECTIVES.md), [docs/BUILD_AND_TEST.md](docs/BUILD_AND_TEST.md), and [docs/STATUS.md](docs/STATUS.md).

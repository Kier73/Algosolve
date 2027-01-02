# AlgoSolve — Conceptual Framing and Mathematical Theory

This document preserves the mathematical framing and algorithmic principles extracted from the repository `README.md`. For full architectural specifications and the 20-strategy catalog, see [ARCHITECTURE.md](ARCHITECTURE.md) and [PERSPECTIVES.md](PERSPECTIVES.md).

## Core Mathematical Model

AlgoSolve measures geometric and algebraic invariants of combinatorial, algebraic, and dynamical instances before dispatching search. Zero-curvature algebraic structures are eliminated exactly, and residual obstructions are routed to matching solver regimes:

- **Shell Curvature Probe (`RadialCascade`):** Expands concentric geodesic balls $B_G(v_0, R)$ around the highest-degree hub $v_0$ and measures shell area-to-volume ratios $\kappa(R) = A(R) / V(R)$ to classify Euclidean or low-Cheeger shells, symmetric polarity NAE-3 cores, cardinality bottlenecks, and hyperbolic expanders.
- **Zero-Curvature Algebraic Absorption:** Eliminates exact $\mathbb{F}_2$ XOR and parity systems, Clifford and moving-frame matroids, Horn and 2-SAT components, and exact $\mathbb{F}_2$ or $\mathbb{Q}$ Koopman–Darboux conservation laws prior to geometric search.
- **Dimensional Cascade and Droplet Fusion (`algosolve/radial_boolean.py`):** Lifts binary spins $s_i \in \{-1, +1\}$ onto higher-dimensional hyperspheres $S^{d-1}$ ($d \in \{16, 8, 4, 2\}$) with Cavity–Onsager damping and staged symmetry breaking $S^{15} \to S^7 \to S^3 \to S^1 \to \mathbb{Z}_2$, combined with C11 collective droplet ejection chains to cross spin-glass and signed-interference barriers.
- **Fail-Closed $\mathcal{K}_3$ Verification:** Independently verifies every returned witness (SAT assignment, $k$-coloring, Ramsey coloring, $\mathbb{F}_2$ tensor decomposition, cubic Gauss sum, or UNSAT certificate) before returning. Unseen obstructions are recorded in `InvariantTaxonomy`.
- **Closed-Loop Bayesian Calibration (`InvariantRuntimeCalibrator`):** Ranks candidate strategies using monotone runtime penalty calibration aligned with `VL-Math` (`AdaptiveRouting.lean`).

## Further Reading

- [ARCHITECTURE.md](ARCHITECTURE.md) — RadialCascade, Radial Boolean Engine, algebraic/Koopman engines, and $\mathcal{K}_3$ firewall.
- [PERSPECTIVES.md](PERSPECTIVES.md) — All 20 registered strategies (`Perspective1`–`Perspective19` and `MetaLoop`) and C11+OpenMP kernels.
- [reports/](reports/) — Research logs, discovery reports, and the Complexity Dynamics Log (Entries 01–35).

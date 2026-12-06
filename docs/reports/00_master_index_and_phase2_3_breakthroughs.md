# Functional P vs. BQP — Master Index & Phase 2–3 Bare-Metal Breakthroughs

Drive Root: Functional P vs BQP — Algebraic Hybrid Engine

Organized Subfolders:

01_reports_and_atlas: Technical reports and publication-grade empirical atlases (Phases 1–3)

02_source_code_and_kernels: Standalone Python/C11+OpenMP source files and complete bqp_algebraic_engine_v3.zip

03_benchmark_telemetry: Exact JSON telemetry (campaign_results.json, phase2_results.json, phase3_results.json)

## Progression Summary: Three Phases of Boundary Discovery & Innovation

Across Phases 1–3, we systematically identified each classical wall on universal BQP-complete circuits ({H, X, Z, CNOT, CZ, CCZ} and Clifford+T), engineered a new algebraic or systems mechanism to push through it, and isolated the next sharp mathematical boundary:

| Phase | Target Boundary | Innovation Engineered | Verified Result | New Boundary Exposed |
| --- | --- | --- | --- | --- |
| Phase 1 | Naive $2^n$ / $2^H$ simulation & $\mathrm{GL}(n,\mathbb{F}_2)$ scrambling | 5-layer Python engine: Path-Integral Compiler + Centroid Algebra $\mathrm{Cent}(T)$ + Sum-Rank Kernel Recovery + Gray-Code Gauss Collapse + Sparse Pauli | Cracked 36q ($2^{36}$) scrambled blocks in 3.44 s; cracked 32q planted $h=23$ in 50 probes (942× < Alg. 1); collapsed 24q $2^{52}$ multi-layer BQP to 1,024 evals (39.7 ms) | Blind spot at $h/n \le 0.60$; Python Gauss-sum wall at $r \approx 15$; Pauli cap at $T=60$ |
| Phase 2 | $h/n = 0.60$ blind spot, $r > 15$ unstructured wall, $T=60$ Pauli cap | Bare-metal 64-bit C11 + OpenMP (bqp_fast_kernel.c): Kernel-Isotropy Filtering ($T | _{K_v^3}\equiv 0$), 2,400-restart Deep Isotropic Packer, OpenMP Gray-Code Dickson Gauss-Sum, 524K-term C Pauli table | Broke $n=20, h=12$ ($0.60$) in 7.2 ms; cracked $n=40, h=28$ ($2^{40}$, 5,041 CCZ) in 4.7 ms; solved completely unstructured random $n=34$ ($2^{34} = 17.18\text{B}$ paths, 3,023 CCZ) EXACTLY (-163,840) in 2.28 s at 7.52B paths/s; erased $T=60$ Pauli error |
| Phase 3 | $2h - n = 2$ ($h = n/2 + 1$) wall & small-table Pauli overhead | Iterated Kernel-Closure Isotropy Propagation (IKCIP) (bqp_phase3_kernel.c) + Dynamic-Resized 2M-Term C Pauli Engine | Shattered $2h - n = 2$ across $n=20, h=11$ (85 ms), $n=24, h=13$ (205 ms), and $n=28, h=15$ ($h/n=0.536$, 608 ms, 9.3× < Alg. 1) with 100% exact amplitude verification; cut 64q $T=100$ Pauli runtime by 74,067× ($13.3\text{s} \to 0.18\text{ms}$) and solved 64q $T=200$ (<Z0> = +0.14017) exact in 0.36 ms | Exact conjectured wall at $h = n/2$ ($2h - n = 0$) (Bläser et al. 2026, Conjecture 28) & all-to-all Pauli wavefront at $T=80\text{–}90$ |

## Key Phase 3 Breakthrough: Iterated Kernel-Closure Isotropy Propagation (IKCIP)

When a cubic polynomial $f \in \mathbb{F}_2[x_1, \dots, x_n]$ has a planted independent space $V$ of dimension $h = n/2 + 1$ ($2h - n = 2$), every slice $M_v$ ($v \in V$) has $\mathrm{rank}(M_v) \le n - 2$—which is statistically identical to a random alternating matrix with $M_v v = 0$. Both Algorithm 1 of Bläser et al. (2026) and single-slice kernel-isotropy are completely blind here.

IKCIP mechanism: Starting from a candidate $v \in \mathbb{F}2^n$, we compute $K_v = \ker(M_v) = \mathrm{span}{v, u_1}$, then iteratively expand $K{u_1}, K_{v \oplus u_1}, K_{u_2}, \dots$ while enforcing strict triple-isotropy $T(b_i, b_j, u) = 0$ against the growing basis $B$.

If $v \in V$, the kernel-closure orbit stays trapped inside $V$ and cascades deterministically to the full $h$-dimensional hidden subspace from a single hit (probability $2^{-(n-h)}$).

If $v \notin V$, random kernel vectors violate $T(b_i, b_j, u) = 0$ within 2–3 steps (survival probability $2^{-\binom{k}{3}}$) and abort immediately.

### Verified Phase 3A Results (phase3_results.json)

| Instance | $2h - n$ | $h/n$ | Scrambled CCZ | Recovered $h$ | Seeds Tried | Bläser Alg. 1 ($4h \cdot 2^{n-h}$) | Hunt Time | Exact Collapse | Exact Integer Gap | Match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $n=20, h=11$ | 2 | 0.550 | 561 | 11 / 11 | 6,656 | 22,528 | 85.0 ms | 0.14 ms | 256 | Exact |
| $n=24, h=13$ | 2 | 0.542 | 1,046 | 13 / 13 | 22,784 | 106,496 | 205.2 ms | 0.40 ms | -1,280 | Exact |
| $n=28, h=15$ | 2 | 0.536 | 1,719 | 15 / 15 | 53,120 | 491,520 | 607.8 ms | 1.53 ms | -18,432 | Exact |
| $n=32, h=17$ | 2 | 0.531 | 2,509 | 9 / 17 | 400,000 (budget cap) | 2,228,224 | 5,164.3 ms | — | — | (needs $\sim 600\text{K}$ seeds) |
| $n=20, h=10$ | 0 | 0.500 | 578 | 8 / 10 | 200,000 | N/A | 1,507.8 ms | 0.40 ms | -768 | Exact (hits $h=n/2$ wall) |

### Verified Phase 3B Dynamic 2M-Term Pauli Results (phase3_results.json)

64-qubit 1D Brickwork ($2^{64} = 1.84 \times 10^{19}$ Hilbert space): 100% exact (norm^2 = 1.00000) through $T = 200$ non-Clifford gates (<Z0> = +0.14017, peak = 52) in 0.36 ms.

64-qubit All-to-All Scrambling: 100% exact through $T = 75$ in 0.17 ms, hitting the 2,097,152-term cap at $T = 90$ (norm^2 = 0.51312).

32-qubit All-to-All Scrambling: 100% exact through $T = 70$ in 5.65 ms (peak = 2,160); raising the cap from 524K to 2.1M lifted surviving norm^2 at $T = 80$ from 0.593 -> 0.897 and at $T = 90$ from 0.446 -> 0.743.

## References

Bläser, Gullans, Hangleiter, Liu & Qiao (Sep 2026), Verifiable quantum advantage based on polynomials with planted structures, arXiv:2609.39918v1.

Deger et al. (Jul/Aug 2026), Efficiently simulable quantum circuits with large entanglement, magic, and non-Gaussianity via code-compiled tensor networks, arXiv:2607.08396v1.

Rudolph et al. (May 2025), Pauli Propagation: A Computational Framework for Simulating Quantum Systems, arXiv:2505.21606v1.

Kuo (Aug 2025), Quantum Algorithms for Gowers Norm Estimation, Polynomial Testing, and Arithmetic Progression Counting over Finite Abelian Groups, arXiv:2508.01231.

# The Refusal-to-Breakthrough Meta-Protocol (v1.0)

Formalized empirically from Phases 1–10 of the Functional P vs. BQP Algebraic Hybrid Engine

## 1. Core Principle: Limits Are Free Structural Information

Across Phases 1–10, every major leap in Hilbert-space scale (from $2^{16}$ to $2^{128}$ structured, $2^{64}$ all-to-all scrambling at $T = 105$, $2^{50}$ hub-coupled cubics, and $h = n/2$ Conjecture-28 recovery up to $n = 24$) followed a single repeatable pattern: a hard computational refusal was measured quantitatively, converted into an exact algebraic obstruction or negative certificate, and used to change coordinate frames.

## 2. The 5-Stage Breakthrough Loop

Stage 1 — Push to Exact Refusal (No Toy Scale): Run the current engine on full-scale targets until it hits a measurable wall (RAM cap, timeout, rank saturation, or support explosion) while enforcing machine-precision verification (err < 1e-12 or exact integer match) on smaller instances.

Stage 2 — Extract a Quantitative Negative Certificate (5-Second Rule): Before writing a new kernel, measure why the wall occurred in under 5 seconds of diagnostic code:

Example (Phase 4): Affine pullback closure (AFFINE_COORDINATE_COMPILER.md) predicted Phase 3's 50.7 s Pauli detonation in 5.74 ms (active_T = 46/90).

Example (Phase 8C): Measuring K_fixed across random dense cubics proved SAT subcube pruning decays to 0.0% at n = 20 because $\ker(M_{t_1}) \cap \ker(M_{t_2}) = {0}$.

Example (Phase 9B): Auditing SG-010 on 64q T = 90..115 proved $q_1 = w_{\text{opt}}$ identically (23, 27, 29, 37, 43), ruling out phase-row retirement on all-to-all scrambling without wasting a C build.

Stage 3 — Execute a Coordinate / Invariant Shift: Mine cross-domain structures (here: P-NP-main, In-Formation-Space-main, E-CPU-main, and SAT/UNSAT refutation engines) to switch from the failing coordinate system to one where the obstruction collapses:

Heisenberg Pauli weight $\longrightarrow$ Moving-Frame Matroid Cut-Width $w_j = \dim(P_j \cap F_j)$ (SG-008/SG-009).

Single-slice kernel walks at $h = n/2$ $\longrightarrow$ Dual-Side Extension-Space Avalanche $E(S) = \bigcap (A_{v_a} v_b)^\perp$ (OTG-002) + Intrinsic RREF $[I_h \mid M]$ Lookahead-UNSAT (gcpu_honey_cdcl + SG-033).

Primal Centroid block splitting $\longrightarrow$ Hub-Conditioned Direct-Sum Splitting (SPN-007).

Stage 4 — Realize in Bare-Metal C11+OpenMP with Zero-Overhead Data Structures: Once the invariant shift is verified in Python, eliminate hash tables, allocation overhead, and serial bottlenecks in C11+OpenMP (gcc -O3 -march=native -fopenmp):

Dense flat affine-basis arrays (bqp_phase7_sg009.c): 255× faster than 2M-term C Pauli on 64q T = 90 (198.3 ms vs. 50.7 s).

Disjoint-cube bit-slicing (bqp_phase8_sg009_mitm.c): 16× RAM cut (8.0 GB → 512 MB) conquering 64q T = 105 in 30.24 s.

OpenMP Corank-Ordered RREF Lookahead-UNSAT (bqp_phase10_rref_omp.c): 1.24M–2.7M nodes/sec, solving unstructured n = 32, h = 10 (1,024× collapse) in 36.0 ms and n = 18, h = 8 in 2.7 ms.

Stage 5 — Fold Back into the Unified Engine & Calibrate the Curve: Archive exact JSON telemetry, add the new kernel to Makefile and the router, and use the new failure boundary as Stage 1 of the next phase.

## 3. Empirical Breakthrough Curve (Phases 1 → 10)

| Phase | Wall Hit (Refusal) | Invariant Shift / Method | Verified Frontier Jump |
| --- | --- | --- | --- |
| Phase 1 | $2^{36}$ cubic IQP & $h/n = 0.60$ cliff | Centroid Algebra + Dickson Gauss-Sum | 36q scrambled (3.44 s), 32q planted (169 ms) |
| Phase 2 | Python speed & unstructured random cubics | C11+OpenMP Gray-Code + Kernel-Isotropy | 34q unstructured exact (2.28 s, 7.52B/s); 40q planted (4.7 ms) |
| Phase 3 | $2h - n = 2$ blind spot & Pauli memory cap | IKCIP + 2M-term Dynamic C Pauli | 28q h=15 (608 ms); 64q T=200 1D (0.36 ms, 74,067× faster) |
| Phase 4 | 64q T=90 Pauli detonation (50.7 s) & $h = n/2$ | Affine Pullback Closure + 3D ONS | 5.74 ms detonation predictor; n=18, h=9 exact 9/9 |
| Phase 5 | Fragmented solvers across regimes | Unified Self-Routing Production Engine | 7-benchmark suite verified in 8.0 s |
| Phase 6 | All-to-all Floodplain, $h=n/2$, Hub-Coupled | SG-009 + OTG-002/HONEY + SPN-007 | 128q T=416 (210 ms, peak=2); n=24, h=12 exact 12/12; 50q hub exact (25.3 s) |
| Phase 7 | Python SG-009 hash-table bottleneck | Bare-Metal Dense Affine-Basis SG-009 | 64q T=90 in 198 ms (255× faster); 64q T=100 in 20.4 s |
| Phase 8 | 6.9 GiB RAM wall at 64q T=105 (8.0 GB) | SAT SG-026 Bit-Slicing + Char-2 Arf Pruner | 64q T=105 exact in 512 MB (30.2 s); T=110 cliff mapped (w=37) |
| Phase 9 | Random sampling wall at $h = n/2$ | Native C11 CDCL + Intrinsic RREF `[I_h | M]` |
| Phase 10 | Fixed n=2h RREF & serial row-0 scan | Arbitrary-$(n,h)$ OpenMP Corank-Ordered RREF | 16q h=8 planted (18.3 ms); 18q h=8 (2.7 ms); 24q h=9 (131.9 ms); 32q h=10 (36.0 ms) |

## 4. Meta-Improvements for Phases 11+

Mandatory 5-Second Negative-Certificate Gate: Never port a heuristic to C11 until a 20-line Python invariant test confirms non-zero compression on the target regime (as Phase 8C and Phase 9B did).

Always Check Basis-Invariance & Return Codes: Never inspect only RREF basis vectors of a kernel (Phase 7B caught that K_x ∩ V is mixed across cosets), and always assert rc == 0 alongside machine-precision ground-truth tests.

Parallel Portfolio over Serial Pilots: Per SG-034.md, run structural/local-search heuristics and exact algebraic/CDCL provers concurrently on separate OpenMP threads rather than burning fixed serial pilot budgets.

Target the Exact Residual Obstruction: Every remaining wall is now sharply quantified: (a) 64q T >= 110 (w_opt >= 37) requires either distributed/out-of-core bit-slicing or controlled low-weight truncation; (b) h = n/2 above n = 24 requires breaking the $\tilde{O}(2^{n/2})$ seed barrier via algebraic/Groebner or CDCL-guided K_x coset selection; (c) unstructured cubics above 34q track the $\sqrt{6n}$ natural isotropic ceiling.

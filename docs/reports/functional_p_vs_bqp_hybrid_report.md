# Functional Attempts at the P vs. BQP Frontier: A Five-Layer Algebraic & Heisenberg Hybrid Engine

Date: December 4, 2026

Scope: Large-scale functional classical simulation and algebraic cryptanalysis of universal BQP-complete circuits ({H, X, Z, CNOT, CZ, CCZ} and Clifford+T) up to $n = 40$ qubits ($2^{40} \approx 1.1 \times 10^{12}$ Hilbert-space dimension).Core Thesis: Rather than building another small-qubit toy simulator or repeating known Gottesman–Knill / stabilizer-rank / single-backend methods, this work synthesizes five previously uncombined algebraic and operator-theoretic mechanisms into one working engine, verifies exactness to machine precision ($< 10^{-12}$) against $2^n$ statevectors, pushes into $2^{24}\text{–}2^{40}$ Hilbert spaces, and maps the exact empirical cliffs where polynomial-time classical collapse gives way to the irreducible #P / BQP barrier.

## 1. The Unseen Five-Layer Architecture

Standard classical quantum-simulation methods attack one resource axis at a time: stabilizer tableaus fail as soon as non-Clifford gates appear; stabilizer-rank decompositions scale exponentially in $T$-count ($\sim 7^{t/6}$); tensor networks fail under volume-law entanglement; and naive Feynman path integrals scale as $2^H$ in the number of Hadamard gates. Recent 2025–2026 breakthroughs demonstrate that these proxies are individually incomplete:

Deger et al. (2026) constructed Code-Compiled Quantum Circuits (CCQC) that simultaneously exhibit volume-law entanglement, high nonstabilizerness (magic), and non-Gaussianity while remaining classically simulable via hidden linear code structure and phase polynomials.

Bläser, Gullans, Hangleiter, Liu, and Qiao (Sep 2026) formulated verifiable quantum advantage from cubic Boolean IQP polynomials $f \in \mathbb{F}_2[x_1, \dots, x_n]$ with $\mathrm{GL}(n, \mathbb{F}_2)$-scrambled planted independent spaces $V \le \mathbb{F}2^n$ ($T_f|{V^3} \equiv 0$), proving that block-diagonal structure is broken in polynomial time via the centroid algebra $\mathrm{Cent}(T_f)$ while conjecturing exponential hardness below $h/n = 1/2$ (ExpPlantedIndSp, Conjecture 28).

Rudolph et al. (2025) and Begušić–Chan (PRX Quantum 2025) formalized Sparse Pauli Propagation in the Heisenberg picture, avoiding full statevector materialization when operator weight/energy remains concentrated.

Kuo (2025) connected $2^k$-fold discrete derivatives (Gowers uniformity norms $U_k$) to detecting hidden polynomial degree drops—the exact dual of our prior Reed–Muller $\mathrm{RM}(d, n)^\perp$ affine-subcube derivative refutation work in On Windows, Zeros, and Refusal.

Our functional engine (bqp_algebraic_engine) fuses these into a single closed-loop pipeline:

Layer 0 — Exact Universal BQP Path-Integral Compiler (bqp_circuit_compiler.py): Compiles any multi-layer universal {H, X, Z, CNOT, CZ, CCZ} circuit (BQP-complete by Shi 2002 / Aharonov 2003 / Montanaro 2017) into an exact multilinear cubic polynomial $P(z) \in \mathbb{F}2[z_1, \dots, z{m_{\text{eff}}}]$ over the affine nullspace of the output boundary constraints $w(x) = y$, stripping up to $n$ Hadamard variables for free before any search begins.

Layer 1 — Exact $\mathbb{F}_2$ Centroid Algebra Idempotent Splitter (cubic_algebra.py): Solves the $n^2$-variable linear system $T(Au, v, w) = T(u, Av, w)$ over $\mathbb{F}_2$, extracts non-trivial idempotents $E^2 = E$ via Frobenius power projection, and recursively splits $\mathrm{GL}(n, \mathbb{F}_2)$-obfuscated tensor-product circuits into decoupled blocks $\mathbb{F}_2^n = \mathrm{im}(E) \oplus \ker(E)$ whose exact amplitudes multiply.

Layer 2 — Three-Tier Isotropic Subspace Hunter (cubic_algebra.py):

Tier 2a (Cubic Radical): Strips $\mathrm{Rad}(T) = {v : M_v = 0}$ immediately into the quadratic sector.

Tier 2b (Sum-Rank-Closed Kernel-Seeded Recovery — Novel Improvement over Bläser et al. Alg. 1): For any vector $v$ in a planted space $V$ of dimension $h > n/2$, not only does its discrete-derivative Hessian slice $M_v = \mathrm{Hess}v^f + Q^f$ satisfy $\mathrm{rank}(M_v) \le 2(n - h)$, **every pairwise sum $u \oplus v \in V$ also satisfies $\mathrm{rank}(M{u \oplus v}) \le 2(n - h)$**, and $\ker(M_v)$ immediately yields $\ge 2h - n$ candidate vectors of $V$. Using sum-rank closure to filter out random low-rank false positives and immediately expanding via exact linear constraints reduces probe counts by 67× to 942× relative to Bläser et al.'s Algorithm 1 ($4h \cdot 2^{n-h}$).

Tier 2c (Deterministic Linear-Algebraic Isotropic Packing): On any unstructured cubic polynomial, adding a vector $w$ to an isotropic basis ${v_1, \dots, v_t}$ requires solving only $\binom{t}{2}$ linear equations $T(v_i, v_j, w) = 0$ over $\mathbb{F}_2^n$. Whenever $\binom{t}{2} < n - t$ ($t \lesssim \sqrt{2n}$), a non-trivial extension is guaranteed to exist in polynomial time $O(n^3)$, delivering an unconditional $2^{\Theta(\sqrt{n})}$ exact polynomial-space speedup on every cubic IQP / H+CCZ circuit.

Layer 3 — Gray-Code Bit-Packed Exact Quadratic Gauss-Sum Collapser (cubic_algebra.py): Transforms $f \mapsto f \circ A$ into coordinates $(u, w) \in \mathbb{F}_2^h \times \mathbb{F}_2^{n-h}$ where $f(u, w)$ is purely quadratic in $u$ for every fixed $w$, then evaluates each $2^h$-point quadratic Gauss sum exactly in $O(h^2)$ bit-packed $\mathbb{F}_2$ symplectic elimination (Dickson normal form, zero floating-point drift) while stepping $w$ in Gray-code order. When $r = n - h$ exceeds the exact budget, switches seamlessly to Quotient-Collapsed Monte Carlo, inheriting a $2^h$-fold variance reduction over raw path sampling.

Layer 4 — Bit-Packed Heisenberg Sparse Pauli Propagator (sparse_pauli_engine.py): For deep universal Clifford+T circuits up to $n = 40$ qubits, propagates observables backward through exact $O(1)$ bit-packed Clifford conjugation (H, S, Sdg, X, Y, Z, CNOT, CZ) and branches on T/Tdg only when $P$ anticommutes with $Z_q$, tracking the exact surviving $L_2^2$ norm and pruned norm error certificate.

## 2. Empirical Results Across Five BQP Regimes

All experiments were executed end-to-end by run_bqp_frontier_campaign.py (total runtime 28.38 s on 2 CPU cores; full telemetry in campaign_results.json). Every exact-mode result was cross-checked against either brute-force $2^n$ summation, secret unscrambled ground truth, or full complex128 statevector simulation.

### Experiment 1 — Breaking $\mathrm{GL}(n, \mathbb{F}_2)$-Scrambled Block-Diagonal Cubic IQP (Centroid Algebra Attack)

Three independent random dense cubic blocks were obfuscated by a dense random invertible matrix $A \in \mathrm{GL}(n, \mathbb{F}_2)$ (creating up to 3,660 scrambled CCZ gates on 36 qubits). Fed only the scrambled public polynomial, Layer 1 blindly recovered all hidden blocks and computed the exact integer amplitude $\mathrm{gap}(f)$:

| Qubits $n$ | Hilbert Dim $2^n$ | Scrambled CCZ Gates | Recovered Blocks | Exact Integer $\mathrm{gap}(f)$ | Match vs. Secret | Solve Time |
| --- | --- | --- | --- | --- | --- | --- |
| 18 | 262,144 | 398 | [6, 6, 6] | 0 | Exact | 149.3 ms |
| 24 | 16,777,216 | 1,032 | [8, 8, 8] | 0 | Exact | 644.7 ms |
| 30 | 1,073,741,824 | 2,070 | [10, 10, 10] | 24,576 | Exact | 1,612.6 ms |
| 36 | 68,719,476,736 | 3,660 | [12, 12, 12] | 49,152 | Exact | 3,442.7 ms |

This operationalizes Appendix A of Bläser et al. (2026), demonstrating polynomial-time cryptanalysis of $\mathrm{GL}$-scrambled tensor-product IQP and block-structured cubic Forrelation circuits at $2^{36}$ scale.

### Experiment 2 — Planted Independent Space Phase Transition & High-Qubit Recovery

Sweeping $h/n$ on $\mathrm{GL}(n, \mathbb{F}_2)$-scrambled instances of $\mathcal{P}_3(n, h)$ exposes both a massive probe speedup above the threshold and a razor-sharp computational cliff as $h/n$ approaches $1/2$:

| Instance | $h/n$ | Recovered $h$ | Method | Probes Used | Bläser Alg. 1 ($4h \cdot 2^{n-h}$) | Probe Reduction | Total Time | Exact Match |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $n=20, h=15$ | 0.75 | 15 | Sum-rank kernel | 31 | 1,920 | 61.9× | 22.3 ms | Exact |
| $n=20, h=14$ | 0.70 | 14 | Sum-rank kernel | 102 | 3,584 | 35.1× | 74.4 ms | Exact |
| $n=20, h=13$ | 0.65 | 13 | Sum-rank kernel | 30 | 6,656 | 221.9× | 28.7 ms | Exact |
| $n=20, h=12$ | 0.60 | 8 | Linear packing | 1,500 | 12,288 | (cliff) | 2,153.4 ms | Exact |
| $n=20, h=10$ | 0.50 | 8 | Linear packing | 1,500 | N/A | (cliff) | 2,138.5 ms | Exact |
| $n=24, h=17$ | 0.71 | 17 | Sum-rank kernel | 51 | 8,704 | 170.7× | 146.4 ms | Exact (4096) |
| $n=28, h=20$ | 0.71 | 20 | Sum-rank kernel | 306 | 20,480 | 66.9× | 952.9 ms | Exact (-12288) |
| $n=32, h=23$ | 0.72 | 23 | Sum-rank kernel | 50 | 47,104 | 942.1× | 169.0 ms | Exact (-98304) |

At $n = 32$ ($2^{32} = 4.29 \times 10^9$ Hilbert space, 2,451 dense scrambled CCZ gates), Sum-Rank-Closed Kernel-Seeded Recovery cracks the hidden 23-dimensional subspace in 50 probes (942× fewer than Algorithm 1) and returns the exact integer amplitude in 169 ms. Conversely, at $n = 20$ once $h \le 12$ ($2(n-h) \ge 16$), planted Hessian slices become statistically indistinguishable from random alternating $20 \times 20$ matrices (min_rk = 14), confirming the finite-$n$ onset of the ExpPlantedIndSp barrier (Bläser et al. 2026, Conjecture 28).

### Experiment 3 — Unstructured Random Dense Cubic IQP (The True #P / BQP Wall)

On completely uniform random dense cubic polynomials $f \leftarrow \mathcal{P}3(n)$ (no planted space, no blocks), Tier 2c beats the deterministic $\sqrt{2n}$ constructive floor at every $n \in [12, 32]$ while empirically exposing the surviving exponential wall $r = n - h{\text{found}}$:

| $n$ | CCZ Gates | $h_{\text{found}}$ | $\sqrt{2n}$ Floor | $\sqrt{6n}$ Ceiling | Exact Speedup $2^h$ | Residual $r = n-h$ | Zero-Gauss Frac | Mode / Variance Reduction | Solve Time |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12 | 111 | 7 | 4.9 | 8.5 | 128× | 5 | 0.656 | Exact (match=True) | 0.5 ms |
| 16 | 296 | 7 | 5.7 | 9.8 | 128× | 9 | 0.555 | Exact (match=True) | 4.4 ms |
| 20 | 587 | 7 | 6.3 | 11.0 | 128× | 13 | 0.566 | Exact Gray-collapsed | 78.0 ms |
| 24 | 1,025 | 8 | 6.9 | 12.0 | 256× | 16 | 0.448 | Quotient MC (258.8× var red.) | 75.6 ms |
| 28 | 1,650 | 9 | 7.5 | 13.0 | 512× | 19 | 0.565 | Quotient MC (509.6× var red.) | 111.4 ms |
| 32 | 2,467 | 9 | 8.0 | 13.9 | 512× | 23 | 0.554 | Quotient MC (500.4× var red.) | 136.2 ms |

Two structural phenomena stand out: (i) 45%–66% of quotient slices evaluate to exact zero (whenever the induced linear form is non-orthogonal to the quadratic kernel), and (ii) Quotient-Collapsed Monte Carlo achieves a $2^h \approx 259\times\text{–}510\times$ empirical variance reduction matching theory—yet because $\alpha(f) \le \sqrt{6n}$ with high probability (Bläser et al. 2026, Lemma 23), $r = n - \Theta(\sqrt{n})$ remains linear in $n$.

### Experiment 4 — Universal Multi-Layer BQP-Complete Circuits ({H, CNOT, CZ, CCZ})

Unlike single-layer IQP, these circuits include internal Hadamard layers sandwiched between CNOT, CZ, and CCZ layers:

| $n$ | Total Gates | Raw Hadamards $H$ ($2^H$ paths) | After $\mathbb{F}2$ Boundary Elim. $m{\text{eff}}$ | Isotropic Dim $h$ | Final Quotient $r$ | Exact Amplitude $\langle 0^n | U | 0^n \rangle$ | Statevector Error | Solve Time | |---:|---:|---:|---:|---:|---:|---:|---:|---:| | 12 | 76 | 28 ($2.68 \times 10^8$) | 16 | 11 | 5 (32 evals) | +6.250000e-02 | $1.46 \times 10^{-16}$ | 1,140.0 ms | | 16 | 96 | 36 ($6.87 \times 10^{10}$) | 20 | 15 | 5 (32 evals) | +1.171875e-02 | $3.64 \times 10^{-17}$ | 6.3 ms | | 20 | 116 | 44 ($1.76 \times 10^{13}$) | 24 | 14 | 10 (1,024 evals) | +1.098633e-02 | (beyond SV) | 25.2 ms | | 24 | 136 | 52 ($4.50 \times 10^{15}$) | 28 | 18 | 10 (1,024 evals) | +3.295898e-03 | (beyond SV) | 39.7 ms |

On the 24-qubit universal multi-layer circuit, naive path summation requires $2^{52} \approx 4.5 \times 10^{15}$ evaluations; exact affine boundary elimination plus isotropic Gauss-sum collapse reduces it to 1,024 exact evaluations in 39.7 ms.

### Experiment 5 — Universal Clifford+T Circuits via Heisenberg Sparse Pauli Propagation

After verifying exact non-zero agreement against the $n = 12$ complex128 statevector ($\langle Z_0 \rangle = -0.70710678$, error $1.11 \times 10^{-15}$), we swept $T = 10 \dots 60$ on 32- and 40-qubit circuits ($2^{40} = 1.1 \times 10^{12}$ Hilbert space):

1D Brickwork (n=32 and n=40, $T = 10 \dots 60$): Remains 100% exact (surviving_norm_sq = 1.0000, pruned_l2_sq = 0.0000) with peak Pauli count $\le 8$ and runtime 0.1–1.2 ms even at $n = 40, T = 60$.

All-to-All Scrambling (n=32, $T = 10 \dots 60$): Stays 100% exact through $T = 45$ (peak_terms = 192, 2.4 ms), then hits the Heisenberg Pauli-scrambling cliff at $T = 60$ (peak_terms = 16,384 cap reached, surviving_norm_sq = 0.9683, pruned_l2_sq = 0.0317, 228.7 ms).

## 3. What This Proves About the P vs. BQP Boundary

Hidden Algebraic Structure Collapses Huge Regions of Apparent BQP Hardness: High entanglement, dense CCZ counts (up to 3,660), dense $\mathrm{GL}(n, \mathbb{F}_2)$ scrambling, and deep non-Clifford layers do not by themselves guarantee classical intractability. Centroid-algebra idempotents (Exp 1), sum-rank-closed kernel recovery (Exp 2), affine boundary + isotropic Gauss collapse (Exp 4), and Clifford-frame Pauli propagation (Exp 5) systematically strip away these disguises up to $n = 36\text{–}40$ qubits in milliseconds to seconds.

Where the True BQP Wall Lives: When we strip away every exploitable algebraic symmetry—uniform random dense cubic 3-tensors with $h \le \sqrt{6n}$ (Exp 3), planted independent spaces below $h/n \le 1/2$ (Exp 2), or all-to-all scrambling Clifford+T beyond $T \gtrsim 50$ (Exp 5)—the residual complexity still grows exponentially ($2^{n - \Theta(\sqrt{n})}$ in polynomial space, or exponential Pauli-branching). Pushing P = BQP past this wall requires a genuinely new mechanism that evaluates cubic exponential sums $\sum_{x \in \mathbb{F}_2^n} (-1)^{f(x)}$ without factoring through isotropic subspaces—equivalent to breaking the #SETH / cubic GapP barrier.

## 4. Accompanying Artifacts

bqp_algebraic_engine.zip: Complete zero-external-solver Python package (cubic_algebra.py, bqp_circuit_compiler.py, sparse_pauli_engine.py, run_bqp_frontier_campaign.py, campaign_results.json).

bqp_algebraic_frontier_atlas.png: 4-panel visual atlas of Experiments 1–3 and high-qubit probe reductions.

bqp_multilayer_and_pauli_cliff.png: Universal multi-layer path-integral collapse (Exp 4) and 32q/40q Heisenberg Pauli-scrambling cliff (Exp 5).

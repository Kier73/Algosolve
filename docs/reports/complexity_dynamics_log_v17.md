# External Computation & Complexity Dynamics Log

Empirical ledger of external algorithms, formulas, and structural complexity dynamics observed using AlgoSolve.

## Entry 01 — Galois-Field Cubic Trace $\operatorname{Tr}{\mathbb{F}{2^m}/\mathbb{F}_2}(x^7)$

Domain: Finite Fields / Coding Theory / Walsh–Hadamard Character Sums

Formula: $f(x) = \operatorname{Tr}{\mathbb{F}{2^m}/\mathbb{F}_2}(x^7)$ expanded into exact degree-3 ANF over $\mathbb{F}_2^m$ (114, 180, 259 cubic triples for m = 12, 14, 16).

Observed Results:

m = 12: hidden isotropic h = 6/12 (50.0%), exact sum S = -48 (0.70 ms)

m = 14: hidden isotropic h = 7/14 (50.0%), exact sum S = 0 (1.61 ms)

m = 16: hidden isotropic h = 7/16 (43.8%), exact sum S = 0 (1.76 ms)

Complexity Dynamic Revealed: Despite being algebraically dense (unlike sparse shift registers or lattices), Galois field structure induces near-$m/2$ isotropic subspaces—right at the dense cubic hardness threshold. Simultaneously, exact evaluation blindly recovered the Galois bijection law: $7 \mid (2^m - 1) \iff 3 \mid m$, producing a non-zero character sum (-48) at m = 12 and exact cancellation (0) whenever $x \mapsto x^7$ is bijective (m = 14, 16).

## Entry 02 — Cyclic Cubic Stream-Cipher Combiners (n = 20, 24, 30, 36)

Domain: Symmetric-Key Cryptanalysis (Trivium/Grain-style Nonlinear Filter Functions)

Formula: $f(x) = \sum_i x_i x_{i+1} x_{i+3} + \sum_{i\text{ even}} x_i x_{i+2} x_{i+5} + \sum_i x_i x_{i+2} + a \cdot x \pmod 2$ on cyclic indices.

Observed Results:

n = 20 ($1.05\text{M}$ inputs): h = 9/20 (512×), W_f(a) = -1,024 (1.08 ms)

n = 24 ($16.8\text{M}$ inputs): h = 10/24 (1,024×), W_f(a) = -1,024 (2.72 ms)

n = 30 ($1.07\text{B}$ inputs): h = 11/30 (2,048×), W_f(a) = +16,384 (72.85 ms)

n = 36 ($68.7\text{B}$ inputs): h = 13/36 (8,192×), W_f(a) = 0 (1.41 s)

Complexity Dynamic Revealed: Local cyclic coupling leaves massive hidden isotropic subspaces (36%–45% of the entire state) even when every bit mixes cyclically across the register. Finding an $h$-dim isotropic subspace of a cubic filter automatically discovers a higher-order differential / cube-attack subspace on which the cipher collapses to a pure quadratic—evaluating exact Walsh biases on $2^{36}$ inputs without an $O(n 2^n)$ FWT.

## Entry 03 — 2D Triangular 3-Spin Ising Torus & Blind Frustration Detection (3×6, 3×7, 4×6, 4×8, 6×6)

Domain: Statistical Physics (3-Body Ising Spin Glass at the Parity Point)

Formula: $H(x) = \sum_{(x,y) \in \mathbb{Z}{L_x} \times \mathbb{Z}{L_y}} x_{x,y} x_{x+1,y} x_{x,y+1} + \sum_{x+y \text{ odd}} x_{x,y} \pmod 2$; exact partition sum $Z = \sum_{x} (-1)^{H(x)}$.

Observed Results:

3×6 (N = 18, $3 \mid L_x, L_y$): h = 9/18 (50.0%), Z = -192 (0.53 ms)

3×7 (N = 21, $3 \nmid 7$): h = 10/21 (47.6%), Z = -768 (0.98 ms)

4×6 (N = 24, $3 \mid 6$): h = 12/24 (50.0%), Z = 0 (0.76 ms)

4×8 (N = 32, $3 \nmid 8$, $4.29\text{B}$ states): h = 10/32 (31.2%), Z = +163,840 (431.6 ms)

6×6 (N = 36, $3 \mid 6$, $68.7\text{B}$ states): exact Z = -774,144 — accelerated from 2,706.9 ms (h = 12/36) down to 54.84 ms (h = 18/36, 262,144× collapse — 49.4× faster!) after folding the hypergraph independent-set pre-pass directly into algosolve.cubic!

Complexity Dynamic Revealed: Purely from the algebraic cubic tensor—with zero geometric metadata—the maximum isotropic ratio $h/N$ acts as an algebraic order parameter for geometric frustration: periodic dimensions divisible by 3 admit unfrustrated 3-sublattice colorings (h/N = 0.500), while non-divisible boundaries frustrate the sublattice and drop $h/N$ sharply.

System Upgrade Applied: Added find_hypergraph_independent_basis directly into algosolve.cubic so coordinate-aligned lattice independent sets are captured in $O(\vert{}\text{triples}\vert{})$ prior to RREF search.

## Entry 04 — Combinatorial Phase Transitions: Additive (Schur, Van der Waerden) vs. Symmetric Clique (Ramsey) UNSAT

Domain: Ramsey Theory & Additive Combinatorics (CDCL SAT/UNSAT)

Observed Results:

Schur $S(3) = 13$: N = 13 SAT (10 conflicts, 0.192 ms, witness [[1,4,7,10,13],[2,3,11,12],[5,6,8,9]]); N = 14 UNSAT (48 conflicts, 0.179 ms).

Grötzsch Graph ($M_4$, triangle-free): 3-coloring UNSAT (26 conflicts, 0.114 ms); 4-coloring SAT (0 conflicts, 0.075 ms).

Van der Waerden $W(2; 3, 4) = 18$ & $W(2; 3, 5) = 22$: N = 17 SAT (1 conflict, 0.188 ms), N = 18 UNSAT (30 conflicts, 0.144 ms); N = 21 SAT (47 conflicts, 0.174 ms), N = 22 UNSAT (105 conflicts, 0.310 ms).

Ramsey $R(3, 4) = 9$: K_8 SAT (27 conflicts, 0.123 ms); K_9 UNSAT (11,643 conflicts, 174.98 ms).

Complexity Dynamic Revealed: Despite comparable clause counts (160 vs. 210), proving Ramsey K_9 UNSAT required 111× more conflicts than VdW N = 22. Additive progressions sit on a rigid 1D line (2-fold reversal symmetry), whereas K_9 carries $9! = 362,880$-fold permutation symmetry—illustrating cleanly that automorphism group size, not raw variable/clause count, drives resolution/CDCL refutation blowup unless symmetry-breaking constraints are added.

## Entry 05 — Fault-Tolerant Stabilizer QEC Scaling (4×, 7×, 9× Steane [[7,1,3]], up to 63q, 84T)

Domain: Fault-Tolerant Quantum Error Correction (Clifford+T Moving-Frame Amplitude)

Formula: $B \in {4, 7, 9}$ logical Steane [[7,1,3]] blocks (28, 49, 63 physical qubits), transversal CNOT chain, transversal T across all $7B$ qubits, plus second transversal H + T layer on the first 3 blocks (49, 70, 84 total T-gates).

Observed Results:

4× Steane (28q, 49 T-gates, $2^{28}$): raw_w = 12 → opt_w = 9 (512 states), |<0|phi>|^2 = 9.4576e-03 (7.36 ms)

7× Steane (49q, 70 T-gates, $2^{49}$): raw_w = 21 → opt_w = 15 (32,768 states), |<0|phi>|^2 = 1.0467e-03 (23.0 ms)

9× Steane (63q, 84 T-gates, $2^{63} = 9.22 \times 10^{18}$): raw_w = 27 → opt_w = 19 (524,288 states — 17.6 trillion× smaller than $2^{63}$), |<0|phi>|^2 = 2.4129e-04 (48.35 ms)

Complexity Dynamic Revealed: Across $B$ entangled [[7,1,3]] blocks, raw cut-width scales as $3B$ and commutation-DAG reordering collapses it to the exact linear law opt_w = 2B + 1 (9, 15, 19)—just 2/7 (28.6%) of the physical qubit count. Stabilizer code redundancy converts 5/7 of physical qubits into zero-branching symplectic constraints in the moving frame.

## Entry 06 — Lex-Leader Symmetry Breaking & Clause-Database Drag (Ramsey R(3,4) K_9)

Domain: Ramsey Theory / CDCL Symmetry Breaking (algosolve.sat)

Observed Results:

K_8 (SAT): 7 conflicts, 0.165 ms

K_9 baseline (UNSAT, 36 vars, 210 clauses): 11,629 conflicts, 115,930 propagations, 181.24 ms

K_9 + 7 binary vertex-0 lex-leader clauses ($x_{0,1} \ge \dots \ge x_{0,8}$, 217 clauses): 200 conflicts (58.15× / 98.28% reduction), 1,679 propagations, 0.672 ms (269.7× speedup!)

Complexity Dynamic Revealed: Adding just 7 binary clauses (+3.3% size) collapses $8! = 40,320$ neighbor permutations into 9 monotone prefix classes. Notably, wall-clock speedup (270×) exceeds conflict reduction (58×) by nearly 5× because per-conflict watch-list cost rises super-linearly (3.36 µs → 15.59 µs/conflict) as learned clauses accumulate.

## Entry 07 — Tseitin XOR-Contradictions: Topology Separation & 24,738× Algebraic Gap

Domain: Proof Complexity (Resolution / CDCL vs. $\mathbb{F}_2$ Linear Algebra)

Observed Results:

At identical size (n = 40, 60 vars, 160 clauses): bounded-treewidth 3-regular prism ($\text{tw} = 3$) takes 398 conflicts (0.795 ms), whereas a 3-regular expander takes 7,940 conflicts (38.40 ms — 20× more conflicts, 48× slower).

On 2D grids (3×3 to 8×8): CDCL blows up exponentially to 64,558 conflicts (1,731.68 ms) on 8×8 (112 vars, 392 clauses), while algosolve.gf2.gf2_rank proves the exact same contradiction in 0.070 ms (24,738× faster).

Complexity Dynamic Revealed: Pure CDCL scales linearly with bounded treewidth (n = 100 prism: 1,157 conflicts, 4.48 ms) but exponentially with graph separator width, whereas Gaussian elimination over $\mathbb{F}_2$ collapses the entire family to $O(n^3)$ sub-millisecond verification.

## Entry 08 — Random 3-SAT Phase Transition ($n = 60$, 3,400 Instances) & Human vs. CDCL Hardness

Domain: Average-Case Phase Transitions & Constraint Satisfaction (algosolve.sat)

Observed Results:

Across 3,400 random 3-SAT solves ($\alpha = 3.50..5.00$, 200 instances/$\alpha$): 50% SAT crossover lands at $\alpha \in [4.30, 4.40]$; overall mean conflicts peak right-shifted at $\alpha = 4.60$ (81.54 conflicts).

Under-constrained UNSAT anomaly: Rare UNSAT instances at $\alpha = 3.60$ average 143.5 conflicts (9.7× harder than SAT at the same $\alpha$, 14.8), then drop monotonically to 73.4 at $\alpha = 5.00$ as extra clauses shorten resolution proofs.

Human vs. CDCL inversion: 9×9 Inkala 2012 and AI Escargot Sudokus (729 vars, 12,011 clauses) solve in 12–34 conflicts (3.7–4.3 ms), 42×–68× faster than 36-var Ramsey $K_9$.

## Entry 09 — Galois-Field Kasami/Welch Cubics $\operatorname{Tr}(x^d)$ & Linear-Mask Radical Gating

Domain: Finite Fields, Coding Theory & Cryptographic Walsh Spectra (algosolve.cubic)

Observed Results:

Across $m \in {12, 14, 16, 18}$ and $d \in {7, 11, 13, 21, 73}$: every even $m$ guarantees $h/m \ge 0.500$ via subfield trace annihilation on $\mathbb{F}{2^{m/2}} \subset \mathbb{F}{2^m}$, while greedy coordinate packing sees only h = 4–5.

Super-half-dimension collapse: Resonance at $d = 73$ ($k = 3$) creates a 3D cubic radical at $m = 12$ (h = 9/12 = 0.750, 0.51 ms) and reaches h = 12/18 = 0.667 (4,096× collapse, 3.91 ms) at $m = 18$.

Linear-mask ($a \cdot x$) radical gating: Isotropic structure and coset ranks $\operatorname{rank}(Q_w)$ are strictly invariant under linear masks, but on degenerate cosets ($\operatorname{rank}(Q_w) < h$), an isotropic mask component $a|_V \neq 0$ toggles radical cancellation rather than merely flipping Dickson Arf sign (killing 246/256 = 96.1% of active cosets on cyclic(1,2) n = 24).

## Entry 10 — CSS Pivot-Separation Immunity & Code Crossover in Stabilizer QEC

Domain: Fault-Tolerant Quantum Error Correction (algosolve.circuit)

Observed Results:

In 1-layer and 2-layer transversal ${H, \text{CNOT}, \text{CZ}, T}$ circuits up to $B = 4$ blocks (36 qubits, 72 T-gates), Rotated Surface [[9,1,3]] stays locked at opt_w = 2 (14.33 ms) and Steane [[7,1,3]] stays locked at opt_w = 4 (13.92 ms), whereas non-CSS Perfect [[5,1,3]] blows up linearly as opt_w(B) = 4B + 1.

Doubly-even self-dual phase immunity: Adding CSS-breaking $HSH$ layers breaks Surface [[9,1,3]] (opt_w = 4, 9, 12, 17), while Steane [[7,1,3]] remains completely frozen at opt_w = 4 across all $B = 1..4$.

3-layer universal crossover: Under 3-layer T-H-T-H-T, width scales with per-block $X$-stabilizer rank $r_X$: Surface opt_w = 4B + 2 (6, 10, 14, 18) vs. Steane opt_w = 3B + 5 (6, 11, 14, 17) — Steane crosses below Surface at $B = 4$ (17 < 18).

System Upgrade Applied: Fixed 1-lookahead bit-slicing stagnation in algosolve.circuit when bottleneck cut multiplicity exceeds 1.

## Entry 11 — 3D Fracton Ising Non-Local Isotropy & Helical-Twist Power-of-Two Collapse

Domain: 3D Statistical Physics / Fracton Order (algosolve.cubic)

Observed Results (3×3×3 = 27 sites & 3×3×4 = 36 sites, $2^{36} = 68.7\text{B}$ spins):

On 3×3×3 fracton_diag PBC, RREF lifts h_greedy = 12 → 16 (h/N = 0.5926, 65,536× collapse, 0.55 ms) using 12 non-coordinate $\mathbb{F}_2$-rotated basis vectors, and the partition sum factors as an exact cube: $Z = 4,741,632 = 168^3$.

Pure power-of-two collapse under helical twist: Adding a single helical shear (TWIST) to 3×3×4 fracton_diag collapses all 68.7 billion spin states to an exact power of two: Z = 134,217,728 = 2^{27} (24.69 ms).

Boundary anisotropy: Opening $xy$ (TUBE) cuts $N = 36$ layered_2tri runtime by 600× (434.8 ms → 0.68 ms), whereas opening $z$ (SLAB) leaves $h/N$ unchanged at 0.3889.

## Entry 12 — Zero-Dependency Bare-Metal EmbeddingGemma-2 Runtime (algosolve.eg2)

Domain: Neural Transformer Inference (C11+OpenMP + mmap Safetensors + Pure-Python SentencePiece)

System Upgrade Applied: Added algosolve.eg2 (algo_bf16_matvec, algo_rmsnorm_gemma, algo_geglu_tanh, PureSentencePieceTokenizer, SafetensorsMMap, EmbeddingGemma2Runtime) directly into algosolve.

Observed Results: Parsed the real 4.69 MB 262,144-vocab tokenizer.model protobuf in 514.4 ms (zero sentencepiece dependency) and executed the full 24-layer EmbeddingGemma-2 text backbone (20 sliding + 4 full attention, hidden=512, inter=2048, 512→768 + MRL 128d) on 29 real tokens in 2.38 s (~82 ms/token) on 2 CPU cores.

## Entry 13 — structural-vision & vl-math Cross-Fusion: Exact-Rational BF16 Parity (487× Speedup) & Weighted Matroid Möbius Basis

Domain: Formal Verification (vl-math), Exact-Rational Neural Realization (structural-vision), and Matroid Query Complexity

System Upgrade Applied: Upgraded algo_bf16_matvec to exact binary64 accumulation and added algo_bf16_linear_rne (f64_to_bf16_rne single-rounding IEEE 754 RNE) directly into algosolve to match structural-vision.operator.linear.bf16.exact-rational-round.v1 bit-for-bit.

Observed Results:

Bit-exact BF16 parity (64×512): 64/64 (100% bit-exact) against structural_vision.binary_float's exact Fraction verifier — 0.259 ms vs. 126.2 ms (487× faster).

Full EmbeddingGemma-2 FFN layer (2048×512): 2,048/2,048 (100% bit-exact vs. Python math.fsum + exact RNE) — 0.734 ms vs. 93.5 ms (127× faster).

Lean-verified WeightedMatroidGreedy on Degree-3 $\mathbb{F}_2$ Cubics: Under Hamming-weight query costs, weighted matroid greedy selects the exact Reed–Muller Möbius ball $B(0, 3)$ (42/42 at n = 6, 93/93 at n = 8, zero weight $\ge 4$ queries); supplying a known $h$-dim isotropic subspace $V$ removes exactly $\binom{h}{3}$ weight-3 probes (56 → 52 at n = 8, h = 4).

Complexity Dynamic Revealed: Exact rational BF16 semantics require zero speed penalty when lowered to binary64 accumulation with single-rounding RNE (0.734 ms per 1M-parameter FFN projection), and active polynomial identification (LinearAcquisitionEngine) dualizes directly with isotropic subspace compression—each $h$-dim isotropic subspace deletes $\binom{h}{3}$ dimensions from the minimum-cost matroid query basis.

## Entry 14 — End-to-End structural-vision Realizer Verification, Koopman Isotropic Rank Collapse & Non-Abelian $D_4$ Hankel Irrep Recovery

Domain: Verified Neural Realization (algosolve.sv_bridge), $\mathbb{F}_2$ Polynomial Koopman Observers, and Non-Abelian Weighted Automata (structural-vision)

System Upgrade Applied: Finalized algosolve.sv_bridge.make_c11_bf16_realizer with full RealizationResponse contract parity and chunked 64 KB multi-window Safetensors streaming (MAX_WINDOW = 65536), enabling AlgoSolveBF16LinearRealizer to serve arbitrarily large multi-window BF16 linear layers inside structural-vision's RealizerRegistry with independent exact-rational verification.

Observed Results:

End-to-End RealizerRegistry + BF16LinearVerifier:

64×512 (1 window, 64 KB): 3.615 ms vs. 13.235 ms Python baseline (3.7× end-to-end including canonical JSON/SHA-256 receipt generation); 100% SHA-256 (fde3b0adebd5c69b...) and canonical output_digest match; verified by structural-vision.python-bf16-linear-exact-rational-verifier (receipt_verified = True).

512×512 (8 × 64 KB chunked windows): 7.508 ms vs. 85.370 ms Python baseline (11.4× end-to-end speedup); 100% SHA-256 and canonical output_digest exact match.

$\mathbb{F}_2$ PolynomialKoopmanObserver Feature-Rank Collapse:

4-bit quadratic NLFSR (16 states): feature_dim = 15, basis_terms = 15, status = exact, verified = True (14.47 ms).

5-bit cubic NLFSR (32 states): feature_dim = 27, basis_terms = 58, status = exact, verified = True (87.57 ms).

5-bit isotropic-block cubic dynamics ($V = \operatorname{span}(x_0, x_1, x_2)$ linearly self-closed, $W = \operatorname{span}(x_3, x_4)$ cubic-coupled via $x_0 x_1 x_2$): observing inside $V$ collapses Koopman rank to feature_dim = 3, basis_terms = 3 (2.10 ms), whereas observing the coupled complement $W$ expands to feature_dim = 14, basis_terms = 66 (50.22 ms, 22× monomial basis blowup, 23.9× slower) — still strictly below the unfactored 5-bit cubic NLFSR (14 < 27).

GroundGuidedHankelRefinement on Non-Abelian $D_4 = \langle T, H \mid T^4 = H^2 = 1, HTH = T^{-1} \rangle$ (8 states):

Faithful 2D irrep observable ($\cos(\pi k / 2)$): certified in 1 refinement (14.44 ms, closure = True, verified = True) with minimal Hankel dimension 2 — automatically recovering the exact dimension of the faithful 2D irreducible representation of $D_4$.

Reflection-breaking asymmetric phase & identity indicator $\delta_{(0,0)}$: both lift minimal Hankel dimension to the full 8-dimensional regular representation (5 refinements, 488.79 ms / 445.69 ms, closure = True, verified = True).

Complexity Dynamic Revealed: Exact Koopman feature rank and certified Hankel dimension obey the same algebraic invariant-subspace law across nonlinear $\mathbb{F}_2$ dynamics and non-abelian phase automata: observables aligned with an isotropic or irreducible invariant subspace collapse complexity to the subspace/irrep dimension ($3$ vs. $27$ on 5-bit cubics; $2$ vs. $8$ on $D_4$), while a single coupling or symmetry-breaking term excites the full monomial or regular representation.

## Entry 15 — Native C11 $\mathbb{F}_2$ Koopman Linearization, $O(\log T)$ Ultra-Horizon Prediction & 32-Bit Quotient Navigation (algosolve.koopman)

Domain: Nonlinear $\mathbb{F}_2^n$ Dynamical Systems, Control & Shortest-Path Navigation (algosolve.koopman)

System Upgrade Applied: Added three native C11 kernels (algo_koopman_closure, algo_koopman_predict_pow, algo_koopman_navigate_u64) and the algosolve.koopman module (KoopmanModel, build_koopman_closure, discover_predictable_observables, simulate_nonlinear). Uses sparse 64-bit monomial ANF algebra and open-addressing pivot echelon reduction to discover exact finite-dimensional Koopman linearizations without enumerating the $2^n$ state space, then executes $O(d^3 \log T)$ bit-packed $\mathbb{F}_2$ matrix exponentiation and quotient-space shortest-path BFS.

Observed Results:

Exact Parity & Speedup vs. Python PolynomialKoopmanObserver (structural-vision):

5-bit cubic NLFSR (dim = 27): 0.280 ms vs. 92.20 ms (329.0× faster, 32/32 states exact at $T = 50$).

5-bit isotropic complement $W$ (dim = 14): 0.190 ms vs. 53.94 ms (284.3× faster).

$O(\log T)$ Ultra-Horizon Complexity Negation (12-bit coupled nonlinear system, 4,096 states):

Exact Koopman closure (dim = 27) discovered in 0.108 ms.

At $T = 50,000$: 0.132 ms vs. 74.13 ms direct simulation (562× faster, exact parity).

At $T = 10^{12}$ and $T = 2^{60} \approx 1.15 \times 10^{18}$ steps: exact prediction completes in 0.050 ms (50 µs).

32-Bit (4.29B-State) Multi-Action Controlled Nonlinear Navigation:

On a 32-bit, 3-action (shift, mix, kick) system with a 24-bit cubic bath, algo_koopman_closure discovered the exact 19-dimensional Koopman quotient (80 basis terms) in 0.243 ms with zero state-space enumeration.

algo_koopman_navigate_u64 solved all 16/16 4-bit nonlinear sensor targets in 3.216 ms total (16/16 independently verified on the full 32-bit ground-truth simulator); hardest target (1, 1, 0, 1) reached in 4 steps (('mix', 'shift', 'kick', 'mix'), 60 quotient states visited, 0.458 ms).

Automatic Hidden-Manifold Discovery (16-bit, 65,536-state coupled system):

Full coordinate sweep (614.67 ms) automatically separated the system into four exact complexity tiers: linear core x0..x3 (dim = 4, 0.04–0.06 ms), quadratic shell x4..x7 (dim = 14, 0.05–0.06 ms), cubic shell x8..x11 (dim = 18, 0.05–0.06 ms), and self-coupled chaotic cubic core x12..x15 (dim = 122–125, ~149k terms, 147–151 ms — 0.19% of $2^{16}$).

Nonlinear Feedback Phase Transition (10-bit NLFSR, 1,024 states):

Linear feedback closes at dim = 10 (10 terms, 0.17 ms), whereas injecting a single self-recurrent quadratic monomial (x1 * x2) triggers an immediate phase transition past dim = 256 (111,890 terms, 100.99 ms).

Complexity Dynamic Revealed: Feedforward (DAG-stratified / isotropic-driven) nonlinearity remains algebraically tame even at cubic degree (dim = 4 → 18 in 0.05 ms), whereas a single self-recurrent nonlinear term inside a feedback cycle causes algebraic degree to double per cycle until the Koopman span saturates $O(2^n)$. Separating DAG-stratified invariant manifolds via discover_predictable_observables and operating in their exact Koopman quotient negates both $O(T)$ horizon complexity (to $O(\log T)$) and $O(2^n)$ navigation complexity (to quotient BFS).

## Entry 16 — Dual Koopman Complexity Negation: Backward Fixed-Point Invariant Distillation & Bidirectional MITM Navigation (algosolve v1.6)

Domain: Nonlinearly Scrambled $\mathbb{F}_2^n$ Dynamical Systems, Exact Conservation Law Discovery, and High-Diameter Reversible Control (algosolve.koopman)

System Upgrade Applied: Added two native C11+OpenMP kernels (algo_koopman_pullback_batch and algo_koopman_navigate_bidir_u64 with $\mathbb{F}2$ Gauss-Jordan matrix inversion) plus distill_koopman_invariants and KoopmanModel.navigate_bidir into algosolve. Rather than expanding outward from a chosen coordinate, distill_koopman_invariants computes exact symbolic pullbacks $U{F_a}(M_D)$ once in C11+OpenMP and contracts inward via exact $\mathbb{F}2$ nullspace fixed-point iteration $S{k+1} = \bigcap_a {g \in S_k : U_{F_a}(g) \in S_k}$ to extract the provably maximal degree-$\le D$ Koopman-invariant subspace $S_\infty$ and all non-trivial conservation laws $g(F_a(x)) = g(x)$ across all $2^n$ states without enumerating a single state.

Observed Results:

Breaking the Nonlinear Scrambling Wall (12-bit Feistel-conjugated chaotic system $F = \Phi \circ G \circ \Phi$):

Forward Koopman sweep (discover_predictable_observables): 0/12 raw coordinates exact — every single coordinate $x_0 \dots x_{11}$ hits truncated_dim at dim = 128 (> 112,000 terms/coord, 1,686.91 ms).

Backward Fixed-Point Distillation (distill_koopman_invariants, $D = 2$, $P = 79$): Converges in 8 iterations and 2.83 ms (596× faster than the failed forward sweep), distilling distilled_dim = 6 exact nonlinear linearizing coordinates and automatically recovering the hidden 3-term nonlinear conservation law $g_{\text{cons}}(x) = x_4 \oplus x_9 x_{10} \oplus x_5 x_{11}$ (independently verified on 4,096 / 4,096 states).

Exact ultra-horizon prediction on distilled nonlinear features: 100% parity at $T = 5,000$ vs. direct 12-bit simulation, and $T = 2^{60}$ in 0.036 ms (36 µs).

Multi-Action Common Invariant Distillation + Scrambled Navigation (12-bit, 3 competing nonlinear actions):

Distilled the exact 6-dimensional common nonlinear manifold + shared conservation law across shift, mix, and kick (each with a distinct chaotic quadratic bath) in 5.23 ms (8 iterations), then navigated 3 nonlinear features simultaneously in 0.275 ms (len = 3, ('shift', 'shift', 'kick'), 13 quotient states visited, ground-truth verified).

High-Diameter Bidirectional Meet-in-the-Middle Navigation (24-bit, 16.77M-state, 4-action reversible system, dim = 25):

Depth 8: Unidirectional BFS visits 27,412 states (12.66 ms) vs. Bidirectional 605 states (3.37 ms, 45.3× fewer states).

Depth 10: Unidirectional fails (500,000 cap, 148.27 ms) vs. Bidirectional len = 10 in 1,700 states (4.33 ms).

Depth 12: Unidirectional fails (500,000 cap) vs. Bidirectional len = 12 in 7,488 states (7.09 ms).

Depth 14: Unidirectional fails (500,000 cap) vs. Bidirectional finds a strictly shorter optimal path (len = 13 < 14) in 10,690 states (8.25 ms, ground-truth verified).

Complexity Dynamic Revealed: Forward Koopman expansion is brittle to coordinate representation — a single quadratic Feistel conjugation blinds forward closure across 100% of raw coordinates (0/12 exact, 1,687 ms). Dualizing the search to backward fixed-point contraction $S_{k+1} = \bigcap_a U_{F_a}^{-1}(S_k)$ over $M_D$ is strictly invariant to degree-$\le D$ nonlinear coordinate scrambling (2.83 ms, 596× faster), turning apparent chaos back into exact $O(\log T)$ linear prediction and $O(b^{L/2})$ bidirectional navigation.

## Entry 17 — Adjoint Singular Navigation, Cubic ($D=3$) Scrambling Breakthrough & Exact Rational ($\mathbb{Q}$) Koopman Distillation (algosolve v1.7)

Domain: Non-Invertible (Singular) Control Navigation, Degree-3 Nonlinear Conjugations, and Exact Arbitrary-Precision Rational ($\mathbb{Q}$) Dynamical Systems (algosolve.koopman, algosolve.rational_koopman)

System Upgrade Applied:

Added native C11+OpenMP algo_koopman_navigate_adjoint_u64 (KoopmanModel.navigate_adjoint), which executes meet-in-the-middle shortest-path navigation on non-invertible (singular) actions and partial affine-hyperplane readout goals $C v = y^*$ by pulling back the readout operator $H_{aw} = H_w K_a$ without requiring $K_a^{-1}$.

Added algosolve.rational_koopman (distill_rational_koopman), lifting backward fixed-point invariant-subspace distillation $S_{k+1} = \bigcap_a U_{F_a}^{-1}(S_k)$ from $\mathbb{F}_2$ to exact arbitrary-precision $\mathbb{Q}$ (Fraction) polynomial maps with zero floating-point drift.

Observed Results:

Adjoint Singular MITM Navigation (24-bit, 16.77M-state, 4-action system where ALL 4 actions are singular / rank-deficient):

Standard navigate_bidir returns singular_action (matrix inversion impossible).

12-bit partial readout ($4,096$-state goal hyperplane, len = 7): Unidirectional BFS visits 13,467 states (12.33 ms) vs. navigate_adjoint visiting 381 nodes (2.52 ms, 35.3× fewer nodes, ground-truth verified).

16-bit partial readout (len = 8 & len = 9): At len = 8, unidirectional visits 36,668 states (14.75 ms) vs. adjoint 635 nodes (6.44 ms, 57.7× reduction); at len = 9, unidirectional visits 120,101 states (35.18 ms) vs. adjoint 1,462 nodes (9.51 ms, 82.1× node reduction, 3.7× faster, ground-truth verified).

Shattering Cubic ($D = 3$) Nonlinear Feistel Scrambling (10-bit chaotic system):

Forward Koopman sweep: 0/10 raw coordinates exact (max_dim = 128).

$D = 2$ distillation ($P = 56$): dim = 1 (constant only), 0 conservation laws (1.39 ms) — completely blind to cubic conjugation.

$D = 3$ distillation ($P = 176$): Converges in 7 iterations (9.01 ms), recovering dim = 5 exact cubic linearizing coordinates, the hidden 3-term cubic conservation law $x_3 \oplus x_4 x_5 x_6 \oplus x_7 x_8 x_9$ (verified on 1,024 / 1,024 states), and 100% exact $T = 2,000$ prediction parity.

Exact Rational ($\mathbb{Q}$) Polynomial Koopman Distillation (algosolve.rational_koopman):

3D Nonlinear Coupled Rational Oscillator ($z' = \frac{1}{2} z + x^2 - y^2 + \frac{1}{3} x y$): Converges in 2 iterations (2.70 ms), distills dim = 7 exact rational Koopman basis, recovers the exact quadratic energy invariant $x^2 + y^2$, and matches direct 50-step simulation with 100% exact Fraction parity (1.15 ms).

3D Nonlinearly Scrambled Symplectic System ($z' = z - \frac{8}{5} x^2 + \frac{8}{5} x y + \frac{8}{5} y^2$): Converges in 2 iterations (2.37 ms, dim = 7), automatically discovering both exact rational conservation laws: $\frac{1}{2} z - \frac{1}{2} x^2 + x y$ (scrambled quadratic Casimir invariant) and $x^2 + y^2$ (circular energy), verified exact at $T = 20$.

Complexity Dynamic Revealed: Two structural barriers fall simultaneously: (1) Non-invertibility does not block meet-in-the-middle navigation — pulling back the readout operator $H_{aw} = H_w K_a$ instead of inverting the state preserves $O(b^{L/2})$ scaling (82.1× node collapse at len = 9) even when every action is singular and the goal is an affine hyperplane; (2) Backward fixed-point contraction $S_{k+1} = \bigcap_a U_{F_a}^{-1}(S_k)$ is field-agnostic — it breaks degree-$D$ nonlinear scrambling cleanly over both $\mathbb{F}_2$ (cubic Feistel) and $\mathbb{Q}$ (exact rational energy & scrambled Casimir invariants with zero numerical drift).

## Entry 18 — Continuous-Time Lie-Derivative Polynomial ODE Distillation & CLI Integration (algosolve v1.8)

Domain: Continuous-Time Nonlinear ODEs, Exact First Integrals & Carleman-Koopman Linearization (algosolve.rational_koopman, algosolve_cli.py)

System Upgrade Applied: Added distill_ode_invariants (qpoly_partial, qpoly_lie_derivative, exact $\mathbb{Q}$ backward fixed-point contraction $S_{k+1} = { g \in S_k : L_f(g) \in S_k }$) to algosolve/rational_koopman.py, and wired koopman, distill, and ode subcommands into algosolve_cli.py alongside sat, cubic, circuit, and selftest.

Observed Results:

Euler Rigid Body ($\dot{x} = -\frac{1}{6}yz,\ \dot{y} = \frac{2}{3}zx,\ \dot{z} = -\frac{1}{2}xy$, $D = 2$): Converged in 3 iterations (2.23 ms, dim = 3), automatically recovering both exact quadratic first integrals ($4x^2 + y^2$ and $-3x^2 + z^2$, spanning angular momentum squared and kinetic energy) with $L_f(E) \equiv 0$ identically over $\mathbb{Q}$.

Nonlinearly Forced Harmonic ODE ($\dot{x} = -y,\ \dot{y} = x,\ \dot{z} = -z + x^2 - y^2$, $D = 2$): Converged in 2 iterations (1.75 ms), distilling the exact 7-dimensional Carleman-Koopman generator $L$ and exact energy $x^2 + y^2$.

3D Cyclic Lotka-Volterra ($\dot{x} = x(y-z),\ \dot{y} = y(z-x),\ \dot{z} = z(x-y)$, $D = 3$): Converged in 4 iterations (15.58 ms, dim = 5), automatically discovering the complete degree-$\le 3$ first-integral algebra: $x + y + z$, $(x+y+z)^2$, the exact cubic Casimir $xyz$, and $(x+y+z)^3$ (all verified $L_f(E) \equiv 0$).

## Entry 19 — Cross-Module NP-Complete Barrier Atlas: Four Algebraic & Dynamical Attacks vs. Critical Random 3-SAT ($\alpha \approx 4.26$)

Domain: Cross-Module Complexity Probing (gf2 + sat + cubic + circuit + koopman + rational_koopman)

Observed Results (Four Autonomous Cross-Module Combinations):

1. Cubic $\mathbb{F}_2$ Phase-Oracle & Valiant–Vazirani #SAT (cubic + gf2 + sat):

Structured collapse (Backdoor 3-SAT, $n = 36, b = 6, \alpha = 4.26$): iso_dim = 30/36 collapses $2^{36} \approx 6.87 \times 10^{10}$ states to $64$ cosets (1.07 × 10^9× collapse, exact $S(f) = -65{,}536$ in 4.54 ms).

Unstructured wall (Random 3-SAT, $\alpha = 4.26, n = 16 \to 48$): iso_dim locks at $d/n \in [0.438, 0.464]$ (cutting $2^n \to 2^{0.55n}$ while leaving $n - d = \Theta(n)$ residual cosets), compounded by an $\Omega(2^{n/2})$ Fourier variance wall under random parity masking.

2. Nonlinear $\mathbb{F}_2^n$ Clause-Repair Dynamics & Adjoint Pullback (koopman + gf2 + sat):

Structured collapse: Nonlinear Tseitin-swap ($n = 16$, $65{,}536$ states) distills exact global parity $\bigoplus_i x_i$ in 9.73 ms (3 iterations, zero enumeration); DAG 3-SAT ($n = 8, m = 6$) closes exactly at dim = 28 (0.52 ms) and navigate_adjoint finds a verified 6-step satisfying repair path in 0.39 ms.

Unstructured wall (Random 3-SAT WalkSAT-repair, $n = 10$): Exact closure holds up to $\alpha = 1.50$ (dim = 205, 35.93 ms), then hypergraph percolation + ANF degree inflation hits at $\alpha \ge 2.0$ (truncated_dim) and collapses $S_\infty \to {1}$ (0 laws) at $\alpha \ge 3.0$.

3. Hybrid Algebraic-CDCL Collapse Engine (gf2 + sat):

Structured collapse: On 3-regular Tseitin UNSAT ($V = 60, n = 90$), C11 CDCL times out at 100,000 conflicts (4,127.4 ms), while GF(2) certifies UNSAT in 0.526 ms (> 7,846× speedup).

Unstructured wall: Pure 3-SAT and Graph 3-Coloring exhibit 0 exact XOR blocks (gf2_rank = 0), and a single colliding 3-SAT clause breaks naive syntactic XOR extraction on noisy Tseitin+3-SAT hybrids.

4. $\mathbb{Q}$ Lie-Derivative ODE Lifting & Clifford+T Phase Oracles (rational_koopman + circuit + cubic):

Cross-validation: Clifford+T CCZ 3-SAT phase oracle (eval_circuit_amplitude) matches cubic_exponential_sum $|S(f)|/2^n$ to 10^{-16}.

Unstructured wall: Continuous/discrete rational 3-SAT flows collapse to $S_\infty = {1}$ (Carleman non-closure); Clifford+T moving-frame fuses $T$-count 3.6× (357 → 98 at $n = 12, \alpha = 4.26$) but opt_width saturates at 10/12 (0.83n), strictly dominated on diagonal phase oracles by native $\mathbb{F}_2$ cubic isotropy (n - d = 6 vs. opt_width = 10).

Complexity Dynamic Revealed: Across all four distinct paradigms — $\mathbb{F}2$ trilinear isotropy, nonlinear Koopman distillation, GF(2)/CDCL proof hybrids, exact $\mathbb{Q}$ Lie-derivative lifting, and Clifford+T matroid width — irreducible degree-3 hypergraph expansion at $\alpha \approx 4.26$ erects the same unified barrier: capping isotropy at $\sim 0.45n$, triggering ANF/Lie degree inflation ($S\infty = {1}$), eliminating $\mathbb{F}_2$-linear parity rank, and forcing moving-frame width to $\Theta(n)$.

## Entry 20 — Quantum-Classical Synthesis, Continuous Integrability Boundaries & Matroid-Width Compression (algosolve v1.9)

Domain: Symplectic Clifford Synthesis, Continuous-Time Integrable vs. Chaotic ODEs, and Cross-Field Koopman Duality (koopman + circuit + cubic + rational_koopman)

System Upgrade Applied: Raised algo_koopman_navigate_adjoint_u64 observable cap from m <= 16 to m <= 64 (unlocking full multi-Pauli stabilizer tableau synthesis such as 3-qubit GHZ m = 18 natively in C11+OpenMP) and integrated semantic subsumption-aware XOR extraction (solve_cnf_hybrid + --hybrid CLI flag) into algosolve.sat.

Observed Results:

Adjoint Koopman as a Moving-Frame Matroid-Width Compressor:

On a 4-qubit 12-$T$ circuit (nv = 24, m = 12), navigate_adjoint synthesized an 8-gate entangling Clifford frame rotation $C^*$ in 2.46 ms (2,205 states) that collapsed moving-frame width to zero: fused_t: 9 → 6, raw_w: 4 → 0, opt_w: 2 → 0.

On a 5-qubit 15-$T$ entangled circuit (nv = 30, m = 15), navigate_adjoint synthesized a 4-gate $C^*$ in 0.99 ms (151 states), compressing fused_t: 13 → 9, raw_w: 3 → 1, opt_w: 2 → 1.

$\mathrm{GL}(n, \mathbb{F}_2)$ Matroid-Width Invariance Obstruction: Aligning a cubic isotropic subspace $W$ via pure CNOT basis changes leaves fused_t, raw_w, and opt_w strictly invariant across all 8 phase-polynomial benchmarks — proving non-CNOT symplectic rotations ($H, S$) are strictly required to reduce moving-frame width. Native $\mathbb{F}_2$ cubic_exponential_sum runs 34.3× faster than circuit on n = 6, dense-8 CCZ (0.09 ms vs. 3.09 ms, exact agreement to $10^{-16}$).

Exact Phase-Tracked Clifford Closure Law: Including the cubic CNOT Pauli sign bit $s$ yields an exact finite Koopman closure matching $d(n) = 1 + \binom{2n}{1} + \binom{2n}{2} + \binom{2n}{3} = \frac{4n^3 + 5n + 3}{3}$ (d = 15, 42, 93 for n = 2, 3, 4).

Continuous-Time Integrability & Chaos Boundaries (distill_ode_invariants over exact $\mathbb{Q}$):

4D Hénon-Heiles: Chaotic ($C = 1$) yields only cubic $H$ (S_inf = 2 up to $D = 4$); separable ($C = -1$) recovers both cubic integrals (S_inf = 3, 179.7 ms); KdV5 integrable ($C = -6$) automatically discovers the hidden quartic integral at $D = 4$ (S_inf = 3, 1,084.8 ms).

6D Periodic Toda-3: Recovers all 4 functionally independent integrals ($I_1, I_2$, Casimir $a_1 a_2 a_3$, Lax cubic) at $D = 3$ (834.6 ms); a single $\varepsilon = \frac{1}{10}$ perturbation collapses $I_1, I_2, I_3$ while leaving only the topological Casimir $a_1 a_2 a_3$ (536.8 ms).

Unexpected Integrability & Cross-Field Duality: Discovered an exact cubic first integral $z^3 + \frac{3}{4} y^2 z - \frac{15}{8} y^2 - \frac{15}{4} x^2$ on a cubically perturbed Euler top (8.25 ms), exact Darboux/Carleman eigenfunctions on integrable Lorenz slices (2.22–2.44 ms), algebraic energy-drift proof for explicit Euler discretization of the Euler top (dim = 3 → 1), and sharp $\mathbb{F}_2$ vs. $\mathbb{Q}$ divergence on $(x_1, x_2, x_0 + x_1 x_2)$ (Frobenius idempotence preserves 100% over $\mathbb{F}_2$ vs. total collapse over $\mathbb{Q}$).

## Entry 21 — Algebraic Cryptanalysis, Planted Cubic Backdoors & Exact #3-Coloring Phase Lifting

Domain: Reduced-Round Block Ciphers (Simon, Midori64, PRESENT), Camouflaged Tseitin UNSAT, Planted ANF Backdoors, and Graph Chromatic Counting (koopman + cubic + sat + gf2)

Observed Results:

Zero-Enumeration Cipher Invariants & Exact Mixing Walls (distill_koopman_invariants):

Midori64 Sb0 S-box: Automatically rediscovered 4 quadratic conservation laws (S_inf = 7, 0.20 ms) and 8 laws at $D = 3$; PRESENT-Sbox collapses at $D = 2$ (S_inf = 1) and unlocks 2 degree-3 laws at $D = 3$; PRESENT cross-nibble bit-permutation collapses S_inf → {1} immediately at $r = 1$.

Simon Feistel Mixing Wall: Simon-8 (1,2,3) retains key-independent quadratic invariants through $r = 2$ and hits its exact mixing wall at $r = 3$ ($S_\infty \to {1}$); Simon-12-sym (1,4,2) preserves S_inf = 22 (3 laws) through $r = 4$ via period-3 orbit symmetry, whereas coprime Simon-12 (1,2,5) collapses instantly at $r = 1$.

2-Round Simon-32 ($2^{32} \approx 4.29\text{B}$ states): find_isotropic_subspace finds $d_{\text{iso}} = 24/32$ (1.09 ms) and certifies exact balance $S(E^{(2)}_0) = 0$ in 0.19 ms (2^{24}\times compression).

Camouflaged Tseitin UNSAT & $GL_{24}(\mathbb{F}_2)$-Scrambled Cubic Backdoors:

Semantic Hybrid SAT (solve_cnf_hybrid): On camouflaged 3-regular Tseitin(80, 120, 400) + random 3-SAT noise, raw C11 CDCL times out at 50,000 conflicts (2,523.05 ms), while solve_cnf_hybrid recovers all 80/80 XORs and certifies UNSAT in 0.70 ms (> 3,602.7× speedup).

Scrambled Cubic Backdoor ($n = 24$, 1,004 dense $GL_{24}(\mathbb{F}_2)$-scrambled triples): find_isotropic_subspace recovers the hidden 17-dim isotropic backdoor in 25.43 ms (131,072× compression, exact $S(f) = 733{,}184$ in 10.67 ms), an 8-dimension (256×) gap above random dense cubics (d_iso = 9/24).

Exact #3-Coloring Phase Lifting & Petersen Graph Degree-3 Law:

Encoding #3-Coloring on $n = 3|V| + |E|$ variables via $S(f_G) = 2^{|V|+|E|} P_G(3)$ guarantees $d_{\text{iso}} = 2|V| + |E|$ regardless of edge count $|E|$ — collapsing hypercube $Q_3$ (36 vars, 56 triples) by 2.68 × 10^8× (exact P_{Q_3}(3) = 114 in 0.44 ms) while exposing the exact obstruction floor $q = |V|$.

On nonlinear graph spin-pair dynamics ($x_v' = x_v \oplus \bigoplus_{{u,w}\subset N(v)} x_u x_w$), the Petersen Graph ($n = 10$) collapses at $D = 2$ (S_inf = 1) and unlocks a genuine degree-3 conservation law at $D = 3$ (15.97 ms).

## Entry 22 — Generalized Darboux Integrals, Multi-Field Continuous Control & 6D–10D Integrable Lattice Scaling (algosolve v2.0)

Domain: Transcendental First-Integral Recovery, Bilinear Continuous-Time Control, and High-Dimensional Integrable Lattices (algosolve.rational_koopman)

System Upgrade Applied: Added distill_multi_ode_control to algosolve/rational_koopman.py (simultaneous exact $\mathbb{Q}$ Lie-derivative contraction $S_{k+1} = \bigcap_a {g \in S_k : L_{f_a}(g) \in S_k}$ for multi-vector-field continuous control & reachability-obstruction detection) and added a width-monotonicity guard (require_width_nonincreasing=True) + default max_paulis=4 to algosolve.circuit.compress_circuit_adjoint.

Observed Results:

Generalized Darboux Polynomials ($L_f(g) = \lambda(x) g$, $\deg \lambda \le 1$) Breaking the Polynomial Barrier:

3D SIR ($\beta = \frac{1}{2}, \gamma = \frac{1}{3}$): Automatically recovered the exact transcendental first integral $S + I - \frac{2}{3}\ln|S|$ alongside $S + I + R$ (543.93 ms).

3D Non-Cyclic Lotka-Volterra Food Chain: Where $D = 2$ polynomial distillation collapsed (dim = 1, 0 laws), Darboux synthesis recovered complete 3D integrability via both a degree-3 polynomial invariant ($x z^2$) and the transcendental integral $\frac{1}{2}x + y + z - \ln|y|$ (237.77 ms).

Lorenz Integrable Slice ($\sigma = \frac{1}{2}, \beta = 1, \rho = 0$): Automatically synthesized the exact rational first integral $(x^2 - z)^2 / (y^2 + z^2)$ (220.45 ms); chaotic Lorenz, chaotic Chen, and Halvorsen all proved exact obstruction (0 Darboux factors of $\deg g \le 2, \deg \lambda \le 1$).

Multi-Vector-Field Continuous Control Distillation (distill_multi_ode_control):

3D Asymmetric Euler + Constant Axis-1 Torque: Automatically uncovered the exact reachability obstruction $\omega_3^2 + \frac{1}{3}\omega_2^2$ (dim = 2, 3.73 ms), proving single-axis torque cannot steer $(\omega_2, \omega_3)$ off that ellipse.

4D Isotropic Cubic Kerr + Detuning & Beam-Splitter: Collapsed $P = 15 \to d = 5$ in 11.31 ms (2 iterations), decoupling the cubic drift identically ($L_{f_0} = 0$) and isolating an exact 3D $\mathfrak{so}(3)$ bilinear controllable manifold on Stokes/Schwinger observables (which collapses to d = 2, dim Lie = 0 when Kerr isotropy is broken).

High-Dimensional Integrable Lattices (6D–10D) & Exact Computational Wall:

6D Kirchhoff Rigid Body: Detects the exact Clebsch integrability boundary (d = 5, 4 quadratic integrals in 45.23 ms vs. non-integrable d = 4, 3 integrals in 21.16 ms).

Periodic Toda Lattices (Flaschka): Recovers exact cubic Lax $I_3$ on 8D 4-body Toda ($P = 165$, 4.03 s) and 10D 5-body Toda ($P = 286$, 15.99 s), hitting the wall at 8D $D = 4$ ($P = 495, n_{\text{extra}} = 684$, > 45 s) purely due to pure-Python dense Fraction RREF (symbolic Lie build took only 22.2 ms; max coeff size 2–3 bits) — whereas the quartic Casimir $a_1 a_2 a_3 a_4$ bypasses the $D = 4$ wall completely at $D = 1$ ($P = 9$) via Darboux cofactors $\lambda_k = b_{k+1} - b_k$.

## Entry 23 — Quadratic-Gate Hybrid SAT, 48-Bit Cryptographic Cubic Isotropy & Adjoint Circuit Compression Stress Test

Domain: Nonlinear MQ/Goldreich SAT Elimination, 32–48 Variable Cryptographic Boolean Functions, and Clifford+T Width Compression (sat + cubic + circuit + koopman)

Observed Results:

Degree-2 Gate Extraction & Macaulay/XL Elimination in Hybrid SAT:

On Tseitin+Quad UNSAT ($V = 60, 92$ vars, 0 linear XORs) and Goldreich P5 SharedQuad UNSAT ($n = 48, 1{,}104$ clauses, 0 linear XORs), semantic degree-2 extraction cancels quadratic terms in GF(2) RREF, collapsing conflicts from 2,487 → 0 (8.49 ms, beating raw CDCL) and 192 → 0 (13.43 ms).

On Random Goldreich $P_5$ ($m = 2.5n$), Courtois–Meier $3\times$ degree-2 annihilators ($f, x_d f, x_e f$) yield full $D = 3$ linearization (0 conflicts) up to $n = 40$ (9,850 cols, 154.5 ms); on 26-bit integer factoring (507 vars), $D = 2$ cuts CDCL conflicts 2.5×–2.9× (1,461 / 1,670 → 579) before ripple-carry degree-3 coupling hits the $\binom{507}{3} \approx 2.16 \times 10^7$ Macaulay wall.

32–48 Variable Cryptographic Cubic Isotropy (algosolve.cubic):

Super-half-dimension subfield collapse ($\mathbb{F}_{2^{32}}$): On dense $\operatorname{Tr}(x^{1+2^8+2^{16}})$ (2,217 triples, greedy $h = 6$), find_isotropic_subspace recovered h = 18/32 = 0.5625 in 26.1 ms, collapsing the $2^{32}$-state Walsh sum by 262,144× to exact $S(f) = -2^{17}$ in 75.9 ms (while Welch $x^7$ and Kasami $x^{13}$ stalled at the random dense ceiling $h = 10/32$).

Breaking $GL(n,2)$-obfuscated LowMC & 48-bit Simon-Cubic: Cracked full $GL(n,2)$ linear obfuscation at $n = 32$ (2,450 triples, h = 23, 23.9 ms) and $n = 40$ (4,817 triples, h = 28, 48.6 ms, exact $2^{40}$-state sum verified); achieved h = 36/48 = 0.750 (68.7B× compression, 0.7 ms) on 48-bit Simon-Cubic; and pinpointed the $n = 48$ LowMC max_top_cands = 4096 pre-filter ceiling (nodes = 0).

Adjoint-Koopman Circuit Compression Stress Test (compress_circuit_adjoint, 4–8 qubits):

CCZ-2blk ($n = 5\text{–}8$, max_paulis = 4): strips 7 of 13 T-gates (-53.8%) and cuts opt_width 3 → 2 in < 2 ms.

QEC-CSS ($n = 5, 6$, max_paulis = 4): 100% width collapse (2 → 0) and -5 T-gates (1.0 ms), cutting downstream eval_circuit_amplitude time 1.53×.

DeepEnt ($n = 6, 7, 8$): halves opt_width (6 → 3, 4 → 2, $8\times$ simulation state-space reduction) while removing 4–5 T-gates in 1.39–7.14 ms.

## Entry 24 — C11 Sparse-Exact distill_ode_invariants (98.7× Speedup), 12D–14D Toda Lattices & Viscous Burgers Eigenfunction (algosolve v2.2)

Domain: High-Dimensional Integrable Lattices (8D–14D Toda), Discretized Nonlinear PDEs (Volterra / Burgers / Ablowitz–Ladik), and Multi-Field Control (algosolve.rational_koopman)

System Upgrade Applied: Replaced dense Python Fraction verification and contraction loops inside q_rref_nullspace and distill_ode_invariants with sparse (idx, val) exact verification and sparse contraction paired with C11+OpenMP algo_modp_nullspace (raw kernel 1,462× faster than pure-Python RREF: 3.02 ms vs. 4,415.94 ms on 969 × 455). Also added automatic 2-stage cubic radical + quotient reduction (extract_cubic_radical) inside algosolve.cubic.find_isotropic_subspace.

Observed Results:

End-to-End distill_ode_invariants Breakthrough Speedups (algosolve v2.2):

8D 4-body Periodic Toda ($D = 4, P = 495$): 869.2 ms (down from 85,808.9 ms — 98.7× end-to-end speedup, shattering the original > 45 s wall), recovering all 12 exact first integrals (by_deg = {1: 1, 2: 2, 3: 3, 4: 6}).

12D 6-body Periodic Toda ($D = 3, P = 455$): 595.2 ms (down from 40,646.5 ms — 68.3× end-to-end speedup), recovering the exact cubic Lax trace ring $\mathbb{Q}[I_1, I_2, I_3]_{\le 3}$.

Direct C11 Sparse Lie-Kernel Frontier: Recovers all 11 exact integrals up to the 36-term quartic Lax trace $\operatorname{Tr}(L^4)$ on 10D Toda $D = 4$ (111.9 ms), 12D Toda $D = 4$ (245.4 ms, 4,779 × 1,820), and 14D 7-body Toda $D = 3$ (53.7 ms).

Discretized Nonlinear PDEs (Volterra vs. Viscous Burgers & Ablowitz–Ladik):

Volterra Lattice ($\nu = 0$, $N = 4..8$): discover_darboux_integrals automatically discovered the even/odd sublattice Casimir parity bifurcation: odd $N \in {5, 7}$ yields 1 global log-Casimir $\sum \ln|u_i|$; even $N \in {4, 6, 8}$ splits into 2 decoupled sublattice Casimirs ($\sum \ln|u_{2k-1}|$, $\sum \ln|u_{2k}|$).

Unexpected $N = 4$ Viscous Burgers Dissipative Eigenfunction ($\nu > 0$): For $N \ge 5$, viscosity $\nu > 0$ annihilates every higher Hamiltonian and Darboux factor leaving only mass $\sum u_i$; at $N = 4$, nonlinear advection and viscous cross-terms cancel identically to preserve an exact decaying Koopman eigenfunction $g_2 = u_2 u_4 - u_1 u_3$ with $\frac{d}{dt} g_2 = -4\nu g_2$.

Ablowitz–Ladik vs. Standard DNLS ($N = 3, 4$): Recovers both exact quadratic Hamiltonians on integrable Ablowitz–Ladik (7.9–19.0 ms) while collapsing to a single $L^2$ norm on non-integrable DNLS (10.5 ms); discover_darboux_integrals flags the degree-2 Darboux factor $1 + q_i r_i$ as its next boundary.

4D Lotka–Volterra & 6D Kirchhoff–Clebsch Multi-Field Control: Mapped the exact reachability obstruction ladder on 6D Kirchhoff–Clebsch (4 → 2 → 1 → 0 shared invariants as reaction wheel, external torques, and linear thrust are added, 21.8–70.6 ms) and discovered the mixed transcendental invariant $(x_1 + x_2 + x_3 + x_4) + \ln|x_2|$ under balanced Lotka–Volterra control.

## Entry 25 — Breaking the 64-Bit LowMC Radical Wall, Factoring $D=2$ Rank Ceiling & 89.7× Koopman Miter Verification

Domain: 48–64 Variable Cryptographic Cubics, Quadratic-Gate Hybrid SAT, and Nonlinear Circuit Equivalence (cubic + sat + koopman)

Observed Results:

Breaking the $n = 48$ & $n = 64$ $GL(n,2)$-Obfuscated LowMC Wall (extract_cubic_radical + Quotient RREF):

Diagnosed the nodes = 0 failure as the C kernel's h <= 32 buffer cap. Two-stage cubic radical extraction + quotient RREF (now built directly into find_isotropic_subspace) shattered every $n = 48$ and $n = 64$ obfuscated LowMC benchmark:

$n = 48$ (8,663 dense triples): h = 37/48 (d_R = 33, h_Q = 4, 98.52 ms), computing the exact $2^{48}$-point exponential sum $S(f) = 2^{23}$ (2^{37}\times compression) in 804.75 ms.

$n = 64$ (20,752 dense triples, 2-round cross-coupled): h = 56/64 (d_R = 48, h_Q = 8, 215.59 ms).

Quadratic-Gate Hybrid SAT Phase Boundary:

On structured-pair Goldreich $P_5$ ($n = 32..64$, 224 vars, 1,760 clauses), iterative substitution + sparse partial $D = 2$ elimination collapsed conflicts from 83–339 down to 0 conflicts (6.0–26.0 ms) for both SAT and UNSAT.

On 24–30 bit integer factoring (432–675 vars), partial $D = 2$ elimination exposed a hard invariant ceiling lin_from_q = 8 across every bit width (only the 8 boundary carry bits cancel at degree 2; interior multiplier columns strictly require degree-3 syzygies).

Koopman-Guided Circuit Equivalence (89.7× Speedup Over CDCL on Masked 16-Bit Simon Miters):

On 2-round Simon-16 equivalence proofs where intermediate-state algebraic masking destroys wire-for-wire similarity, raw CDCL requires 1,608 conflicts (8.97 ms) while Koopman miter distillation K1 certifies equivalence in 0.57 ms (15.7×) and bit-flip Koopman closure K2 certifies equivalence in 0.10 ms (89.7×).

On faulty 16-bit Simon miters, navigate_adjoint finds provably minimum Hamming-weight fault triggers (hw = 0..6, 0.73–1.90 ms) cleanly up to degree-6 stealth Trojans (dim = 64), hitting the exact d <= 64 cap at degree 7 (dim = 128).

## Entry 26 — Degree-2 Darboux Log-Norm Recovery (Ablowitz–Ladik) & 63-Dim Native C11 Isotropic Packing (algosolve v2.3)

Domain: Bilinear Darboux Integrability (algosolve.rational_koopman) and High-Dimension Zero-Radical Cubic Isotropy (algosolve.cubic)

System Upgrade Applied:

Extended discover_darboux_integrals with exact $O(n^2)$ degree-2 binomial Darboux factor discovery ($g = 1 + c x_i x_j$ via exact polynomial divisibility over $\mathbb{Q}$) plus multiplicative deduplication to suppress trivial logarithmic identities.

Lifted algo_find_isotropic_rref's native C11 buffer cap from h <= 32 to h <= 63 (pair_forms raised to 2,048) and wired pack_slices_64() cleanly into extract_cubic_radical.

Observed Results:

Periodic Ablowitz–Ladik Lattice (Integrable Discrete NLS):

N = 3 (6D): Automatically discovered all 3 exact degree-2 Darboux factors $1 + q_i r_i$ ($L_f(g) = \lambda g$ verified identically), both quadratic Hamiltonians, and the exact logarithmic norm $\sum_{i=1}^3 \ln|1 + q_i r_i|$ in 5.91 ms.

N = 4 (8D): Automatically discovered all 4 exact degree-2 Darboux factors $1 + q_i r_i$, both quadratic Hamiltonians, and the exact 4-site logarithmic norm $\sum_{i=1}^4 \ln|1 + q_i r_i|$ in 10.58 ms.

40-Variable Zero-Radical Cubic ($h = 34 > 32$): Directly solved by the lifted C11 algo_find_isotropic_rref kernel (radical_dim = 0, found = True, dim = 34, verify_isotropic = True) in sub-millisecond/millisecond time — eliminating the h <= 32 barrier even when the cubic radical is identically zero.

## Entry 27 — Self-Steering Algebraic & Dynamical Diagnostic Router (algosolve.analyze v2.4)

Domain: Autonomous Problem Classification & Engine Routing (cnf, cubic, circuit, f2_dynamics, ode, ode_control)

System Upgrade Applied: Built algosolve/analyze.py (analyze_cnf, analyze_cubic, analyze_circuit, analyze_f2_dynamics, analyze_ode, analyze_problem) and wired algosolve analyze <spec.json> into algosolve_cli.py. Automatically inspects unseen problems for semantic XOR density, cubic radical, hypergraph isotropy, moving-frame matroid width (triggering width-monotone adjoint compression when beneficial), $\mathbb{F}_2$ Koopman invariants (with automatic $D = 2 \to 3$ escalation), and $\mathbb{Q}$ Darboux/Carleman integrability, emitting either the optimal compressed solution or a sharp algebraic obstruction classification (all 13 unit tests passing).

## Entry 28 — Neural Dynamics Under Exact Rational Koopman, Darboux, BF16-Hankel & BNN Adjoint Probing

Domain: Exact-$\mathbb{Q}$ Neural ODEs & Residual Networks, EmbeddingGemma-2 Seeded BF16 Recurrent Automata, and Degree-3 Binarized Recurrent Neural Networks (rational_koopman + eg2 + structural-vision + koopman)

Observed Results:

Exact Left-Nullspace Bottleneck Law (Rational ResNets & Neural ODEs, $D = 2$):

Any low-rank polynomial residual block $h_{t+1} = h_t + W_2(W_1 h_t)^2$ with $\operatorname{rank}(W_2) = r < n$ preserves $\ker(W_2^T)$ of dimension $n - r$, generating an exact $\binom{n - r + D}{D}$-dimensional conservation algebra (verified across $(n, r) = (3, 2) \to 3$, $(4, 2) \to 6$, $(4, 1) \to 10$).

Nilpotent bottlenecks ($W_1 W_2 = 0$): Close all active drift modes ($S_\infty = 11$ at $n = 4$, 25.1 ms; $S_\infty = 17$ at $n = 6$, 69.8 ms) and compute exact $O(\log T)$ predictions at $T = 10^6$ in 2.98–6.51 ms (11–13-bit denominators). Full-rank generic weights collapse immediately to $S_\infty = {1}$ (0 laws), and non-unipotent orthogonal maps hit linear-in-$T$ denominator growth ($5^T$).

Darboux Breakthrough on Bilinear Attention ODEs ($\dot{h} = (h^T Q h) K h$): With diagonal $K = \operatorname{diag}(1, -2, 3)$, polynomial Carleman-Koopman collapses to $S_\infty = {1}$, yet discover_darboux_integrals breaks through in 2.06 ms, extracting all 3 coordinate Darboux factors and synthesizing exact rational/transcendental first integrals $h_0^2 h_1$ and $h_2 / h_0^3$ (dense unstructured $K$ collapses both to 0).

EmbeddingGemma-2 Seeded BF16 Recurrent Automata (algo_bf16_linear_rne + GroundGuidedHankelRefinement):

Verified 117/117 (100%) bit-exact parity between C11 algo_bf16_linear_rne and exact $\mathbb{Q}$ IEEE-754 RNE and 31/31 WFA word parity across all 5 regimes.

EG2-seeded signed-permutation automaton compresses 2.0× (8 → 4 Hankel dim, 94.71 ms); decoupled block-diagonal collapses 10.0× (10 → 1 Hankel dim, 3.64 ms, 0 refinements). Dense random BF16 residuals hit state truncation and lift minimal Hankel rank to 11/16 (2,303.9 ms, 24× slower).

Degree-3 Binarized Recurrent Neural Networks (XNOR-$\operatorname{MAJ}_3$ BNNs via algosolve.koopman):

Structured parity-preserving residual BNNs ($n = 8, 10, 12$, up to 4,096 states): distill_koopman_invariants recovers 3 exact conservation laws without state enumeration (3.66–21.39 ms); build_koopman_closure compresses 4,096 nonlinear states by 75.9× to an exact 54-dim quotient (0.82 ms); and navigate_adjoint synthesizes verified 3-step mixed-action steering sequences (('u1_swap_maj', 'u0_shift_maj', 'u2_bias_maj')) in 1.18 ms (13 quotient states).

Dense random XNOR-$\operatorname{MAJ}3$ BNNs: Collapse $S\infty \to {1}$ at both $D = 2$ and $D = 3$, and explode single-bit readout closure to full dim = 256 at $n = 8$ (30,619 ANF terms, 1,500.2 ms — 6,800× slower than structured $n = 8$, hitting the d <= 64 C11 adjoint ceiling).

Complexity Dynamic Revealed: Across continuous $\mathbb{Q}$ neural blocks, quantized BF16 recurrent automata, and degree-3 binarized neural networks, the exact same algebraic boundary separates tractable neural dynamics from chaos: structural weight symmetries (nilpotent bottlenecks, diagonal/skew bilinear gates, signed permutations, decoupled blocks, parity-preserving residuals) produce exact finite-dimensional Koopman/Hankel quotients or Darboux factorizations (10×–75.9× compression, sub-millisecond prediction and steering), whereas generic dense unstructured weights collapse $S_\infty \to {1}$ and saturate full state-space rank.

## Entry 29 — Closed-Loop Bilinear Continuous-Time Nonlinear Control Synthesis (algosolve.control v2.5)

Domain: Closed-Loop Continuous-Time Nonlinear Control, Lie-Algebra Rank Certification & RK4 Trajectory Verification (algosolve.control)

System Upgrade Applied: Built algosolve/control.py (compute_lie_algebra_rank, check_algebraic_reachability, steer_bilinear_ode) closing the loop on distill_multi_ode_control. Computes exact $\mathbb{Q}$ Lie-algebra controllability rank $\dim \operatorname{Lie}({L_a})$, certifies algebraic unreachability via shared conservation laws, synthesizes piecewise-constant control schedules $u(t)$ via scaling-and-squaring [6/6] Padé matrix exponentials + Levenberg–Marquardt on the distilled Carleman-Koopman manifold, and independently verifies trajectories by RK4 integration of the true nonlinear ODE.

Observed Results (4D Isotropic Cubic Kerr + Detuning & Beam-Splitter Controls):

Reachable target on constant-intensity sphere ($R = 1$, $(1,0,0,0) \to (0,0,1,0)$): Certifies exact $\mathfrak{so}(3)$ controllability (lie_algebra_rank = 3), synthesizes a 3-segment piecewise-constant control schedule steering the distilled 5D Stokes/Schwinger observables to koopman_error ~ 10^{-11} and ode_verified_error < 10^{-10} on the true 4D cubic ODE (~150 ms).

Unreachable target off sphere ($R = 2$, $(1,0,0,0) \to (1,0,1,0)$): Emits an instant ALGEBRAICALLY_UNREACHABLE certificate via the shared intensity invariant without running trajectory optimization.

## Entry 30 — Shattering the d <= 64 Multi-Word Adjoint Wall (d <= 256) & the > 10 min 128-State Exact-$\mathbb{Q}$ Hankel WFA Wall

Domain: High-Dimension Singular Quotient Navigation (words = 1..4, d <= 256) & C11-Accelerated Exact-$\mathbb{Q}$ Hankel WFA Realization (koopman + structural-vision)

Observed Results:

Multi-Word C11+OpenMP Adjoint Pullback Navigator (algo_koopman_navigate_adjoint_mw, d <= 256, m <= 64, 0 warnings under -std=c11 -Wall -Wextra -Wpedantic -Werror):

4-qubit phase-tracked Clifford synthesis (d = 93, w = 2): Solves -YYYY -> +Z0 (L = 8) in 1.114 ms (610× faster than Python BFS, 0.10 MB RAM) and +XYZY -> -Z3 (L = 8) in 1.038 ms (631× faster), verified in compile_moving_frame.

16-bit Simon degree-7 stealth Trojan (d = 128, w = 2): Locates provably minimum Hamming-weight triggers hw = 5, 6, 7 in 0.22–0.31 ms (888×–893× faster than Python BFS, 0.04 MB RAM).

8-bit dense random XNOR-$\operatorname{MAJ}_3$ BNN (d = 256, w = 4, all 4 actions strictly singular with ranks [92, 120, 70, 116]): Synthesizes verified steering words (L = 4, 7, 8) in 0.57–1.06 ms (348×–693× faster than Python BFS).

Large-orbit singular scaling (d = 256, b = 4, m = 32, L = 10): MITM solves in 34.28 ms visiting 2,730 nodes (2.24 MB), whereas C11 unidirectional BFS hits the 500,000-state cap at 526.95 ms (> 183× state reduction).

C11-Accelerated Exact-$\mathbb{Q}$ Hankel WFA Realizer & Verifier (fast_hankel.py via algo_modp_nullspace + Multi-Prime CRT + Exact Integer-Cleared Verification):

100% object-for-object parity against structural_vision.ground_refinement.refine_weighted_against_ground:

D8_asym_16st (16D): 9,751.4 ms $\to$ 47.45 ms (205.5× speedup).

BF16_16st_full (16D): 10,124.1 ms $\to$ 56.28 ms (179.9× speedup).

BF16_64st_full (64D): > 25 s timeout $\to$ 365.78 ms (0.37 s).

BF16_128st_16D_quotient (128 states $\to$ 16D quotient): > 10 min wall $\to$ 40.36 ms.

BF16_128st_full (full-rank 128D, 70 CEGAR steps): > 10 min wall $\to$ 4.82 s (> 124× over the 10-minute wall, 100% exact $\mathbb{Q}$ certified).

Quantization-Induced Rank Lift Dynamic: Continuous 2-harmonic trigonometric readouts under IEEE-754 BF16 RNE introduce state-dependent dyadic rounding residuals that break exact $\mathbb{Q}$-linear dependence, lifting minimal Hankel rank to full $r = N$, whereas exact fiber-structured 128-state BF16 automata compress cleanly to $r = 16$ (40.36 ms).

## Entry 31 — Native Multi-Word Adjoint Navigation (d <= 256) & Built-In C11 Exact-$\mathbb{Q}$ Hankel WFA Engine (algosolve v2.6)

Domain: High-Dimension Singular Koopman Navigation (algosolve.koopman) & Exact-$\mathbb{Q}$ Weighted Automaton Realization (algosolve.hankel)

System Upgrade Applied:

Folded native C11+OpenMP multi-word navigators (algo_koopman_navigate_adjoint_mw and algo_koopman_navigate_uni_mw, words = 1..4, d <= 256, m <= 64) directly into src/algosolve_kernels.c and wired KoopmanModel.navigate / navigate_adjoint to dispatch natively in C11 up to d <= 256.

Built native C11 incremental mod-$p$ direct-sum equivalence BFS (algo_modp_bfs_equiv) in src/algosolve_kernels.c and created algosolve/hankel.py (refine_hankel_exact, HankelWFAModel) with progressive multi-prime CRT + exact $\mathbb{Q}$ certification.

Observed Results (All 15/15 Unit Tests Passing, 0 Compiler Warnings):

Multi-word d = 128 (words = 2) adjoint MITM navigation: Degree-7 monomial trigger (dim = 128) solved natively in C11 (len = 7, verified on simulate_nonlinear).

Built-in C11 exact-$\mathbb{Q}$ Hankel WFA realization (refine_hankel_exact):

16-state non-abelian $D_8$ antisymmetric observable: automatically compressed 16 → 8 minimal Hankel dimension (exact reflection symmetry halving), certified over $\mathbb{Q}$.

32-, 64-, and 128-state full-rank exact-$\mathbb{Q}$ automata: 32-state in 173.7 ms (dim = 32, 18 refs), 64-state in 2.03 s (dim = 64, 47 refs), and 128-state in 19.88 s (dim = 128, 89 refs, crt_p = 1, 100% exact word replay verified — breaking the > 10 min pure-Python wall).

## Entry 32 — Closed-Loop Nonlinear Physics Control Atlas & Zero-Measure Carleman Phase Transitions (algosolve v2.7)

Domain: Quantum Spin Control, Ecological Harvesting, Underwater Attitude Dynamics & Symmetry-Breaking Perturbation Laws (algosolve.control + algosolve.rational_koopman)

System Upgrade Applied: Added incremental NumPy state/suffix caching to algosolve.hankel (N = 64: 2.03 s → 1.49 s, N = 128: 19.88 s → 15.53 s), wired analyze_hankel into algosolve.analyze, and updated README.md across all 10 modules (all 15 unit tests passing).

Observed Results:

Quantum Spin & Kerr–Josephson Control (steer_bilinear_ode):

6D Heisenberg 2-Spin ($\mathbf{S}_2 \times \mathbf{S}_1$ + global drives, $P = 28 \to d = 12$, so(3) rank 3): steered to 6.91e-15 Koopman / 6.63e-11 RK4 error (422 ms); exchange-violating targets ($\mathbf{S}_1 \cdot \mathbf{S}_2: 0 \to 1$) certified ALGEBRAICALLY_UNREACHABLE (101 ms).

4D 2-Mode Cubic Kerr–Josephson (1-control bracket generation via fixed detuning + bs, $P = 15 \to d = 5$, $\mathfrak{su}(2)$ rank 3): steered to 9.82e-12 Koopman / 2.17e-11 RK4 error (172.4 ms).

4D Lotka–Volterra & 6D Kirchhoff–Clebsch Steering:

4D Cyclic Lotka–Volterra (g3, g4): g3 alone certifies $x_2 x_4$ as a reachability obstruction (10.4 ms); adding g4 lifts Lie rank 1 → 2 and steers both bilinear modes simultaneously to 3.11e-12 RK4 error (89.3 ms).

6D Kirchhoff–Clebsch: Reaction wheels preserve the coadjoint orbit ($C_1, C_2$, instant ALGEBRAICALLY_UNREACHABLE in 56.8 ms); external torques ext_M + ext_P generate the non-abelian 2D affine algebra $\mathfrak{aff}(1)$ (rank = 2) and steer helicity $C_2: 1 \to -3$ to 2.24e-11 RK4 error (248.6 ms).

Zero-Measure Carleman Discontinuity vs. Smooth Perturbation Scaling: On anisotropic Kerr ($\chi_2 = 1 + \epsilon$) and triaxial Euler ($\mathbf{I} = (1, 1 + \delta/2, 1 + \delta)$), any $\epsilon, \delta = 10^{-6}$ collapses exact $\mathbb{Q}$ Lie rank from 3 → 0 immediately ($d: 5 \to 2$ and $10 \to 1$), while applying the symmetric optimal schedule to the true perturbed ODE degrades smoothly along exact linear laws 0.2683 ε (Kerr) and 0.423 δ (Euler) across $[10^{-6}, 10^{-2}]$.

## Entry 33 — Wolfram Cellular Automata Algebraic Separation, Multi-Word CA Control & 35.2-Trillion-Graph Triangle-Parity Sums

Domain: Elementary Cellular Automata (Classes 2, 3, 4), Controlled CA Navigation, and Combinatorial CSPs (koopman + hankel + analyze + cubic)

Observed Results:

Wolfram Class 2 $\ll$ Class 4 $\ll$ Class 3 Forward Koopman Separation ($n = 12$ periodic ring):

Despite Rule 110 (Class 4, Turing-complete) having a strictly higher local ANF degree (3 vs. 2) than chaotic Rules 30 & 45 (Class 3), its exact forward Koopman closure at $n = 12$ is 4.4× smaller than Rule 30 (dim = 53 vs. 233) and avoids Rule 45's max_dim = 256 truncation, cleanly ordering Class 2 (dim = 6) $\ll$ Class 4 (41–53) $\ll$ Class 3 (233–>256).

Exact Hankel WFA realization (refine_hankel_exact, 24/24 certified) on $n = 7$ reveals chaotic Rule 45 traversing a 126/128-state cycle with full single-cell rank 126 yet exact 7× shift-invariance collapse under Hamming-weight readout (18 = 126/7), while Rule 110 compresses its 18-state orbit to $H_{\text{HW}} = 5$.

Multi-Word CA Control (navigate_adjoint, d = 72..134) & Reflection-Trap Certification:

On R90 + R150 + flip0 ($n = 10..16, d = 34..72$), navigate_adjoint automatically certified unreachable in 0.72–2.23 ms, uncovering a reflection-symmetry trap ($x_{n/2} \equiv 0$). Adding cyclic shift broke the symmetry and synthesized provably shortest 9-step paths on n = 16 (65,536 states, dim = 134) in 1.47 ms (165 visited states vs. $4^9 = 262,144$ naive BFS).

Latin Square $N = 4 \to 5$ XOR Transition & 35.2T-Graph Triangle-Parity Sums:

Uncompletable $4 \times 4$ Latin squares collapse to 0 conflicts via GF2_SEMANTIC_CERTIFIED (1.97–2.38 ms, 84–102 4-XORs); at $N = 5$, empty grids drop to 0 XORs (max_k = 4), while clues unit-propagate back to 84 XORs (1 conflict, 2.68 ms).

On $K_N$ Triangle-Parity Cubics, Mantel's bipartite basis ($h = \lfloor N^2/4 \rfloor$) bypasses greedy star locking (dim = N - 1), speeding up $K_8$ by 85× and evaluating exact signed triangle-parity sums over $2^{36} = 68.7\text{B}$ graphs ($K_9$, 23.58 ms) and $2^{45} = 35.2\text{T}$ graphs ($K_{10}$, $S = 8{,}698{,}986{,}496$ in 405.24 ms).

## Entry 34 — Automatic Mantel Hypergraph Packing, Multi-Start Antipodal Control & 5-XOR Extraction (algosolve v2.8)

Domain: Hypergraph Isotropic Packing (algosolve.cubic), Closed-Loop Nonlinear Control (algosolve.control), and Higher-Width Semantic XOR Extraction (algosolve.sat)

System Upgrade Applied:

Upgraded find_hypergraph_independent_basis with dynamic min-newly-forbidden multi-start greedy (algosolve/cubic.py), automatically escaping lexicographic star-locking (h = N - 1) to discover Mantel-scale bipartite independent sets on triangle hypergraphs.

Upgraded steer_bilinear_ode with 4-start Levenberg–Marquardt (algosolve/control.py) to escape antipodal $\mathrm{SO}(3)$ local minima at max_degree = 2.

Raised extract_semantic_xors / solve_cnf_hybrid default max_k from 4 to 5 (algosolve/sat.py), unlocking automatic 5-XOR extraction (e.g., empty $5 \times 5$ Latin squares).

Observed Results (All 16/16 Unit Tests Passing):

$K_9$ Triangle-Parity Cubic (36 edge vars, $2^{36} = 68.7\text{B}$ graphs): Upgraded find_hypergraph_independent_basis automatically breaks star-locking (8 → 20, exact Mantel optimal $h = \lfloor 9^2 / 4 \rfloor = 20$), evaluating exact $S(f_{K_9}) = 86{,}409{,}216$ in milliseconds out-of-the-box.

Antipodal Bloch Flip ($|0\rangle \to |1\rangle$ at max_degree = 2): Multi-start LM escapes the antipodal trap and reaches < 10^{-6} RK4 verified error.

5-XOR Semantic Extraction: Automatically detects exact 5-variable parity constraints (max_k = 5) with zero impact on 3-SAT overhead.

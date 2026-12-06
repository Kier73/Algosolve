# AlgoSolve Architecture

AlgoSolve is organized around a single mathematical principle: **classify the local and global geometry of a constraint system before searching**, eliminate every zero-curvature algebraic sub-problem exactly, and match any remaining combinatorial obstruction to a specialized native kernel.

---

## 1. Universal 5-Stage `RadialCascade` Funnel (`algosolve/radial_cascade.py`)

Every problem arriving at `radial_solve(spec)` (CNF, finite-domain $k$-coloring hypergraphs, or Ramsey $R(s,t)$) passes through a non-commutative, fail-closed pipeline:

1. **Origin & Shell Curvature Probe (`measure_shell_curvature`):**
   Starting from the highest-degree hub $v_0$, expand concentric geodesic balls $B_G(v_0, R)$ for $R = 0, \dots, R_{\max}$ and compute the discrete expansion profile:
   $$\kappa(R) = \frac{A(R)}{V(R)}, \qquad V(R) = \sum_{r=0}^{R} A(r)$$
   where $A(R) = |\{u : d_G(v_0, u) = R\}|$. This separates:
   - `EUCLIDEAN_LOW_CURVATURE` (low Cheeger constant, peelable / bounded-treewidth),
   - `SYMMETRIC_POLARITY_NAE3_SHELL` (symmetric NAE-3 / Pythagorean structure),
   - `CARDINALITY_BOTTLENECK_SHELL` (pigeonhole / clique-coloring bottlenecks),
   - `HYPERBOLIC_EXPANDER_SHELL` / `HYPERBOLIC_COMPLETE_RAMSEY_SHELL` (high expansion).

2. **Zero-Curvature Algebraic Absorption:**
   Strips exact $\mathbb{F}_2$ XOR parity systems, Horn / 2-SAT implications, and Blocked-NAE-3 2-cores before any geometric or stochastic branching.

3. **Curvature-Guided Primary Dispatch & Auto-Concept Contraction:**
   Routes directly to the perspective matching the detected curvature regime, and automatically evaluates Extended-Frege bridge-contraction definitions via `curvature_guided_concept_eval` when cardinality/expander bottlenecks are detected.

4. **Breathing Shell Escalation:**
   Escalates residual tangles through collective multi-variable droplets, local CDCL re-gluing (`ramsey_local_tangle_cdcl_reglue`), or minimum-codimension constructive boundary lifts (`Perspective18`).

5. **Fail-Closed $\mathcal{K}_3$ Gate & Open `InvariantTaxonomy`:**
   Every returned model or refutation is independently checked. Unseen obstruction signatures are minted as `PROVISIONAL` records in `InvariantTaxonomy` (`CERTIFIED`, `PROVISIONAL`, `HYPOTHESIZED`).

---

## 2. Radial Boolean & Dimensional Cascade Engine (`algosolve/radial_boolean.py`)

Introduced in v9.0–v9.2, this module unifies five coordinate-free primitives:

1. **`RadialBallSolver` (Discrete Hamming-Ball & Alternating-Ring Algebra):**
   Represents constraints as Hamming-shell predicates $R_{S,c,A}(x) = \mathbf{1}[d_H(x|_S, c) \in A]$ invariant under $\mathbb{Z}_2^n \rtimes S_n$, supporting disjoint ball-packing refutations, triangle-inequality tightening, and incremental $\mathbb{F}_2$ bitmask RREF parity contraction.

2. **Dimensional Cascade ($S^{d-1} \to \dots \to S^1 \to \mathbb{Z}_2$):**
   Lifts Ising / spin-glass variables $s_i \in \{-1, +1\}$ to unit vectors $\mathbf{u}_i \in S^{d-1} \subset \mathbb{R}^d$ ($d \in \{16, 8, 4, 2\}$) minimizing
   $$E(\{\mathbf{u}_i\}) = -\frac{1}{2} \sum_{i,j} J_{ij}\,\langle \mathbf{u}_i, \mathbf{u}_j \rangle$$
   with Cavity–Onsager damping and staged principal-axis projection $S^{15} \to S^7 \to S^3 \to S^1 \to \mathbb{Z}_2$ (`solve_radial_cascade_spin_c11`), optionally fused with C11 collective droplet ejection chains (`solve_spin_glass_cascade_droplet`).

3. **Radial Harmonic Analysis (Krawtchouk & Delsarte LP):**
   Uses exact integer-recurrence Krawtchouk polynomials $K_k(d; n)$ to construct the involutory radial Hadamard unitary $H_{\text{rad}}^{(n)}$, compute $O(n^2)$ radial Forrelation amplitudes, and produce zero-branching degree-2 Walsh–Hadamard SoS (Delsarte LP) UNSAT certificates (`delsarte_krawtchouk_refute`).

4. **Helly Metric Dual (`helly_distance_matrix_dual`):**
   Solves the coordinate-free distance-matrix dual
   $$\Phi(\lambda) = \frac{1}{2}\lambda^\top D^{\circ 2} \lambda - \lambda^\top r^{\circ 2}$$
   via Away-Step Frank–Wolfe to certify metric / discrete Helly obstructions.

5. **Poincaré Radial Stratification (`poincare_radial_profile`):**
   Maps node centrality to hyperbolic radii $r_i = \tanh(\rho_i / 2)$ and uses $r_{\text{std}}$ to distinguish hierarchical/backbone graphs from flat regular expanders.

---

## 3. Algebraic, Quantum & Dynamical Engines

Beyond SAT/CSP/Ramsey, AlgoSolve includes exact algebraic engines shared across `Perspective1`–`Perspective2` and the top-level API:

- **$\mathbb{F}_2$ Linear & Cubic Exponential Sums (`gf2.py`, `cubic.py`):** Finds maximal isotropic subspaces $H \subseteq \mathbb{F}_2^n$ of degree-3 polynomials $f(x)$ so that $f$ becomes quadratic on cosets of $H$, reducing exact Gauss sum evaluation $S(f) = \sum_{x \in \mathbb{F}_2^n} (-1)^{f(x)}$ by a factor of $2^{\dim H}$.
- **Clifford+T Moving-Frame Compression (`circuit.py`):** Compresses non-Clifford $T$-gate amplitudes via adjoint prefix cancellation and moving-frame matroid width reduction.
- **Exact $\mathbb{F}_2$ & $\mathbb{Q}$ Koopman / Darboux Distillation (`koopman.py`, `rational_koopman.py`, `control.py`, `perturb.py`, `hankel.py`):** Builds finite-dimensional Koopman closures for $O(\log T)$ state prediction, backward adjoint navigation, continuous-time Lie-derivative / Darboux invariant distillation, Hankel WFA realization, and spectral Carleman perturbation steering.

---

## 4. Cooperative `MetaLoop` Epistemic Firewall (`algosolve/perspective_metaloop.py`)

`meta_loop_perspective` coordinates heterogeneous solvers through a shared `BlackboardState` with strict epistemic isolation:

- **Tier-1A:** Exact logical deductions (units, binary implications, $\mathbb{F}_2$ linear equations).
- **Tier-1B:** Epoch-guarded equisatisfiable reductions paired with LIFO witness reconstruction stacks.
- **Tier-2:** Isolated heuristic hints (warm starts, activity weights, phase biases) that can guide search without corrupting soundness.

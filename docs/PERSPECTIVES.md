# Registered Perspectives & Native Kernels

AlgoSolve registers **20 strategies** (`Perspective1`–`Perspective19` plus `MetaLoop`) under `PerspectiveHypervisor` (`algosolve/perspectives.py`), backed by C11 + OpenMP kernels in `src/algosolve_kernels.c`.

## 1. Strategy Catalog

| Strategy | Module | Core Collapse Paradigm |
|---|---|---|
| `Perspective1` | `perspectives.py` | Symmetry-to-Backdoor Cascade: Renamable-Horn, 2-SAT Tarjan SCC, $\mathbb{F}_2$ XOR elimination, strong backdoors |
| `Perspective2` | `perspectives.py`, `perturb.py` | Spectral Carleman–Koopman Perturbation: continuous ODE / bilinear control invariant lifting & steering |
| `Perspective3` | `perspective3_lattice.py` | Conic Lattice Cut-Contraction: rank-1 binary-clique CG lifting, BigInt LLL, RoundingSat PB saturation |
| `Perspective4` | `perspective4_macaulay.py` | Graded $\mathbb{F}_2$ Macaulay / ElimLin: degree-2 ANF gate extraction, Courtois–Meier annihilators, Nullstellensatz $1=0$ |
| `Perspective5` | `perspective5_sp_probsat.py` | Damped Survey Propagation ($\lambda=0.5$) + Break-Only ProbSAT with $\mathcal{K}_3$ guard & C11/OpenMP acceleration |
| `Perspective6` | `perspective6_spectral_sdp.py` | Spectral / Low-Rank SDP & SoS: Burer–Monteiro oblique-manifold optimization + dual KKT eigenvalue UNSAT |
| `Perspective7` | `perspective7_treewidth.py` | Bounded-Treewidth Tensor Contraction: min-fill elimination, $O(n \cdot 2^w)$ Boolean tensor buckets, fringe peeling |
| `Perspective8` | `perspective8_symmetry.py` | Automorphism Orbit Collapse: 1-WL signed incidence refinement, BreakID row-interchangeability SBPs |
| `Perspective9` | `perspective9_dynamical_ctds.py` | Virtual-Layer CTDS Dynamical SAT: adaptive Heun RK2 log-Lagrange ODE + rigidity/chaos telemetry |
| `Perspective10` | `perspective10_bitsliced_probe.py` | 64-Lane `uint64` SWAR Bit-Sliced Probing: lockstep dual-rail failed-literal & backbone extraction |
| `Perspective11` | `perspective11_active_narrowing_bce.py` | Active Narrowing, Blocked Clause Elimination (BCE), and NAE-3 2-Core Peeling |
| `Perspective12` | `perspective12_er_congruence.py` | Extended-Resolution Congruence Closure & relational composition synthesis (circuit miters) |
| `Perspective13` | `perspective13_unsat_diagnosis.py` | Deep UNSAT Obstruction Diagnosis: MUS shrinking, MARCO/MCS hitting-set duality, constructive SAT repair |
| `Perspective14` | `perspective14_nulla_fp.py` | Finite-Field $\mathbb{F}_p$ Nullstellensatz / polynomial coloring certificates |
| `Perspective15` | `perspective15_ddnnf_compile.py` | d-DNNF Knowledge Compilation & exact `#SAT` model counting |
| `Perspective16` | `perspective16_mps_dmrg.py` | Matrix Product State (MPS) / DMRG tensor-network ground-state solver |
| `Perspective17` | `perspective17_macro_fusion.py` | Learned Macro-Fusion Replay: direct cross-perspective pipeline replay from telemetry |
| `Perspective18` | `perspective18_boundary_lift.py` | Constructive Boundary Lift: lifts UNSAT instances into minimum-codimension SAT space (e.g., $\text{PHP}(n+1,n) \to +1$ slot, expander gauge lifts) |
| `Perspective19` | `perspective19_mirror_negotiator.py` | Dynamic Frustration Mirror Negotiator, Collective Droplets, Finite-Domain $k$-Color Kempe Mirror, and 64-bit Bitmask Ramsey Tabu-Mirror / Orbit Quotient |
| `MetaLoop` | `perspective_metaloop.py` | Cooperative interleaved multi-perspective blackboard with two-tier epistemic firewall |

## 2. Vantage-Point Engines (`algosolve/vantage_points.py`)

- `syzygy_teleport_f2`: Zero-tensor syzygy jumping on $\mathbb{F}_2$ matrix-multiplication flip graphs.
- `primal_dual_repulsion_ramsey`: Coupled Primal Tabu-Mirror $\leftrightarrow$ Dual Local CDCL UNSAT-core repulsion for Ramsey colorings.
- `curvature_guided_concept_eval`: Radial shell compression scoring for automatic Extended-Frege concept definitions.

## 3. Native C11 + OpenMP Kernels (`src/algosolve_kernels.c`)

Compiled with `-O3 -march=native -fopenmp -funroll-loops -fno-math-errno -Wall -Wextra` (zero warnings):

- `algo_cdcl_solve` — Zero-allocation 2-watched-literal CDCL solver
- `algo_find_isotropic_rref`, `algo_cubic_gauss_sum` — $\mathbb{F}_2$ cubic isotropic packing & exact character sums
- `algo_eval_mf_amplitude` — Clifford+T moving-frame amplitude evaluator
- `algo_koopman_closure`, `algo_koopman_predict_pow`, `algo_koopman_navigate_u64`, `algo_koopman_pullback_batch` — Exact $\mathbb{F}_2$ Koopman operator kernels
- `algo_bcp_64_lanes` — 64-lane SWAR bit-sliced unit propagation
- `algo_probsat_omp` — OpenMP parallel break-only ProbSAT
- `algo_sp_damped_c11`, `algo_sp_decimate_c11` — Log-free warm-started Survey Propagation & decimation
- `algo_mirror_negotiator_omp`, `algo_droplet_negotiator_c11` — Dynamic frustration Mirror Negotiator & collective droplet ejection chains
- `algo_csp_kempe_negotiator_omp` — Finite-domain $k$-color hypergraph Kempe-chain mirror
- `algo_ramsey_mirror_omp`, `algo_ramsey_orbit_mirror_omp` — 64-bit bitmask Ramsey Tabu-Mirror & orbit-quotient search
- `algo_flip_graph_f2_omp` — Exact zero-defect $\mathbb{F}_2$ tensor flip-graph reducer
- `algo_radial_cascade_spin_omp` — OpenMP $S^{d-1} \to \dots \to S^1 \to \mathbb{Z}_2$ dimensional cascade spin-glass optimizer

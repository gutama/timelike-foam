# Spacetime tetrahedra in Clifford-Weyl algebra across three geometries

This note covers `clifford_weyl.py` and `spacetime_tetrahedron.py`. It brings
the graded geometric product of *One Graded Geometric Product for Bosons and
Fermions* (`ai.viXra:2611.0071`) and the three-geometries framework of *Quantum
Reconstruction Across Three Geometries* (`ai.viXra:2611.0066`) into
`timelike-foam`, and uses them to construct a unified spacetime tetrahedron
across all three causal geometries in `(+---)` Minkowski space.

## Three geometries of a spacetime tetrahedron

In `(+---)` Minkowski space with Bargmann null Witt pair
`n_+ = (e_0 + e_3)/sqrt(2)` and `n_- = (e_0 - e_3)/sqrt(2)` (`n_+/-^2 = 0`,
`n_+ . n_- = 1`), the tangent frame and hyperplane normal

```text
u_0(kappa) = (n_+ - kappa n_-) / sqrt(2),   u_1 = e_1,   u_2 = e_2,
N(kappa)   = (n_+ + kappa n_-) / sqrt(2)
```

satisfy `u_0^2 = -kappa`, `u_1^2 = u_2^2 = -1`, `N^2 = +kappa`, and
`N . u_a = 0` for every real `kappa`:

| Parameter `kappa` | Geometry | Causal type | Edge-Gram inertia | Normal `N^2` | Stabilizer `g_kappa` |
| --- | --- | --- | --- | --- | --- |
| `kappa > 0` (`+1`) | elliptic / Euclidean | spacelike | `(0, 3, 0)` | timelike (`> 0`) | `Spin(3) ~ SU(2)` |
| `kappa = 0` | parabolic / Galilean-Carrollian | null | `(0, 2, 1)` | null (`= 0`) | spin double cover of `ISO(2)` |

For a supplied `kappa`, its sign is used exactly, even when `|kappa|` is
below a numerical eigenvalue tolerance. Sylvester's law fixes the inertia of
the edge Gram matrix for affinely independent intrinsic vertices. Scalar edge,
face, and volume invariants are evaluated in the intrinsic metric to avoid
loss of significance from cancellation in ambient `(+---)` components near
the null limit. Ambient bivectors and trivectors are still constructed and
tested independently. When only measured edge squares or simplex vertices are
supplied, the inferred inertia is numerical and a tolerance is needed to
identify a null direction; an unresolved nonzero eigenvalue cannot reliably
be distinguished from zero by those inputs alone.
| `kappa < 0` (`-1`) | hyperbolic / Lorentzian | timelike | `(1, 2, 0)` | spacelike (`< 0`) | `Spin^+(1, 2) ~ SU(1, 1)` |

For any four affinely independent intrinsic coordinates `c_v = (c_{v,0}, c_{v,1}, c_{v,2})`,
the embedded vertices `X_v = origin + c_{v,a} u_a(kappa)` define four oriented
boundary faces with simple `Cl(1,3)` area bivectors
`B_f = F_{f,0} (u_1 ^ u_2) + F_{f,1} (u_2 ^ u_0) + F_{f,2} (u_0 ^ u_1)`:

- **Closure and simplicity.** `sum_f B_f = 0`, `sum_f F_f = 0`,
  `B_f ^ B_f = 0`, and `N(kappa) |_ B_f = 0` hold identically for every `kappa`.
- **One quadratic form.** Every face bivector square satisfies

  ```text
  -B_f^2 = F_{f,0}^2 + kappa (F_{f,1}^2 + F_{f,2}^2) = Q_kappa(F_{f,0}, |F_{f,perp}|),
  ```

  the exact quadratic form governing the three geometries in `ai.viXra:2611.0066`.
- **Three-volume trivector.** `V_tau = (1/6) e_{01} ^ e_{02} ^ e_{03}` obeys
  `V_tau^2 = +kappa vol_coord^2`.
- **Null Bargmann recovery.** At `kappa = 0`, the degenerate metric cannot see
  `F_{f,1}`, `F_{f,2}`, or the null vertex heights `c_{v,0}` (the geometric
  counterpart of Corollary 3.2 in `ai.viXra:2611.0066`). Pairing with the
  conjugate null vector `n_-` recovers both `sqrt(2) |n_- |_ B_f| = |F_{f,perp}|`
  and `c_{v,0} = sqrt(2) (n_- . (X_v - X_0))`.
- **Stabilizer rotors, Wick duality, and contraction.** The rotors
  `R_kappa(theta) = exp(-theta B / 2) = C_kappa(theta/2) - S_kappa(theta/2) B`
  fix `N(kappa)`, act on intrinsic coordinates by `M_kappa(theta)`, and preserve
  all six edge squares and face invariants. Analytic continuation `t -> i t`
  sends `kappa -> -kappa` (exchanging spacelike and timelike tetrahedra while
  fixing `kappa = 0`), and `kappa = +/- 1/c^2 -> 0` contracts to the null
  tetrahedron at rate `O(c^{-2})`. `wick_partner` checks the tetrahedron
  itself: the partner's edge squares and face invariants must equal the
  `kappa` forms continued to `c_0 -> i c_0` (`wick_continuation_residuals`).
  These are invariant consistency checks, not uniqueness tests. In particular,
  different null heights have identical metric invariants at `kappa = 0`.

## Signed-length reconstruction and simplex-facet extraction

`SpacetimeTetrahedron.from_edge_squares` reconstructs a tetrahedron from its
six signed squared edge lengths across all three Minkowski inertias
`(0, 3, 0)`, `(1, 2, 0)`, and `(0, 2, 1)` (with optional Bargmann `null_heights`
for the null case) and rejects non-Minkowski inertias such as `(2, 1, 0)`.

`SpacetimeTetrahedron.from_simplex_facet` extracts any spacelike, timelike, or
null tetrahedral facet from an existing `LorentzianSimplex` in
`reconstruction.py`.

Each spacelike face of a timelike tetrahedron carries a `D+` or `D-` hint: the
time orientation of the face's outward normal inside the tetrahedron. The
hint depends only on the geometry and the time orientation. Frame choices,
vertex order, mirror images and proper orthochronous motions leave it
unchanged; time reversal swaps it. Orientation reversal of a shared boundary
is the separate `SharedTimelikeTetrahedron.boundary_antipode` map.

`to_shared_timelike_tetrahedron` assigns CH labels to a timelike tetrahedron
and keeps each face's geometric area.

- **Spacelike faces.** The label is the half-integer `k >= 3/2` whose
  `gamma sqrt(k(k-1))` is nearest the area.
- **Timelike faces.** The label is `s` with `gamma sqrt(s^2 + 1/4) = A`. An
  area below `gamma/2` raises.
- **Quantization error.** The labels are quantized, and
  `area_formula_residuals()` reports the discrete error face by face.
- **The paired backend.** `TimelikeIntertwinerBasis.paired_discrete_series`
  needs two `D+` and two `D-` faces with equal `k`, which a generic tetrahedron
  does not have. Pass `k_override` to use it; the residuals then measure the
  distance to the equal-area tetrahedron (about `-0.5` for
  `paired_spacelike_face_timelike_tetrahedron` at `gamma = 1.2`, `k = 3/2`).

## Clifford-Weyl algebra `CW(E, B)` on the tetrahedron

`clifford_weyl.py` implements the graded PBW algebra `CW(E, B)` with
defining relation `x y - (-1)^{|x||y|} y x = B(x, y) 1`, super-symmetrization
`Q`, associative star product `F * G = Q^{-1}(Q(F) Q(G))`, orthosymplectic
quadratics `osp(E, B)`, graded Wick functionals, Theorem 3.5 Gaussian
positivity, `Cl_kappa`, Bargmann null pairs, `PhaseSpaceKappa`, and finite
Fock-space graded reflections.

The algebraic identities are exact, but the implementation evaluates finite
polynomials with complex floating-point coefficients (not arbitrary-precision
symbolic arithmetic). The defining parity and super-skew relations are
validated before rewriting; cached form and element data are read-only.
Compensated summation retains every representable nonzero residual instead of
pruning by a relative cancellation cutoff. Super-symmetrization uses a cached
recurrence grouped on the first generator, avoiding factorial permutation
enumeration. Graded Wick covariances must satisfy their two-point relations;
the numerical positivity test uses a positive diagonal congruence of the Gram
matrix so independent generator normalizations do not hide negative modes.

On a spacetime tetrahedron of geometry `kappa`:

- `TetrahedronCWAlgebra.create(kappa, include_bargmann_partner=...)` combines
  bosonic Weyl phase-space modes `(q_a, p_a)` with fermionic Clifford vectors
  `(u_0, u_1, u_2)` (or the nondegenerate 4D Bargmann Witt basis
  `(n_+, n_-, u_1, u_2)`). Both sectors and their sum `J_a = L_a + S_a` obey
  the exact `g_kappa` algebra:

  ```text
  [J_3, J_1] = i J_2,   [J_3, J_2] = -i J_1,   [J_1, J_2] = i kappa J_3.
  ```

  The tests also exponentiate the adjoint representation of each `J_a` on
  the Weyl configuration generators and the intrinsic Clifford vectors, and
  compare with the independently constructed spacetime rotor, including the
  degenerate plane and the nondegenerate Bargmann embedding.

- `TetrahedronFourFaceCW.create(kappa)` builds four commuting face Weyl
  algebras whose summed closure operators `G_a^{tot} = sum_{f=0}^3 L_a^{(f)}`
  obey `g_kappa` identically across all three geometries. This establishes the
  closure *algebra*, not its invariant-state constraint or an intertwiner
  projector; those require a representation and physical state space.
- `BargmannNullSystem.lorentzian_plus_minus()` identifies the Krein symmetry
  `J = gamma_0` and CAR null fermion `f = (gamma_0 + gamma_3)/2` in
  `timelike-foam`'s `(+---)` Dirac matrices. `f^dagger f = J f` is the
  linear map `H(N) = gamma_0 N-slash` evaluated at the null endpoint
  `N = n_+/sqrt(2)`, where it is a rank-2 projector rather than a positive
  metric. `dirac_fiber_metric(N)` rejects that endpoint and approaches it
  linearly: at `N = n_+/sqrt(2) + eps e_0` the distance is exactly `2 eps`.
  The bridge methods import `curvature` lazily, so `clifford_weyl.py` loads
  as pure algebra.
- `tetrahedron_gaussian_state` builds a graded Gaussian functional from a
  realified focusing operator `F` and four-vertex Majoranas, and checks it
  against Theorem 3.5 of `ai.viXra:2611.0071`. It is a positive state if and
  only if `F > 0`, `thermal_scale >= 1/2`, and `||M|| <= 1`. The `F > 0` part
  holds by construction, since the covariance is
  `thermal_scale * diag(F^{-1}, F)`. This is a consistency demonstration of the
  criterion, not independent evidence about focusing.
- `tetrahedron_bipartite_reflection` realizes the particle-hole reflection
  across the tetrahedral bipartition `{0, 1} <-> {2, 3}` on the 4-cycle
  `0-1-3-2-0`, confirming twisted reflection positivity on full `A_+` for
  `t_cross_02 >= 0`, `t_cross_13 <= 0` (`ai.viXra:2611.0071`,
  Proposition 5.5(iii)), even-subalgebra `A_+^{0}` positivity (`even_only=True`)
  under both `pi`-flux sign patterns (Corollary 5.3), and failure already on
  `A_+^{0}` at zero flux `t_cross_02 * t_cross_13 > 0` (Proposition 5.6). This
  is a finite-temperature Gram-matrix diagnostic for the specified Hamiltonian
  and basis, not a proof over all couplings or temperatures. At `beta=0`, the
  Gram matrix has no dependence on the hopping or flux. This is a square
  plaquette inside the tetrahedral 1-skeleton. The other two edges,
  `(0, 3)` and `(1, 2)`, also cross the reflection plane but are not reflection
  pairs, so they are omitted; hopping on all six edges is not covered.

## Evidence boundary

- **Tier A (exact finite algebra):** PBW normal ordering, `osp(E, B)`
  quadratics, Gaussian positivity, `Cl_kappa` rotors/Wick/contraction,
  Bargmann/Krein identities and `dirac_fiber_metric` null limit, 4D tetrahedral
  embedding, closure, `Q_kappa` area law, signed-length reconstruction in all
  three inertias, facet extraction, `TetrahedronCWAlgebra`,
  `TetrahedronFourFaceCW`, and bipartite reflection positivity.
- **Tier C (model-dependent):** `tetrahedron_matter_probe`, which places graph
  Dirac fermions and `H(N)`-metric bosons on the tetrahedral 1-skeleton `K_4`
  with a chosen stabilizer holonomy and area-scaled focusing coupling.
- Neither module solves the open noncompact CH dynamics or continuum gravity
  gates listed in `RESEARCH_STATUS.md`.

# Coupled gravitational-matter backreaction and Carroll contraction on a closed hinge star

This note documents `hinge_backreaction.py`, which extends the closed timelike
hinge star (`hinge_star.py`) and unified three-geometry four-simplex
(`spacetime_four_simplex.py`) to:

1. assemble `n >= 3` four-simplices around an internal triangle hinge `h = (0, 1, 2)`
   across Euclidean (`kappa > 0`), Carroll-null (`kappa = 0`), and Lorentzian
   (`kappa < 0`) geometries;
2. derive interior dihedral angles, deficit `epsilon`, `g_kappa`-isometry
   Poincare holonomy `(Lambda, b)`, and continuous Dirac spin holonomy
   `U_spin(epsilon)` strictly from signed squared edge lengths (plus shared
   radical clock coordinates `c_0` at `kappa = 0`);
3. construct the coupled gravitational-matter effective action combining the
   Hartle-Sorkin Regge action with dual-ring Dirac fermions and `H(N)`-metric
   bosonic focusing;
4. solve for stationary rim-edge configurations with and without matter;
5. measure matter-induced shifts in curvature, geometry, spin holonomy, and
   focusing (including `CW(E, B)` Gaussian positivity);
6. derive and verify the **intrinsic `kappa = 0` Carroll Regge-Hartle-Sorkin
   limit** and **4D Carroll Schlafli identity**, contrasting controlled
   `O(c^-2)` contraction from both signs against the failure of the naive
   unrescaled `kappa -> 0` limit.

Causal curvature `kappa in R` is kept strictly separate from any quantization
or hypercomplex scalar in the Clifford-Weyl manuscripts.

## 1. Algebras, signatures, and Carroll-connected hinge star

Fix coordinates `x = (c_0, c_1, c_2, c_3)` and metric
`g_kappa = diag(-kappa, -1, -1, -1)`:

| Regime | Algebra | Edge-Gram inertia | Connected volume-preserving stabilizer | Shared facets `tau_i = (0,1,2,a_{i+1})` | Boundary facets `beta_v` |
| --- | --- | --- | --- | --- | --- |
| `kappa > 0` | `Cl(0, 4)` | `(0, 4, 0)` | `SO(4)` | spacelike (approaching vertical null as `kappa -> 0+`) | spacelike |
| `kappa = 0` | `Cl(0, 3, 1)` + 5D `Cl(1, 4)` Bargmann lift | `(0, 3, 1)` | `ISO(3)` (`SO(3) |-x R^3`) | vertical null `(0, 2, 1)` | spacelike `(0, 3, 0)` |
| `kappa < 0` | `Cl(1, 3)` | `(1, 3, 0)` | `SO^+(1, 3)` | timelike `(1, 2, 0)` | spacelike `(0, 3, 0)` |

`CARROLL_HINGE_POINTS` places the internal hinge `h = (0, 1, 2)` in the
`(c_0, c_1)` plane with all three edges strictly spacelike
(`0 = (0, 0, 0, 0)`, `1 = (0.20, 1.0, 0, 0)`, `2 = (-0.15, 2.0, 0, 0)`,
Bargmann null area `A_h^{Barg} = 0.275`, metric area
`A_h(kappa) = sqrt(|kappa|) A_h^{Barg}`). Because every edge of `h` is
spacelike, all three boundary facets of every simplex stay strictly spacelike
across the entire interval `kappa in [-1, +1]` with **zero light-cone
crossings** during contraction from `kappa = +/-1` to `kappa = 0`.

## 2. Derived deficit, Poincare holonomy, and spin lift (Tier A)

`reconstruct_three_geometry_hinge_star` takes only the ten signed squared edge
lengths of each simplex `sigma_i = (0, 1, 2, a_i, a_{i+1})` (and shared
vertex `c_0` clocks when `kappa = 0`, since `e_0 in ker(g_0)` is invisible to
`g_0`). It:

- rebuilds each simplex independently via `SpacetimeFourSimplex.from_edge_squares`;
- enforces hard shape matching on all `n` shared tetrahedra `tau_i` (all six
  shared edge squares, all four shared triangle metric/Bargmann areas, and
  shared `c_0` differences at `kappa = 0`), using the local edge-square and
  clock scales rather than an absolute length-unit floor;
- derives interior hinge dihedral angles `theta_i` and deficit
  `epsilon = 2 pi - sum_i theta_i`;
- develops `sigma_1, ..., sigma_{n-1}` into the frame of `sigma_0` by exact
  `g_kappa`-isometries placing adjacent apexes on opposite affine sides of
  `tau_i`, then closes across `tau_{n-1}` to obtain `(Lambda, b)`.

Across all three geometries (including `kappa = 0`), the derived closing
holonomy `(Lambda, b)`:

- preserves `g_kappa` (`||Lambda^T g_kappa Lambda - g_kappa|| ~ 1e-15`) with
  `det(Lambda) = +1`;
- fixes the hinge pointwise (`||Lambda x_v + b - x_v|| ~ 1e-16` for `v in h`);
- preserves the Carroll radical `e_0` at `kappa = 0` (`||Lambda e_0 - e_0|| ~ 1e-16`);
- acts in the oriented 2D spatial normal plane `(n_1, n_2)` orthogonal to `h`
  as a pure Euclidean rotation by `-epsilon`.

In the unit-signature frame `hat_x = diag(sqrt(|kappa|), 1, 1, 1) x` (or `x`
at `kappa = 0`), the continuous Dirac spin lift `U_spin(epsilon)` matches the
vector holonomy `hat_Lambda` to `~1e-15`, has spectral obstruction
`|det(I - U_spin)| = 16 sin^4(epsilon / 4)`, and is isometric with respect to
the hinge-observer positive fiber metric `H(N)` (`det H(N) = 1` for the
normalized observer; the Euclidean and Carroll frames used here have `H = I_4`).
The spin sign is fixed by the oriented normal plane and the Clifford-signature
convention, continuing from the flat star. At an odd multiple of `pi` the two
possible signs have the same vector action; choosing by the smaller vector
residual alone would introduce an artificial branch jump.

## 3. Why naive Regge fails at `kappa = 0` and the exact Carroll limit (Tier A)

In metric `g_kappa = diag(-kappa, -1, -1, -1)`, the ordinary Hartle-Sorkin
Regge action of a hinge star with boundary reference dihedrals `psi_bar_b`,

```text
I_grav^{HS}(kappa) = A_h(kappa) epsilon_h + sum_{b in partial Delta_2} A_b(kappa) (psi_b(kappa) - psi_bar_b(kappa)),
S_grav(kappa)      = -I_grav^{HS}(kappa) / (8 pi G),
```

**vanishes uniformly as `O(sqrt(|kappa|)) = O(1/c)` as `kappa -> 0` at fixed `G`**:

- The bulk term scales as `A_h(kappa) epsilon_h = sqrt(|kappa|) A_h^{Barg} epsilon_h`.
- On every boundary triangle `b`, the metric area approaches the finite
  spatial area `A_b^{spatial}`, while the non-constant part of the boundary
  dihedral `psi_b(kappa) - psi_bar_b(kappa)` scales as `O(sqrt(|kappa|))` on
  both `(spacelike, spacelike)` and `(spacelike, vertical-null)` facet pairs.

Hence evaluating the ordinary nondegenerate Regge action at `kappa = 0` gives
`S_grav(0) = 0` identically: the gravitational Hessian vanishes, and any
matter holonomy term either collapses the deficit to zero at `O(1/c)` or
destabilizes the geometry.

### Intrinsic `kappa = 0` Carroll dihedrals and 4D Carroll Schlafli identity

On any `kappa = 0` four-simplex `sigma`, let `alpha_a = (alpha_{a,0}, alpha_{a,sp})`
be the `GL(4)`-covariant unit outward affine conormal of facet `a`
(`alpha_a(e_k) = 0`, `alpha_a(x_opp - x_0) < 0`):

- For a **spacelike facet** `beta` (`alpha_{beta,0} != 0`, inertia `(0, 3, 0)`),
  define its radical sign `sigma_beta = sgn(alpha_{beta,0}) in {+1, -1}` and
  Carroll slope `w_beta = alpha_{beta,sp} / alpha_{beta,0} in R^3`.
- For a **vertical null facet** `tau` (`alpha_{tau,0} = 0`, inertia `(0, 2, 1)`),
  define its spatial outward unit normal `u_tau = -alpha_{tau,sp} / ||alpha_{tau,sp}|| in S^2`.

Expanding the unit-signature facet normals `hat_n_a(kappa)` to `O(sqrt(|kappa|))`
from **both** `kappa -> 0+` and `kappa -> 0-` gives a unique, finite,
intrinsic `kappa = 0` area `A_t^{Car}` and dihedral `Theta_t^{Car}` on every
hinge `t` of `sigma` (`carroll_simplex_dihedrals`):

| Facet pair meeting at hinge `t` | `A_t^{Car}` | `Theta_t^{Car}` |
| --- | --- | --- |
| `(null, null)` facets `tau_1, tau_2` | `A_t^{Barg}` | `arccos(u_{tau_1} . u_{tau_2})` (`= pi - theta_int`) |
| `(spacelike, spacelike)` facets `beta_1, beta_2` | `A_t^{spatial}` | `sigma_{beta_1} sigma_{beta_2} ||w_{beta_1} - w_{beta_2}||` |
| `(spacelike, null)` facets `beta, tau` | `A_t^{spatial}` | `sigma_beta (w_beta . u_tau)` |

These satisfy three exact Tier A theorems verified to machine precision
(`~1e-16`) by `carroll_schlafli_variation`:

1. **Exact 4D Carroll Schlafli identity:** for every nondegenerate `kappa = 0`
   four-simplex (`sssss` all-spacelike under arbitrary 20-component
   perturbations, or `ssssn` / `sssnn` / `ssnnn` under vertical-preserving
   perturbations),
   ```text
   sum_{t in 10 hinges} A_t^{Car} d(Theta_t^{Car}) = 0.
   ```
2. **Exact `ISO(3)` Carroll-shear invariance:** under `c_0 -> c_0 + v . x`,
   each slope shifts uniformly (`w_beta -> w_beta - v`), leaving
   `space-space` and `null-null` terms invariant; on each vertical null facet
   `tau`, 2D FTGC area balance gives `sum_{beta cap tau} sigma_beta A_{beta cap tau}^{spatial} = 0`,
   so even the **bare** Carroll Regge sum `sum_{t in 10} A_t^{Car} Theta_t^{Car}`
   is strictly invariant under all spatial rotations, Carroll shears, and
   translations.
3. **Homogeneity and controlled Hartle-Sorkin limit:** under radical clock
   rescaling `c_0 -> alpha c_0` (`alpha > 0`), every term scales homogeneously
   with degree `+1`. Rescaling Newton's constant as
   `G_C = G / sqrt(|kappa|) = c G` gives the finite Carroll
   Regge-Hartle-Sorkin action for this fixed clock and boundary-reference family,
   approached at `O(|kappa|) = O(c^-2)` from
   **both** Euclidean (`kappa -> 0+`) and Lorentzian (`kappa -> 0-`) sides:
   ```text
   I_Car^{HS} = lim_{kappa -> 0^+/-} I_grav^{HS}(kappa) / sqrt(|kappa|)
              = A_h^{Barg} epsilon_h + sum_{b in partial Delta_2} A_b^{spatial} (Psi_b^{Car} - Psi_bar_b^{Car}).
   ```

Cancellation-free half-angle formulas (`rescaled_boundary_dihedral`: `atan2`
and `-asin` for `kappa > 0`, `asinh` with stabilized `|n_{a,0}| - |n_{b,0}|`
for `kappa < 0`) evaluate `Psi_b(kappa)` down to `|kappa| -> 0` without
floating-point cancellation. Each formula removes a constant offset (`0` or
`pi` for two boundary facets, `pi/2` for a boundary and a shared facet), which
cancels in `Psi_b - Psi_bar_b` only if both sides remove the same one. For two
boundary facets the offset is fixed by the sign `sigma_a sigma_b`. At
`kappa <= 0` the facets' time orientations (radical signs at `kappa = 0`) fix
it. At `kappa > 0` Euclidean normals carry no time orientation, and the default
`sign(n_a . n_b)` jumps by `pi / sqrt(kappa)` where `n_a . n_b` crosses `0`.
So the reference configuration's branch is stored with `Psi_bar_b` and reused
for every later configuration (the `branch=` argument), which keeps
`Psi_b - Psi_bar_b` continuous; at `kappa <= 0` a configuration whose time
orientation disagrees with the reference raises `HingeDomainError`. At
`kappa > 0` the facet roles also come only from the hinge:
`rescaled_boundary_dihedral` requires `hinge=` there and treats a facet as
shared exactly when it contains the hinge.

## 4. Coupled effective action, stationary solutions, and matter shifts (Tier C)

Keeping all hinge edges and shared-tetrahedron edges fixed while varying all
`n` independent rim edge squares `s_rim = (s_{a_0 a_1}, ..., s_{a_{n-1} a_0})`,
`evaluate_hinge_backreaction_action` combines the rescaled Hartle-Sorkin
gravitational action with the dual-ring fermion and bosonic focusing effective
actions driven by the reconstructed deficit `epsilon(s_rim)` and derived spin
holonomy `U_spin(epsilon)`:

```text
S_eff(s_rim) = -g_scale * I_HS_rescaled(s_rim) / (8 pi G_C)
               + alpha_M * [ -ln|det D(U_spin, m)| + ln det F(U_spin, m, k_site) ],
```

where `F = Delta - K`, `K = diag(k_site H(N))`,
`k_site = lambda_eff A_h^{rescaled} epsilon / n`, and:

- in **controlled Carroll scaling** (`scaling_mode="carroll"`): `g_scale = 1`,
  `lambda_eff = lambda_C = lambda_foc sqrt(|kappa|)` fixed;
- in **naive unrescaled scaling** (`scaling_mode="naive"`):
  `g_scale = sqrt(|kappa|)`, `lambda_eff = lambda_C sqrt(|kappa|)` (both
  gravity and the focusing source vanish at `O(1/c)` as `kappa -> 0`).

By the 4D Schlafli identity (Euclidean, Lorentzian, and Carroll), all
`d(Psi_b)` variations cancel against `A_h d(epsilon)`, yielding the exact
analytic gradient used by the damped-Newton solver `solve_stationary_hinge_star`:

```text
dS_grav / ds_{rim,i} = -(g_scale / (8 pi G_C)) sum_{v in h} (Psi_{(v,a_i,a_{i+1})} - Psi_bar) (s_{v,a_i} + s_{v,a_{i+1}} - s_{rim,i}) / (16 A_{(v,a_i,a_{i+1})}),
depsilon / ds_{rim,i} = +1 / (2 r_i r_{i+1} sin theta_i).
```

The fast matter evaluator uses the exact discrete Fourier spectrum of the
twisted ring. Writing `theta_j = (2 pi j + epsilon/2)/n`, the Dirac modes
are `i(m +/- sin(theta_j))`, each twice, and the bosonic modes are
`m^2 + 4 sin^2(theta_j/2) - k_site`, each four times after relabeling the
opposite spin phase. The latter is the complex-boson convention giving
`+ln det F`, not the `+(1/2) ln det F` of a real scalar. The full evaluator
independently constructs both matrices. An active fermion determinant with
a zero or unresolved mode is rejected; an active boson requires a positive
normalized focusing operator. If `alpha_M=0`, neither matter logarithm enters
the action or gradient, even when a diagnostic matter operator is singular
or indefinite. A singular `F` has no determinant ratio (`graded_weight=None`).

The lowest twisted-ring eigenvalue must use the principal spin twist
`phi = (epsilon/2) mod 2 pi` in `[-pi, pi]`, so the focusing margin is
`m^2 + 4 sin^2(phi/(2n)) - k_site`. The source `k_site` still uses the
unwrapped geometric deficit. This distinction matters for large negative
deficits allowed by stars with at least five simplices.

The Hessian has a diagonal gravitational/deficit part plus a rank-one
matter part. Its derivative coefficients are evaluated by central differences
of the analytic gradients; the full Hessian has also been cross-checked by
independent differences of the reconstructed-matrix evaluator. The solver
only marks a configuration converged when the final full gradient norm is
within the requested tolerance.

**The rim edges are boundary edges.** The rim edge `(a_i, a_{i+1})` lies only
in `sigma_i`, and there only in the three boundary triangles `(v, a_i, a_{i+1})`,
`v in h`; it is in no interior triangle. So this is a mixed boundary-value
problem: the hinge and shared-tetrahedron edges are held fixed, and the free
variables are boundary data that enter gravity only through the Hartle-Sorkin
boundary term `A_b (Psi_b - Psi_bar_b)`. At the reference rim every
`Psi_b = Psi_bar_b`, so the gravitational gradient above vanishes identically
there: the reference configuration is a vacuum stationary point by
construction, and the vacuum deficit equals `boundary_reference_deficit` by
construction, not as a prediction of the dynamics. Only the matter terms move
the stationary point off the reference, so the shifts reported below measure
how matter competes with the stiffness of the Hartle-Sorkin action around the
reference boundary, not a bulk Regge equation of motion.

Key measured findings (`compare_vacuum_and_matter_hinge_star`, `mass = 1.2 > 1`
so the finite Dirac ring has no accidental zero-mode poles for any `n >= 3`):

- **Vacuum (`alpha_M = 0`) on flat boundary (`boundary_reference_deficit = 0`):**
  the stationary point is the reference flat star itself (`epsilon* = 0`,
  `delta s_rim* = 0`, `U_spin = I`), strictly stable with a positive-definite
  `n x n` Hessian across all `kappa in [-1, +1]`.
- **Coupled matter (`alpha_M > 0`, fermions + focusing bosons):**
  the focusing potential breaks `epsilon <-> -epsilon` symmetry and drives a
  strictly positive matter-induced deficit `epsilon* > 0`, asymmetric
  shortening of all `n` spacelike rim edges (`delta s_{rim,i}* > 0`), shifted
  interior hinge dihedrals and boundary triangle areas, nontrivial spin
  holonomy obstruction `|det(I - U_spin)| > 0`, and a reduced (still strictly
  positive, Morse index `0`) focusing admissibility margin with positive
  `CW(E, B)` Gaussian state (`tetrahedron_gaussian_state`).
- **Curved boundary (`boundary_reference_deficit = 0.25`, `n = 3`):**
  vacuum reproduces `epsilon* = 0.25` by construction (Newton takes no step);
  pure fermions (`include_boson=False`)
  **screen** curvature (`delta epsilon < 0`) because `S_F''(0) > 0`; full
  coupled fermions + focusing bosons **anti-screen / enhance** positive
  curvature (`delta epsilon > 0`).

## 5. Controlled `O(c^-2)` vs naive unrescaled Carroll contraction

`scan_carroll_backreaction_contraction` solves the coupled stationary equations
along `kappa = sign / c^2` (`sign = -1` Lorentzian, `sign = +1` Euclidean) and
compares against the intrinsic `kappa = 0` Carroll stationary solution:

- **Controlled Carroll limit (`G_C, lambda_C` fixed):** stationary deficit,
  rim-edge square vector, total effective action, and focusing admissibility margin
  exhibit `O(c^-2)` convergence (fitted log-log slopes near `-2`) for the tested families from
  **both** Lorentzian (`kappa < 0`) and Euclidean (`kappa > 0`) sides, approaching
  the same `kappa = 0` limit from opposite sides with matching leading `O(kappa)`
  linear coefficient.
- **Naive unrescaled limit (`G, lambda_foc` fixed):** gravitational stiffness
  vanishes as `O(1/c)` (`H_min ~ c^-1`). On `n = 3, 5` (where `S_F''(0) > 0`),
  the matter-induced deficit collapses to zero (`epsilon_naive* -> 0`) while
  the Hessian degenerates. On `n = 4` (where the 4-site Dirac ring has a
  finite-cycle flux preference `S_F''(0) < 0`), the naive solve leaves the
  controlled branch well before it leaves the causal domain. From the
  Lorentzian side it converges, with a positive Hessian, on a different
  stationary point: `epsilon* = 1.70` at `c = 2` and `3.27` at `c = 4`, against
  `0.93` and `0.94` on the controlled branch (Carroll limit `0.949`). From
  `c = 8` Newton drives a boundary facet out of the spacelike domain
  (`c = 32`: the edge-Gram inertia leaves `(1, 3, 0)`). The Euclidean side
  behaves the same way, with the edge-Gram inertia leaving `(0, 4, 0)` from
  `c = 8`. The controlled Carroll limit stays strictly stable and converges at
  `O(c^-2)` throughout.

  A naive solve that raises is recorded, not hidden. Its point has `NaN`
  fields and keeps the exception message in `failure_reason`. Its `status` is
  `unstable-naive-limit` only when the solve left the admissible domain
  (`HingeDomainError`: causal type, signature, time orientation, or a
  collapsing hinge angle), and `solver-error` for any other `ValueError`.
  A solve that returns without convergence is marked `not-converged`. Fits
  are not produced from failed/unconverged points or an unconverged Carroll
  reference (and an active bosonic sector must remain admissible). The rim
  residual compares the actual stationary squared edge lengths, not just
  displacements relative to different reference configurations.

## 6. Evidence boundaries and transfer notes

- **Tier A (`EvidenceTier.EXACT`):** three-geometry signed-length simplex
  reconstruction and shared-tetrahedron matching; derived deficit, `g_kappa`
  Poincare holonomy, continuous Dirac spin lift, and `H(N)` isometry across
  `kappa > 0, = 0, < 0`; intrinsic `kappa = 0` Carroll dihedrals, exact
  analytic 4D Carroll Schlafli identity, `ISO(3)` Carroll-shear invariance of
  the bare Carroll sum, degree-`+1` radical rescaling homogeneity, and `O(|kappa|)`
  convergence of `I_grav^{HS}(kappa) / sqrt(|kappa|)` to `I_Car^{HS}`.
- **Tier C (`EvidenceTier.MODEL`):** dual-ring matter placement, curvature-to-focusing
  source map `k_site = lambda_eff A_h^{rescaled} epsilon / n`, sign and weight
  of the coupled effective action, stationary backreaction shifts, and the
  contraction of those model stationary points. Nothing here derives a
  continuum gravitational or matter effective action or a spin-foam measure.

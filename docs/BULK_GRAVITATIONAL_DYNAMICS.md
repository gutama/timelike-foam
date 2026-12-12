# Bulk gravitational dynamics on finite 4D simplicial complexes

This note generalizes the fixed-boundary [1-to-5 benchmark](BULK_REGGE_ONE_TO_FIVE.md)
(PR #18) to coupled Regge + matter dynamics on general finite 4D simplicial
complexes in three geometries. Every number quoted below comes from
`examples/bulk_dynamics_ledger.json`, which
`examples/bulk_dynamics_benchmark.py --verify` regenerates and checks.

**Scope.** These are stationary points of a specified finite effective action
on fixed small complexes. They are not minima of a path integral, not a
continuum limit, and not derived from a spin-foam measure. The evidence tiers
are separated in [Evidence boundaries](#evidence-boundaries).

## Formulation

The metric is `g_kappa = diag(-kappa, -1, -1, -1)`:

| Geometry | `kappa` | Variables |
| --- | --- | --- |
| Euclidean | `> 0` | interior edge squares `s_e` |
| Lorentzian, mixed causal | `< 0` | interior edge squares `s_e` |
| Intrinsic clocked Carroll | `= 0` | interior clock squares `q_e` |

Outer boundary edges are fixed. Near the Carroll limit an all-spacelike complex
is written `s_e = s_e^(0) - kappa q_e`, and the solver can use the clock
variables `q_e` at any `kappa` (`use_carroll_q`). The coupled action is

```
S = S_G + w (S_F + S_B)
```

Here `S_G` is the Regge/Hartle–Sorkin action, `S_F = -log|det D|` is the graph
fermion term, `S_B = log det F` is the `H(N)` focusing-boson term, and `w` is the
matter weight.
For `w = 0`, neither matter determinant enters the action or its
admissibility conditions. Operator spectra remain available as diagnostics;
an indefinite focusing matrix or a singular Dirac operator does not reject
an otherwise admissible gravitational configuration.

## Incidence

`SimplicialFourComplex` (in `simplicial_complex.py`) validates a finite complex:

- every tetrahedron lies in one simplex (boundary) or two simplices (interior);
- the dual graph is connected;
- every interior hinge has a cyclic link.

The builders are:

- `one_to_five_complex`;
- `pachner_two_to_four_complex`;
- `nested_subdivision_complex` and `refinement_ladder`, which give `1-to-5`,
  `1-to-9` and `1-to-13` with shared outer vertices `0..4`.

Reference coordinates are flat:

- regular and asymmetric `1-to-5`;
- `euclidean_nested_coordinates`;
- `carroll_connected_coordinates`, whose facets stay spacelike for `kappa` in
  `[-1, 1]`;
- `mixed_causal_lorentzian_coordinates`.

`euclidean_nested_coordinates` places each subdivision vertex at barycentric
weights proportional to the number of final simplices in each child, so all
final simplices have comparable volume. The resulting interior edge-square
ranges (ledger section 5) are:

| Level | `min |s_e|` | `max |s_e|` |
| --- | --- | --- |
| `1-to-5` | 0.2809 | 0.3862 |
| `1-to-9` | 0.06273 | 0.4232 |
| `1-to-13` | 0.03683 | 0.4453 |

With uniform barycentric weights instead, one edge per subdivision was about
30 times shorter than the rest.

`vertex_displacement_jacobian` and `carroll_displacement_jacobian` are the exact
Jacobians of the flat family. Interior vertex displacements map to interior
edge squares (or, at `kappa = 0`, to clock and spatial shifts).

## Three-geometry Regge action and Carroll Schläfli cancellation

`evaluate_complex_regge` (in `bulk_geometry.py`) reconstructs every simplex from
its signed edge squares, with orthochronous branch tracking. It returns the
flat-subtracted Hartle–Sorkin action, the unsubtracted action and the exact
Schläfli gradient. The angle variations cancel, so the gradient is a sum of
deficits times area derivatives.

At `kappa = 0`, `evaluate_carroll_bulk_regge` evaluates the intrinsic Carroll
action `I_Car^(3)(q)`. On an all-spacelike complex with
`s = s^(0) - kappa q`:

- the leading `O(sqrt|kappa|)` Regge sum vanishes identically, by the 4D
  Carroll Schläfli identity;
- the first nonzero term is
  `I_HS(kappa) = kappa sqrt|kappa| I_Car^(3)(q) + O(|kappa|^{5/2})`.

The Carroll scalar action is integrated exactly from its Schläfli gradient.
For each simplex let `w_sigma` be its spatial affine relation (orthogonal to
the constant vector and all three spatial-coordinate columns), and
`V_sigma(q) = -sum_(a<b) w_a w_b q_ab`. In the fixed orientation branch
`V_sigma > 0`, every signed dihedral is proportional to `sqrt(V_sigma)`.
Along the radial segment from the reference `q0` to `q`, `V_sigma` is affine;
the mean dihedral is its value at `q0` multiplied by

```
r = sqrt(V_sigma(q) / V_sigma(q0))
integral_0^1 sqrt(1 + t*(r*r - 1)) dt = 2*(1 + r + r*r)/(3*(1 + r)).
```

This expression also holds at `r = 1` and approaches `2/3` as `r -> 0`.
Thus the flat-subtracted action and Schläfli gradient have the same analytic
primitive throughout the positive-volume domain. Regression tests approach
the first simplex collapse on both `2-to-4` and `1-to-5` from the admissible side.

On the Carroll `1-to-5` solution, the leading Carroll Schläfli residual is
1.998e-15 (ledger section 3).

The controlled scaling is `S_G = raw / (8 pi G kappa sqrt|kappa|)`. Its
gradients are:

- in `q`: `dS/dq = +g_s / sqrt|kappa|`;
- in `s`: `dS/ds = -g_s / (kappa sqrt|kappa|)`.

The naive (unscaled) `q` gradient is `-kappa g_s`.

At `kappa = 0`, the `3|V_int|` spatial displacement columns of the Carroll
Jacobian are exact symmetries of the whole action.

## Spin connection

`build_complex_spin_connection` (in `bulk_connection.py`) lifts one gauge along
a spanning tree of the dual graph. For `kappa < 0` it uses an SVD polar lift,
and it transports positive `H(N)` observer fiber metrics. It provides:

- hinge holonomies that do not commute;
- Carroll parabolic shear links.

Near flatness, holonomy commutators are second order in the deficits. The ratio
of the largest commutator to `eps^2` (with `eps` the largest deficit) is:

| Solution | Ratio |
| --- | --- |
| Regular Euclidean `1-to-5` | 0.9427 |
| Asymmetric Euclidean `1-to-5` | 0.9261 |
| Lorentzian `1-to-5` (pinned) | 1.107 |
| Lorentzian `2-to-4` | 1.013 |

## Matter discretizations

`bulk_matter.py` puts one four-component fiber on each dual site. There are two
fermion discretizations, `symmetric_hopping` and `simplicial_dirac`, plus
`H(N)` focusing bosons sourced by hinge curvature. `scaling_mode` is one of
`"unscaled"`, `"carroll"` (controlled) or `"naive"`.

## Solver

`solve_complex_bulk` (in `bulk_dynamics.py`) solves `dS/dx = 0` for every
interior variable by default, or a stated restricted set of equations when
coordinates are explicitly held. It uses a curvilinear chart:

```
x(y, u, z) = a + b Delta(y)^T M Delta(y) + L u + Q_perp z
```

The chart is exactly quadratic in `y`, so its second derivatives are analytic
constants. Its coordinates are:

- `y` moves the interior vertices along the flat family (in the Carroll gauge
  slice, only their clocks);
- `u` are the linear Carroll spatial shifts, which are held at zero;
- `Q_perp z` spans the bulk complement.

The steps are:

1. **Inner solve.** A damped Newton/Broyden iteration finds `z*(y)` from
   `Q_perp^T dS/dx = 0`.
2. **Outer solve.** A Broyden iteration with the full unsymmetric update and
   Levenberg–Marquardt damping drives `R(y) = J_y^T dS/dx` at `(y, z*(y))` to
   zero.
   - It starts from the Schur complement of a chart Hessian. Each trial `y`
     re-solves `z*(y)`, so the steps follow the curved valley.
   - The damping matters because, at a flat point, the flat family is lifted
     only at O(curvature). The reduced Jacobian therefore has near-null
     directions, and an undamped step amplifies finite-difference noise along
     them.
3. **Chart Hessian.** The gravity part is a centered difference of the exact
   Schläfli gradient pulled back to the chart. The matter part is a second
   difference of the scalar matter action. The interior-edge Hessian is
   recovered as `T^{-T} (H_w - curvature(g)) T^{-1}`. This keeps the soft
   displacement block accurate; differencing in edge variables loses it to
   cancellation.
4. **Finite-difference steps and clock-sector conditioning.** Matter gradients
   are central differences.
   - In `s`, they are second order, with steps relative to each `|s_e|`.
   - In `q`, `evaluate_complex_regge(..., is_carroll_q=True)` factors each
     simplex Gram matrix `G = -E_sp E_sp^T - kappa Q` directly in the spatial
     QR basis of `reference_coords` (canceling the common factor `kappa`
     analytically from the clock-height and clock-tilt blocks and using a
     cancellation-free 3×3 delta-Cholesky update anchored to `reference_coords`),
     while `SpacetimeFourSimplex.from_coordinates` derives facet normals at
     `kappa != 0` directly from the facet 3-blade so `sqrt(|kappa|)` scaling
     never mixes across SVD components. At `kappa = 0` it keeps the SVD
     conormal, so the intrinsic Carroll path is unchanged: the blade there let
     ulp-level jitter along the exact spatial gauge shifts reach the matter
     action, and the solver's second differences amplified it into a roughly
     threefold larger gauge-null Hessian residual. Combined with the sixth-order central stencil
     `(45 Δ_h - 9 Δ_2h + Δ_3h)/(60 h)` at `h = 0.04 median(|q_ref|)`, this
     eliminates the `O(c^2)` clock-reconstruction round-off that previously
     corrupted small-`|kappa|` matter gradients; both scaling modes use the
     same rule.
   - The factorization keeps the reference 4-volume sign and clock direction
     by construction. It needs a positive clock height `u_perp^T Q u_perp` and
     a positive definite `I + kappa delta_sp`. Outside that branch,
     `kappa > 0` raises `BulkDomainError`. At `kappa < 0` the simplex is
     rebuilt from the formed edge squares, which brings the `O(c^2)` round-off
     back, so the guarantee above holds only on the factorized branch. Such
     simplices are listed in `BulkComplexGeometry.clock_fallback_simplices`.
     `ComplexBulkSolution.clock_fallback_evaluations` counts the geometry
     evaluations of a solve (stencil points included) that used one, and the
     ledger requires zero for every controlled contraction point. The
     geometry keeps the clock squares in `interior_clock_squares`, next to
     the formed `interior_edge_squares`.
   - `complex_effective_gradient` and `complex_vacuum_hessian` take
     `is_carroll_q=True` for the same reconstruction, differentiating with
     respect to `q`. On `1-to-5` at `c = 32` the clock-variable gradient
     matches a sixth-order reference to about `3e-9` at the default step,
     while differencing formed edge squares is off by up to `5e-5`.
5. **Certification.**
   - The gradient is evaluated at steps `h` and `h/2`.
   - `slice_gradient_norm` is the larger of the two, projected on the solved
     coordinates.
   - `held_gradient_norm` is the force along held coordinates.
   - A solve is certified at `max(1e-8, 10 tol)`. `converged` certifies the
     requested solved subspace; `fully_converged` requires both full gradient
     norms to pass as well. `stationarity` distinguishes `full`, `constrained`,
     and `not-converged`.
6. **Modes.**
   - `gauge_slice` holds the Carroll spatial shifts (the default and required
     mode with interior vertices at `kappa = 0`). At finite `kappa` it is an
     explicit constraint, not an established gauge symmetry of the full action.
     Clock-variable solves default to the unrestricted equations there.
   - `pin_interior_vertices` keeps the vertices at their reference positions,
     solves only the bulk equations, and reports the displacement force as
     `held_gradient_norm`.

`analyze_lifted_modes` splits the interior-edge Hessian into:

- the displacement span (the Jacobian at the solution's base coordinates);
- its orthogonal bulk complement.

It reports the Morse inertia (zero tolerance `1e-9 max(1, max |lambda|)`
unless one is given), the lifted displacement eigenvalues, the bulk
eigenvalues and the displacement/bulk mixing norm.

## Results

### 1. Euclidean `1-to-5`

Matter weight 0.01 and `kappa = 1`.

**PR #18 match.** On the regular `1-to-5`, the largest differences from PR #18's
`solve_regular_bulk` are:

| Quantity | Difference |
| --- | --- |
| Variables | 1.954e-14 |
| Deficits | 8.349e-13 |
| Fermion action | 0 |
| Boson action | 2.558e-13 |
| Gradient | 3.991e-11 |
| Total action | 9.381e-15 |

All are well inside the 1e-7 acceptance threshold.

| | Regular | Asymmetric |
| --- | --- | --- |
| certified gradient | 3.681e-11 | 4.685e-10 |
| Morse inertia | (1, 0, 4) | (1, 0, 4) |
| lifted displacement eigenvalues | 5.0054e-05 to 5.0063e-05 | 4.807e-05, 5.135e-05, 6.069e-05, 1.243e-04 |
| bulk eigenvalue | -445.1 | -582.9 |
| mixing norm | 5.224e-06 | 3.461e-02 |
| max deficit | 2.596e-03 | 2.720e-03 |
| holonomy commutator | 6.353e-06 | 6.852e-06 |
| focusing margin | 9.0005 | 9.0004 |

Asymmetric boundary data break the S5 symmetry:

- the lifted spectrum splits;
- the displacement/bulk mixing becomes nonzero;
- the interior vertex moves by (-0.0408, -0.0374, -0.0243, -0.0241) along the
  flat family.

The lifted stiffness is real but small. At flatness, Euclidean matter is
stationary along the flat family; the lift comes from the curvature the matter
itself induces.

### 2. Lorentzian mixed causal (`kappa = -1`)

| | `1-to-5`, vertex pinned | `2-to-4` |
| --- | --- | --- |
| bulk / slice gradient | 3.427e-11 | 7.476e-12 (certified: 4.955e-12) |
| held displacement force | 0.115 | — |
| hinge causal types | 6 spacelike, 4 timelike | 4 timelike |
| max deficit (spacelike / timelike) | 4.813e-04 / 4.522e-04 | — / 1.481e-04 |
| holonomy commutator | 2.565e-07 | 2.224e-08 |
| focusing margin | 8.163 | 7.438 |
| Morse inertia | (0, 0, 5) | (1, 0, 0) |
| lifted spectrum | displacement 0.00431 to 0.0553; bulk 28.43 | bulk -12.49 |

**Mixed-causal `1-to-5`.** Both elliptic (timelike-hinge) and hyperbolic
(spacelike-hinge) deficits occur, and the holonomies do not commute.

The free-vertex solve does not certify, so the vertex is pinned. The pinned
reduced action falls along the steepest-descent ray of the interior vertex:

| `t` | Change in action | Held force |
| --- | --- | --- |
| 0.05 | -0.004831 | 0.08104 |
| 0.1 | -0.0083 | 0.05927 |
| 0.2 | -0.01276 | 0.03282 |

The pinned bulk solve no longer certifies at `t = 0.3`. Whether a free
stationary point exists is open.

**Mixed-causal `2-to-4`.** All four hinges are timelike for these coordinates.
It has no interior vertex, so it certifies fully.

### 3. Carroll `kappa = 0` and the two-sided contraction

**Intrinsic Carroll `1-to-5`.** The gauge-slice solve certifies full stationarity
at 9.293e-11, and the force along the held spatial shifts is 1.189e-10. The Morse inertia is
(1, 3, 1):

- three exact spatial zero modes (largest numerical magnitude 3.51e-10;
  raw Hessian gauge residual 9.77e-9 against the 1.93e-7 Morse bound,
  independent action probe defect 1.25e-17);
- one lifted clock mode (displacement-block eigenvalue -0.4336);
- one bulk mode at 193.0.

**Contraction scans.** Each point solves at `kappa = ±1/c^2` in clock variables
(clock scale 0.25). Both controlled and naive scalings start from the same
fully certified intrinsic Carroll reference and use the same budget of 12
outer iterations, with an identical tolerance of `2e-8` for certification.
An uncertified reference aborts the scan. The `2-to-4` solves are unrestricted;
the `1-to-5` scan explicitly constrains the Carroll spatial shifts at finite
`kappa`. A separate unrestricted continuation attempt at `c = 2, 4` uses
eight outer iterations for each scaling. No constrained result is called a
full stationary solution.

The ledger distinguishes `converged` (full), `constrained-converged`,
`not-converged`, `domain-failure`, and `solver-error`. Uncertified points have
NaN contraction residuals and are never fitted. The full and held residuals
are preserved even when the projected equations certify. Slopes require all
three last-speed samples (both samples in a two-speed scan) to be certified
and strictly positive, or the fit is undefined; constrained slopes apply
only to the restricted equations.

| Slope (controlled) | `2-to-4` full, tail fit `c = 8, 16, 32` | `1-to-5` constrained, tail fit `c = 4, 8, 16` |
| --- | --- | --- |
| Euclidean variables | -2.000 | -2.000 |
| Euclidean deficits | -2.000 | -2.000 |
| Euclidean action | -2.015 | -2.000 |
| Euclidean focusing | -2.000 | -2.000 |
| Lorentzian variables | -2.006 | -2.036 |
| Lorentzian deficits | -2.007 | -2.027 |
| Lorentzian action | -2.002 | -2.003 |
| Lorentzian focusing | -2.002 | -2.003 |

Every point is solved at all five (four) speeds; the slope is the
least-squares fit to the last three. The Euclidean `2-to-4` action residual
at `c = 32` is 9.1e-10, about sixteen round-off units of the Regge sum (see
Numerical error controls), so that slope varies between BLAS kernels: it
ranged from -1.969 to -2.021 across four replays.

The focusing residual is `|ln|det F(c)| - ln|det F_0||`. The determinant is
invariant under the local `Spin(4)` / `Spin^+(1,3)` gauge transformations,
because each simplex's boost has unit determinant. The raw eigenvalues of `F`
are not: they transform by congruence under those boosts. On the Lorentzian
side their minimum depends on each simplex's reconstruction frame, and it
contracts only as `O(1/c)` (fitted slopes -1.006 and -1.045). A change of
reconstruction frame alone moved that minimum residual at `c = 2` from 0.360
to 0.169 (`1-to-5`) and from 0.289 to 0.366 (`2-to-4`), while the variable,
deficit and action residuals agreed to about 1e-7. The normalized spectrum
(`normalized_focusing_eigenvalues`) solves `F v = lambda Delta v` with the
covariant Laplacian `Delta` of the same configuration. It is frame invariant,
because `F` and `Delta` transform by the same congruence. On the Lorentzian
`2-to-4` solution at `c = 32`, a local spin boost of rapidity 0.7 at one
simplex moves the raw minimum from 8.982 to 5.618 but changes the normalized
spectrum by only 9e-16. Its Lorentzian deviation from the reference is tiny
(1e-7 to 6e-6) but irregular in `c`, with fitted slopes -0.80 and -0.51. The
log-determinant residual contracts as `O(1/c^2)` on both sides and on both
complexes.

All ten controlled `2-to-4` points certify full stationarity (largest full
gradient 3.73e-10). All eight controlled `1-to-5` points certify only the
constrained equations: their full gradients range from 1.09e-7 to 1.17e-5,
above the 2e-8 threshold. None of the four controlled unrestricted attempts
at `c = 2, 4` certifies; the full gradients range from 1.95e-6 to 3.96e-4.
No unrestricted slopes are fitted.

| Naive scaling | `2-to-4` full | `1-to-5` constrained |
| --- | --- | --- |
| Euclidean | only `c = 2` certifies (variable residual 0.01031) | none certifies |
| Lorentzian | `c = 2, 4` certify (variable residuals 0.005877 and 0.02635) | only `c = 2` certifies the slice (variable residual 0.005995) |

All other points in these scans, and all unrestricted naive attempts, have
status `not-converged`. Numerical nonconvergence under the matched budget is
not a proof of physical instability or of nonexistence of a root.

### 4. Discretization comparison

| | Euclidean asymmetric `1-to-5` | Lorentzian `2-to-4` | Lorentzian `1-to-5` (pinned) |
| --- | --- | --- | --- |
| both certified | yes | yes | yes |
| variable difference | 1.413e-03 | 1.184e-09 | 1.903e-08 |
| max deficit difference | 1.992e-05 | 7.182e-10 | 3.678e-08 |
| action difference | 5.100e-03 | 1.868e-04 | 1.855e-03 |
| fermion action difference | 0.5100 | 0.01868 | 0.1855 |
| lifted eigenvalue difference | 5.033e-05 | 0 | 3.912e-06 |

The two discretizations give different fermion actions everywhere. The
geometry moves appreciably only where the flat family is free, that is,
Euclidean with a free interior vertex.

### 5. Refinement ladder

Euclidean, matter weight 0.005, interior vertices pinned; the `2-to-4` control
uses Carroll-connected coordinates with clock scale 0.25.

| Level | Simplices | Bulk count | Displacement rank | Bulk gradient | Held force | Bulk eigenvalues | Max deficit |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `1-to-5` | 5 | 1 | 4 | 7.180e-11 | 1.716e-06 | -674.8 | 1.868e-03 |
| `1-to-9` | 9 | 2 | 8 | 1.357e-10 | 6.443e-06 | -1588, -1163 | 2.860e-03 |
| `1-to-13` | 13 | 3 | 12 | 6.194e-10 | 1.644e-05 | -2056, -1544, -1378 | 4.199e-03 |
| `2-to-4` control | 4 | 1 | 0 | 2.243e-09 (certified) | — | 13.77 | 9.273e-04 |

The focusing margin is 9.0 on every nested level and 8.998 on the control.

**Why the vertices are pinned.** The free-vertex `1-to-9` solve does not
certify. Along the steepest-descent ray of the interior vertices, the pinned
reduced action decreases monotonically while a simplex collapses:

| `t` | Change in action | `min |s_e|` |
| --- | --- | --- |
| 0.02 | -1.082e-07 | 0.05073 |
| 0.05 | -2.174e-07 | 0.03534 |
| 0.1 | -3.231e-07 | 0.01664 |

At `t = 0.2` (`min |s_e|` = 0.005331) a simplex reverses orientation. The free
solver's own trajectory drifts the same way. No free stationary point exists
along these paths; elsewhere the question is open.

## Audit of the Checkpoint 2 draft

The drafted `bulk_dynamics.py` was audited against the handoff and replaced
where it failed:

- **Full-space Newton.** A joint Newton step in `(y, z)` stalls against the
  valley walls. It is replaced by the curvilinear Schur complement with the
  full unsymmetric Broyden update, as the handoff prescribes, plus
  Levenberg–Marquardt damping for the near-null flat directions.
- **Interior-edge Hessian.** A finite-difference Hessian in interior-edge
  variables loses the soft displacement block to cancellation. It is replaced
  by the chart Hessian.
- **Carroll `2-to-4`.** It used a `q` chart with a zero clock offset. It now
  uses the clock chart whenever `kappa = 0`.
- **Short-edge conditioning.** The nested ladder coordinates now balance
  simplex volumes, and the edge-square steps are relative to each `|s_e|`.
- **Lorentzian `1-to-5`.** The mixed-causal free-vertex problem and the nested
  Euclidean free-vertex problems have no certified stationary point (see
  above). `pin_interior_vertices` solves their bulk equations and reports the
  held force.
- **Lorentzian ladder.** On Carroll-connected coordinates, the pinned
  Lorentzian ladder does not certify, so `run_refinement_ladder` rejects
  `kappa <= 0`.
- **Contraction fits.** Uncertified points carry NaN contraction residuals and
  a failure status; slopes never use them. Finite-kappa `1-to-5` constrained
  fits are distinguished from unrestricted attempts, and never certify a
  full stationary branch by themselves.

## Evidence boundaries

- **Tier A (exact finite identities):**
  - complex incidence and the displacement Jacobians;
  - signed reconstruction and the Regge/Schläfli gradient in all three
    geometries;
  - the Carroll Schläfli cancellation and the `O(c^-2)` Regge contraction;
  - spin-connection holonomy identities and gauge covariance.
- **Tier C (model):**
  - the matter couplings and both discretizations;
  - stationary roots and their certification;
  - lifted spectra;
  - the dynamical contraction;
  - the refinement ladder.
- **Open:**
  - free-vertex stationary points on the mixed-causal Lorentzian `1-to-5`,
    the finite-kappa `1-to-5` contraction family, and the nested Euclidean levels;
  - the Lorentzian refinement ladder;
  - boundary response;
  - the spin-foam measure;
  - continuum and coarse-graining limits;
  - global existence and stability;
  - curvature outside the near-flat patch.

## Reproduce

```sh
OPENBLAS_NUM_THREADS=1 python -m unittest tests.test_bulk_dynamics -v
OPENBLAS_NUM_THREADS=1 python examples/bulk_dynamics_benchmark.py --verify
OPENBLAS_NUM_THREADS=1 python examples/bulk_dynamics_benchmark.py --write   # refresh the ledger
```

Both runs take several minutes. The ledger records slice, held and certified
gradients separately. Values of uncertified solves are stored under
`unverified_` keys; the verifier validates their status, shape and nonnegative
norms but does not require numerical reproduction of an uncertified path.
`--sections` checks that every explicitly requested section is present in
both the reference and the generated result. A release/merge verification
must run the full replay without `--sections`.

### Numerical error controls for verification

Previously, clock-sector solves formed `s = s^(0) - kappa q` before calling
`from_edge_squares`, creating an `O(1/|kappa|)` edge-Gram condition number
(`~1.8e6` on `1-to-5` at `c=16`) that amplified BLAS/SIMD round-off in
`hinge_deficits` into `~5e-9` boson-gradient noise and up to `~0.06` slope
drift across backends. Factoring `G = -E_sp E_sp^T - kappa Q` directly in the
spatial QR basis (`is_carroll_q=True`) with trivector-derived facet normals
removes that cancellation at the source. On the independent 25% step reduction
(`0.04` to `0.03` times the reference median) on the constrained Euclidean
1-to-5 tail `c=4,8,16`, the variable slopes are now -1.999909 and -1.999900
(difference `9.2e-6`, largest relative variable-residual change `0.0013%` at
`c=16`), and varying `OPENBLAS_CORETYPE` across `Prescott`, `Sandybridge`, and
`Haswell` shifts the slope by at most `3.0e-6` (`0.0004%` in `var_residual`).
The unit suite enforces `< 5e-3` slope difference and `rtol=1e-3` on that step
check. This is a finite numerical sensitivity check, not a formal round-off
bound for arbitrary complexes.

The verifier tolerances are sized from replays of the Carroll section under
the OpenBLAS `Prescott`, `Sandybridge` and `Haswell` kernels and this
machine's default AVX-512 kernel:

- Positive contraction residuals compare with 0.1% relative tolerance
  (absolute 1e-12). Outside the action residuals the largest relative spread
  is 1.6e-5 (constrained `1-to-5` variables at `c = 16`).
- Full and held gradient norms of contraction points above the 2e-8
  certification threshold (the forces a constrained solve leaves) compare
  with the same 0.1%; their spread is 3.5e-6. The former 8% and 10%
  high-speed allowances are gone.
- Raw Regge-sum rounding enters the Carroll-normalized action as an absolute
  error of about one unit `eps_machine c^3/(8 pi G)` (5.79e-11 at `c = 32`).
  The largest cross-kernel spread at `c >= 16` is 1.5 units, so every action
  residual also allows four units. Only the Euclidean `2-to-4` action
  residual at `c = 32` is round-off limited: it varies by 7.5% across
  kernels, and its allowance is about a quarter of its value. Independent 8-
  and 16-point Gauss-Legendre integrals of the radial Schlaefli gradient
  agree with the local direct gravitational action within 1.08e-11; a CI
  regression requires agreement within one unit on each backend.
- A fitted slope is compared within the deviation that its tail residuals'
  allowances imply, `sum_i |w_i| |ln(1 - a_i / r_i)|` for least-squares
  weights `w_i`. That is about 1.5e-3 for most slopes, up to 3e-3 for the
  other action slopes, and 0.21 for the round-off-limited Euclidean `2-to-4` action slope,
  whose cross-kernel spread (0.052) exceeded the former flat 0.05. Every
  required slope must still lie within 0.15 of -2.

The worst cross-kernel pair uses a third of any allowance. None of this
changes the solver or permits deletion of a positive residual. The
stationarity threshold remains 2e-8, enforced independently of these
comparison allowances. A positive fitted residual cannot be replaced by zero
or a negative number.

The intrinsic Carroll spatial-displacement directions are exact symmetries
of the action. The ledger therefore retains raw Hessian eigenvalues and a
`gauge_null_check`: the Euclidean-orthonormalized spatial Jacobian has rank
three, `||H Q_g||_2` is checked against the existing Morse threshold
`1e-9 max(1,||H||_2)`, and independent ± displacements along each gauge
direction at two finite amplitudes check the invariance of the separate
gravitational, fermion, boson and total actions. The gauge action difference
must be at most `1e-12 max(1,|actions|)` and the centered directional second
difference at most the Morse threshold. Only after these checks do the
three exact-zero eigenvalues compare as a null cluster, while nonzero
eigenvalues and the discrete inertia still have to reproduce. Raw numerical
gauge scatter is not interpreted as additional physical modes.

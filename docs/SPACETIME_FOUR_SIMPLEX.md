# Spacetime four-simplices across three geometries in `Cl_kappa` and `CW(E, B)`

This note covers `spacetime_four_simplex.py` and the geometric-algebra / dihedral
upgrades to `LorentzianSimplex` in `reconstruction.py`. It brings the
four-simplex layer to full parity with `SpacetimeTetrahedron`
(`docs/SPACETIME_TETRAHEDRON.md`) and `coherent_intertwiners.py`
(`docs/COHERENT_INTERTWINERS.md`) across all three 4D geometries parameterized
by the causal curvature parameter `kappa in R` (kept distinct from any
quantization or hypercomplex scalar in the Clifford-Weyl manuscripts).

## Three 4D geometries and Clifford algebras

Fix the 4D metric `g_kappa = diag(-kappa, -1, -1, -1)` on coordinates
`x = (c_0, c_1, c_2, c_3)` and the 16-component bitmask geometric algebra
`Cl_kappa(4)` with generators `e_0^2 = -kappa`, `e_1^2 = e_2^2 = e_3^2 = -1`:

| Parameter `kappa` | 4D Geometry | Algebra | Edge-Gram inertia | Connected volume-preserving stabilizer `g_kappa^(4)` |
| --- | --- | --- | --- | --- |
| `kappa > 0` (`+1`) | Euclidean | `Cl(0, 4)` | `(0, 4, 0)` | `SO(4)` |
| `kappa = 0` | Carroll-type degenerate null | `Cl(0, 3, 1)` (+ 5D `Cl(1, 4)` Bargmann lift) | `(0, 3, 1)` | `ISO(3)` (`SO(3) |-x R^3`, excluding radical rescalings `c_0 -> alpha c_0`) |
| `kappa < 0` (`-1`) | Lorentzian (`+---`) | `Cl(1, 3)` | `(1, 3, 0)` | `SO^+(1, 3)` |

At `kappa = 0`, the degenerate metric `g_0 = diag(0, -1, -1, -1)` and
transformations `c_0 -> c_0 + v . x` (fixing spatial coordinates) represent a
**Carroll-type contraction**. The 6-generator `iso(3)` algebra describes the
volume-preserving connected subgroup of the degenerate-metric stabilizer, not
the full linear stabilizer allowing radical rescalings `c_0 -> alpha c_0`.

Ambient signature is always determined from the **exact sign of `kappa`**
(`four_simplex_causal_type_from_kappa(kappa, tolerance=0.0)`, matching
`classify_kappa` and `causal_type_from_kappa`). For any affinely independent
coordinate matrix, Sylvester's law of inertia fixes the exact edge-Gram
signature, and for `kappa != 0` normals, dihedrals, and Schlafli variations are
evaluated in the conditioned unit-signature rescaled frame
`hat_x = diag(sqrt(|kappa|), 1, 1, 1) x` so near-null `kappa` (e.g. `1e-13`)
keeps exact unit normals and exact dihedral angles.

At `kappa = -1`, `g_{-1} = diag(+1, -1, -1, -1)` matches the package's
Minkowski convention `MINKOWSKI_METRIC` identically, so
`SpacetimeFourSimplex.from_lorentzian_simplex` and `to_lorentzian_simplex`
provide an exact lossless bridge (rescaling `c_0 -> sqrt(|kappa|) c_0` for
arbitrary `kappa < 0`).

## All four simple-blade grades and flat-face FTGC identities

Every nondegenerate 4-simplex carries all four geometric blade grades inside
`Cl_kappa(4)`:

1. **10 edges** `e_{ij} = x_j - x_i` with signed squared lengths
   `s_{ij} = e_{ij}^T g_kappa e_{ij}` and edge-Gram matrix `G`.
2. **10 triangle hinges** `B_t = (1/2) (x_1 - x_0) ^ (x_2 - x_0)` (`FourSimplexTriangle`):
   simple (`<B_t B_t>_4 = 0`), metric area `sqrt(|<B_t ~B_t>_0|)`, and Bargmann
   `n_-`-stripped null area `bargmann_null_area` for null triangles. Triangle
   causal classification compares `<B_t ~B_t>_0` against the competing
   metric-weighted invariant scale `|B_sp|^2 + |kappa| |B_0|^2` (or
   `|B_sp|^2 + |B_0|^2` at `kappa = 0`), ensuring exact **scale invariance**
   under arbitrary coordinate rescalings `x -> lambda x`.
3. **5 oriented tetrahedral facets** `V_a = (-1)^a (1/6) (x_1 - x_0) ^ (x_2 - x_0) ^ (x_3 - x_0)`
   (`FourSimplexFacet`): simple 3-blades (`V_a ^ V_a = 0`), reversion pairing
   `<V_a ~V_a>_0`, metric 3-volume `sqrt(|<V_a ~V_a>_0|)`, Bargmann 3-volume,
   intrinsic triangle closure `sum_{t in a} B_t = 0`, and `GL(4)`-covariant
   unit outward affine conormal `outward_conormal` (`alpha_a(e_k) = 0`,
   `alpha_a(x_opp - x_0) < 0`).
4. **1 oriented 4-volume blade** `W = (1/24) e_{01} ^ e_{02} ^ e_{03} ^ e_{04}`
   with `metric_four_volume = sqrt(|kappa|) |vol_coord|` and metric-independent
   Bargmann volume `bargmann_four_volume = |vol_coord|`.

Because exterior products are metric-free, both flat-face Fundamental Theorem
of Geometric Calculus (FTGC) identities and boundary-of-boundary cancellation
hold to machine precision across **all three geometries, including null facets
and `kappa = 0`**:

```text
FTGC (f = 1, boundary closure):     sum_{a=0}^4 V_a = 0
FTGC (f = x, located 4-volume):     sum_{a=0}^4 (x_a + t) ^ V_a = 4 W   (for any shift t in R^4)
Boundary-of-boundary (partial^2=0): (-1)^a B_{a,t} + (-1)^b B_{b,t} = 0 (across all 10 shared triangles)
```

All three identities are also available directly on `LorentzianSimplex` via
`facet_trivector`, `facet_trivector_closure_residual`, `four_volume_blade`,
`ftgc_volume_residual`, `facet_incidence_signs`, and
`boundary_of_boundary_cancellation_residual`.

## Dihedral angles across all wedge types and exact 4D Schlafli identity

For each non-null facet `a` at `kappa != 0`, the unit covector-outward normal
`n_a` obeys `n_a^T g_kappa n_a = s_a in {+1, -1}` and
`n_a^T g_kappa (x_opp - x_0) < 0`. On each hinge `t` shared by facets `a` and
`b`, let `g_{ab} = n_a^T g_kappa n_b`:

- **Euclidean (`kappa > 0`, `s_a = s_b = -1`):** `kind = "elliptic"`, exterior
  normal angle `value = arccos(-g_{ab})`, interior dihedral angle
  `interior_angle = pi - value = arccos(+g_{ab})` (equal to `arccos(1/4)` on
  `regular_euclidean_four_simplex`).
- **Lorentzian (`kappa < 0`):**
  - two spacelike facets (`s_a = s_b = +1`, spacelike hinge): `kind = "hyperbolic"`,
    `value = arccosh(|g_{ab}|)`, `wedge_sign = sgn(g_{ab})`,
    `signed_schlafli_value = wedge_sign * value`;
  - two timelike facets (`s_a = s_b = -1`) sharing a **timelike** hinge:
    `kind = "elliptic"`, `value = arccos(-g_{ab})`,
    `interior_angle = pi - value`, `signed_schlafli_value = value`;
  - two timelike facets (`s_a = s_b = -1`) sharing a **spacelike** hinge: their
    normals span a `(1, 1)` Lorentzian plane (`|g_{ab}| > 1`), so
    `kind = "hyperbolic"`, `value = arccosh(|g_{ab}|)`,
    `wedge_sign = sgn(g_{ab})`, `signed_schlafli_value = wedge_sign * value`
    (fixing the earlier clipping bug in `LorentzianSimplex.dihedral_angle`);
  - one spacelike and one timelike facet (`s_a s_b = -1`, spacelike hinge):
    `kind = "mixed"`, `value = arcsinh(g_{ab})`, `signed_schlafli_value = value`;
  - any pair involving a null facet: `kind = "null"`, `value = nan`,
    `signed_schlafli_value = None` (without raising).
- **Carroll-type degenerate null (`kappa = 0`):**
  - a spacelike facet (`inertia (0, 3, 0)`) has `outward_normal = sgn(alpha_a(e_0)) e_0`,
    orienting the metric-radical generator `e_0` to the outward affine side of
    the facet hyperplane (`alpha_a(n_a) > 0`); because every Carroll shear
    `M_0(v)` fixes `e_0`, this radical-normal sign is strictly shear invariant;
  - a vertical null facet (`inertia (0, 2, 1)`) has purely spatial conormal
    `alpha_a = (0, alpha_sp)` and shear-invariant dual spatial normal
    `n_a = (0, -alpha_sp / ||alpha_sp||)`; two vertical null facets have
    `kind = "spatial-elliptic"`, while pairs involving a spacelike facet have
    `kind = "null"`.

For every non-null Euclidean or Lorentzian 4-simplex (`kappa != 0`), solving
the exact `4 x 4` normal-variation linear system in the conditioned
unit-signature frame `hat_x = S_kappa x` verifies the exact 4D Schlafli
identity across **all** Euclidean and Lorentzian wedge types simultaneously
(`relative_analytic_residual ~1e-16`):

```text
sum_{t in 10 hinges} A_t * d(signed_schlafli_value_t)
  = sum_{t in 10 hinges} A_t * dg_{ab} / sqrt(|g_{ab}^2 - s_a s_b|) = 0.
```

The central finite-difference cross-check requires **both** `+fd_step` and
`-fd_step` endpoints to remain nondegenerate and preserve every hinge's exact
causal branch (`kind`, `hinge_causal_type`, `wedge_sign`); if any endpoint
crosses a null facet or causal branch, `finite_difference_residual` is reported
as `None` with `finite_difference_status = "branch-crossed"` rather than a
partial sum.

`analytic_residual` and `finite_difference_residual` are absolute sums with
units of area, so they scale as length squared when the coordinates are
rescaled (from about `1e-34` at scale `1e-9` to about `1e2` at scale `1e9` for
the same simplex). `residual_scale = sum_t |A_t d(signed_angle_t)|` sets the
size of the cancelling terms, and `relative_analytic_residual` and
`relative_finite_difference_residual` divide by it; the relative analytic
residual stays at or below about `3e-16` over that whole range.

For the degenerate `kappa = 0` Carroll limit—where the non-constant parts of
the dihedrals at hinges with a spacelike facet scale as `O(sqrt(|kappa|))`,
while the dihedral between two vertical null facets stays finite—the intrinsic Carroll
dihedrals (`carroll_simplex_dihedrals`) and exact analytic 4D Carroll Schlafli
identity `sum_{t in 10} A_t^{Car} d(Theta_t^{Car}) = 0`
(`carroll_schlafli_variation`) are derived and verified in
`hinge_backreaction.py` (see `docs/HINGE_STAR_BACKREACTION.md`).

## Signed-length reconstruction, rotors, Wick duality, and `O(c^-2)` contraction

- **`SpacetimeFourSimplex.from_edge_squares`** reconstructs coordinates from ten
  signed edge squares across all three 4D inertias according to the **exact sign
  of `kappa`**: `(0, 4, 0)` for `kappa > 0`, `(1, 3, 0)` for `kappa < 0`, and
  `(0, 3, 1)` for `kappa = 0` (with optional `null_time_coordinates` along
  `ker(g_0)`). When `kappa != 0` yields an eigenvalue below
  `tolerance * max|eig|`, reconstruction raises `ValueError` explicitly rather
  than silently switching regime. Edge squares lose precision quadratically
  relative to coordinates, so `from_coordinates` can represent simplices that
  ten edge squares cannot pin down (for example the fixed-coordinate
  `reference_spacetime_four_simplex(kappa)` at `|kappa| <= 1e-11`).
  `SpacetimeFourSimplex.edge_gram_resolution`, the scale-invariant ratio of the
  smallest required to the largest edge-Gram eigenvalue magnitude, states the
  contract: a simplex round-trips through `from_edge_squares(..., tolerance=t)`
  exactly when its resolution exceeds `t`, and the error message reports it.
- **`apply_rotor(plane, angle)`** acts in all six 4D planes
  `01, 02, 03, 12, 13, 23` via `kappa_plane_matrix`, preserving all ten edge
  squares, 4-volumes, FTGC identities, and Carroll radical-normal orientations
  across all three geometries.
- **`wick_partner()`** pairs `kappa <-> -kappa` on the same coordinates,
  verifying exact edge, triangle-bivector, and facet-trivector Wick sum
  identities with `kappa = 0` as the exact fixed point.
- **`scan_four_simplex_contraction(sign=+/-1)`** contracts `kappa = sign / c^2 -> 0`
  and confirms `O(c^-2)` (log-log slope `-2.0`) convergence for 4D rotors,
  triangle bivectors, and facet 3-blades.

## Five-facet boundary extraction and coherent intertwiners

`SpacetimeFourSimplex.boundary_tetrahedra()` (and
`LorentzianSimplex.to_spacetime_tetrahedra()`) extracts all five tetrahedral
facets as local `SpacetimeTetrahedron` instances ordered opposite
`labels[0..4]` across every causal regime, including null facets in
`null_facet_lorentzian_four_simplex()` and `galilean_mixed_facet_four_simplex()`.
Multiplying facet `a`'s local face bivectors by its explicit parent incidence
sign `facet_incidence_signs[a] = (-1)^a` restores exact `partial^2 = 0`
cancellation across all ten shared triangles.

`four_simplex_coherent_boundary(simplex, ...)` assigns quantum labels
**globally to the ten canonical simplex triangles** (via `triangle_spins` /
`triangle_k_labels` or a uniform scalar/4-tuple; non-uniform 4-tuples are
rejected to prevent conflicting spins across shared triangles), derives each
tetrahedron's local face ordering from that global map, checks all ten shared
area, area-squared, and quantum-label matches plus `partial^2 = 0`, and reports
exact finite CW harmonic closure (`cw_harmonic_evidence`) separately from
unitary completeness (`unitary_complete`, `available_unitary_facets`,
`unavailable_unitary_facets`).

## 4D `CW(E, B)` algebras and `K_5` matter / reflection-positivity probes

- **`FourSimplexCWAlgebra.create(kappa, include_bargmann_partner=...)`** builds
  the 6-generator 4D symmetry algebra `g_kappa^(4)` (`so(4)` / `so(1,3)` /
  volume-preserving connected `iso(3)`) simultaneously in bosonic Weyl phase
  space (4 modes) and fermionic Clifford vectors (`u_0..u_3`, or the 5D
  `Cl(1,4)` Bargmann Witt lift `(n_+, n_-, u_1, u_2, u_3)` with stabilized
  normal `N^2 = kappa`):

  ```text
  [J_a, J_b] = i eps_{abc} J_c,   [J_a, K_b] = i eps_{abc} K_c,   [K_a, K_b] = i kappa eps_{abc} J_c
  ```

  Both quadratic Casimirs `C_1 = kappa J^2 + K^2` and `C_2 = J . K` commute with
  all six generators; orbital Weyl `C_2 = 0` identically while the spin-orbit
  total `C_2 != 0`.
- **`FourSimplexFiveFacetCW.create(kappa)`** builds the 20-mode (5 facets x 4
  axes) Weyl boundary closure algebra verifying inter-facet commutativity and
  exact `g_kappa^(4)` closure of the summed generators.
- **`four_simplex_matter_probe(simplex)`** (Tier C model) attaches a `K_5` Dirac
  + `H(N)`-metric focusing probe driven by an elliptic (`kappa > 0`), parabolic
  (`kappa = 0`), or hyperbolic (`kappa < 0`) `Cl(1,3)` holonomy, verifying the
  exact `Spin^+(1,3) -> SO^+(1,3)` vector lift and `CW(E, B)` Gaussian
  positivity. At `mass = 0` (where flat `K_5` has a Dirac zero mode),
  `graph_determinant_ratio` is `None` rather than raising `ZeroDivisionError`,
  while `flat_min_singular_value`, `curved_min_singular_value`, and
  `laplacian_min_eigenvalue` report massless zero-mode lifting cleanly
  (and `focusing` / `gaussian_state` are `None` whenever the massless Laplacian
  or focusing operator is singular, such as for parabolic holonomy).
- **`four_simplex_bipartite_reflection(...)`** (Tier A) checks graded
  reflection positivity and Lieb's `pi`-flux rule on a 4-cycle inside the `K_5`
  1-skeleton.

## Evidence tiers

- **Tier A (`EvidenceTier.EXACT`):** 16-component `Cl_kappa(4)` simple-blade
  algebra across all four grades, flat-face FTGC identities (`f = 1` and
  `f = x`, including null facets), `partial^2 = 0` parent-signed boundary
  cancellation, exact analytic 4D Euclidean & Lorentzian Schlafli identity,
  scale-invariant causal classification, signed-length reconstruction across all
  three inertias, 6-plane rotors, Wick duality, `O(c^-2)` contraction, boundary
  edge-square and area-squared transfer, exact finite-dimensional `CW(E, B)`
  harmonic boundary closure (`cw_harmonic_evidence`), 4D `CW(E, B)`
  `g_kappa^(4)` (with 5D Bargmann lift) and 5-facet closure algebras, `K_5`
  4-cycle reflection positivity, and all-Euclidean / rigid-null `SU(2)`+`ISO(2)`
  complete exact unitary boundaries.
- **Tier B (`EvidenceTier.TRUNCATED`):** five-facet unitary coherent boundary
  bundles **only when all five boundary facets have resolved unitary
  intertwiners** (`unitary_complete=True`) and at least one is a controlled
  truncation (e.g., `mixed_causal_reference_simplex()`, combining four `SU(2)`
  spacelike facets with one spacelike-faced `SU(1,1)` discrete-series timelike
  facet).
- **Tier Open (`EvidenceTier.OPEN`):** five-facet coherent boundaries whenever
  any boundary facet lacks a resolved unitary intertwiner
  (`unitary_complete=False`, e.g. timelike facets containing timelike or null
  faces where continuous-series `C_s^epsilon` or null-face unitary coherent
  packets are not yet implemented, as on `reference_spacetime_four_simplex(-1.0)`
  and `null_facet_lorentzian_four_simplex()`). Exact finite `CW(E, B)` harmonic
  closure (`cw_harmonic_evidence = EvidenceTier.EXACT`) is preserved separately.
- **Tier C (`EvidenceTier.MODEL`):** `K_5` graph Dirac determinant, boson
  focusing operator, and `CW(E, B)` Gaussian-state bridge with a chosen active
  holonomy link and focusing coupling.

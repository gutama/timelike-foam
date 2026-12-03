# Spacetime four-simplices across three geometries in `Cl_kappa` and `CW(E, B)`

This note covers `spacetime_four_simplex.py` and the geometric-algebra / dihedral
upgrades to `LorentzianSimplex` in `reconstruction.py`. It brings the
four-simplex layer to full parity with `SpacetimeTetrahedron`
(`docs/SPACETIME_TETRAHEDRON.md`) and `coherent_intertwiners.py`
(`docs/COHERENT_INTERTWINERS.md`) across all three 4D geometries parameterized
by curvature `kappa in R`.

## Three 4D geometries and Clifford algebras

Fix the 4D metric `g_kappa = diag(-kappa, -1, -1, -1)` on coordinates
`x = (c_0, c_1, c_2, c_3)` and the 16-component bitmask geometric algebra
`Cl_kappa(4)` with generators `e_0^2 = -kappa`, `e_1^2 = e_2^2 = e_3^2 = -1`:

| Parameter `kappa` | 4D Geometry | Algebra | Edge-Gram inertia | Symmetry `g_kappa^(4)` |
| --- | --- | --- | --- | --- |
| `kappa > 0` (`+1`) | Euclidean | `Cl(0, 4)` | `(0, 4, 0)` | `SO(4)` |
| `kappa = 0` | Galilean / Carrollian null | `Cl(0, 3, 1)` (+ 5D `Cl(1, 4)` Bargmann lift) | `(0, 3, 1)` | `ISO(3)` |
| `kappa < 0` (`-1`) | Lorentzian (`+---`) | `Cl(1, 3)` | `(1, 3, 0)` | `SO^+(1, 3)` |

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
   `n_-`-stripped null area `bargmann_null_area` for null triangles.
3. **5 oriented tetrahedral facets** `V_a = (-1)^a (1/6) (x_1 - x_0) ^ (x_2 - x_0) ^ (x_3 - x_0)`
   (`FourSimplexFacet`): simple 3-blades (`V_a ^ V_a = 0`), reversion pairing
   `<V_a ~V_a>_0`, metric 3-volume `sqrt(|<V_a ~V_a>_0|)`, Bargmann 3-volume,
   and intrinsic triangle closure `sum_{t in a} B_t = 0`.
4. **1 oriented 4-volume blade** `W = (1/24) e_{01} ^ e_{02} ^ e_{03} ^ e_{04}`
   with `metric_four_volume = sqrt(|<W ~W>_0|) = sqrt(|kappa|) |vol_coord|` and
   metric-independent Bargmann volume `bargmann_four_volume = |vol_coord|`.

Because exterior products are metric-free, both flat-face Fundamental Theorem
of Geometric Calculus (FTGC) identities hold to machine precision across **all
three geometries, including null facets and `kappa = 0`**:

```text
FTGC (f = 1, boundary closure):     sum_{a=0}^4 V_a = 0
FTGC (f = x, located 4-volume):     sum_{a=0}^4 (x_a + t) ^ V_a = 4 W   (for any shift t in R^4)
```

Both identities are also available directly on `LorentzianSimplex` via
`facet_trivector`, `facet_trivector_closure_residual`, `four_volume_blade`, and
`ftgc_volume_residual`.

## Dihedral angles across all wedge types and exact 4D Schlafli identity

For each non-null facet `a`, the unit covector-outward normal `n_a` obeys
`n_a^T g_kappa n_a = s_a in {+1, -1}` and `n_a^T g_kappa (x_opp - x_bar_a) < 0`.
On each hinge `t` shared by facets `a` and `b`, let `g_{ab} = n_a^T g_kappa n_b`:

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
- **Galilean/Carrollian (`kappa = 0`):** two vertical null facets (`inertia (0, 2, 1)`)
  have well-defined spatial normals and `kind = "spatial-elliptic"`, while pairs
  involving a constant-time spacelike facet have `kind = "null"`.

For every non-null Euclidean or Lorentzian 4-simplex (`kappa != 0`), differentiating
the normal constraints gives the exact `4 x 4` linear system
`(E_a g_kappa) dn_a = -(dE_a g_kappa) n_a`, `n_a^T g_kappa dn_a = 0`. Across
**all** Euclidean and Lorentzian wedge types simultaneously,
`SpacetimeFourSimplex.schlafli_variation` verifies the exact 4D Schlafli
identity to machine precision (`~1e-16`), cross-checked by central finite
differences (`~1e-10`):

```text
sum_{t in 10 hinges} A_t * d(signed_schlafli_value_t)
  = sum_{t in 10 hinges} A_t * dg_{ab} / sqrt(|g_{ab}^2 - s_a s_b|) = 0.
```

## Signed-length reconstruction, rotors, Wick duality, and `O(c^-2)` contraction

- **`SpacetimeFourSimplex.from_edge_squares`** reconstructs coordinates from ten
  signed edge squares across all three 4D inertias: `(0, 4, 0)` for `kappa > 0`,
  `(1, 3, 0)` for `kappa < 0`, and `(0, 3, 1)` for `kappa = 0` (with optional
  `null_time_coordinates` along `ker(g_0)`).
- **`apply_rotor(plane, angle)`** acts in all six 4D planes
  `01, 02, 03, 12, 13, 23` via `kappa_plane_matrix`, preserving all ten edge
  squares, 4-volumes, and FTGC identities across all three geometries.
- **`wick_partner()`** pairs `kappa <-> -kappa` on the same coordinates,
  verifying exact edge, triangle-bivector, and facet-trivector Wick sum
  identities with `kappa = 0` as the exact fixed point.
- **`scan_four_simplex_contraction(sign=+/-1)`** contracts `kappa = sign / c^2 -> 0`
  and confirms `O(c^-2)` (log-log slope `-2.0`) convergence for 4D rotors,
  triangle bivectors, and facet 3-blades.

## Five-facet boundary extraction and coherent intertwiners

`SpacetimeFourSimplex.boundary_tetrahedra()` (and
`LorentzianSimplex.to_spacetime_tetrahedra()`) extracts all five tetrahedral
facets as intrinsic `SpacetimeTetrahedron` instances across every causal regime,
including null facets (`kappa = 0` tetrahedra) in both `null_facet_lorentzian_four_simplex()`
and `galilean_mixed_facet_four_simplex()`.

`four_simplex_coherent_boundary(simplex)` constructs coherent intertwiners on
all five boundary tetrahedra via `coherent_intertwiner_for_tetrahedron` and
checks all ten shared-triangle area-matching constraints across adjacent facets
(tracking both `max_area_matching_residual` and exact algebraic
`max_area_squared_matching_residual`, which stays at `~1e-15` even on null
triangles where `sqrt(O(eps))` is `O(sqrt(eps))`).

## 4D `CW(E, B)` algebras and `K_5` matter / reflection-positivity probes

- **`FourSimplexCWAlgebra.create(kappa, include_bargmann_partner=...)`** builds
  the 6-generator 4D symmetry algebra `g_kappa^(4)` (`so(4)` / `so(1,3)` /
  `iso(3)`) simultaneously in bosonic Weyl phase space (4 modes) and fermionic
  Clifford vectors (`u_0..u_3`, or the 5D `Cl(1,4)` Bargmann Witt lift
  `(n_+, n_-, u_1, u_2, u_3)` with stabilized normal `N^2 = kappa`):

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
  positivity.
- **`four_simplex_bipartite_reflection(...)`** (Tier A) checks graded
  reflection positivity and Lieb's `pi`-flux rule on a 4-cycle inside the `K_5`
  1-skeleton.

## Evidence tiers

- **Tier A (`EvidenceTier.EXACT`):** 16-component `Cl_kappa(4)` simple-blade
  algebra across all four grades, flat-face FTGC identities (`f = 1` and
  `f = x`, including null facets), exact analytic 4D Euclidean & Lorentzian
  Schlafli identity, signed-length reconstruction across all three inertias,
  6-plane rotors, Wick duality, `O(c^-2)` contraction, boundary edge-square and
  area-squared transfer, 4D `CW(E, B)` `g_kappa^(4)` (with 5D Bargmann lift) and
  5-facet closure algebras, and `K_5` 4-cycle reflection positivity.
- **Tier B (`EvidenceTier.TRUNCATED`):** five-facet unitary coherent boundary
  intertwiners whenever any boundary tetrahedron is timelike (`SU(1,1)`
  cutoff) or null (Gaussian-regularized `ISO(2)` wavepacket); all-Euclidean
  4-simplices achieve `EvidenceTier.EXACT` on all five `SU(2)` boundary facets.
- **Tier C (`EvidenceTier.MODEL`):** `K_5` graph Dirac determinant, boson
  focusing operator, and `CW(E, B)` Gaussian-state bridge with a chosen active
  holonomy link and focusing coupling.

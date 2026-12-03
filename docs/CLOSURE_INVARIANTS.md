# Invariant states of the four-face closure constraints

`closure_invariants.py` solves `G_a^tot |Psi> = 0` for the four-face
Clifford-Weyl closure algebra of `spacetime_tetrahedron.py`
(`TetrahedronFourFaceCW`), in all three geometries.

## Representation

- Each face `f` carries flux variables `x^(f) = (x_0, x_1, x_2)`.
- The Weyl generators act as Schrodinger operators: `q_{f,a} -> x_a` and
  `p_{f,a} -> -i d/dx_a`.
- `schrodinger_matrix` applies the normal-ordered `CW` words of
  `TetrahedronFourFaceCW` directly. Tests check that the `g_kappa` relations
  hold and that `rho(total_closure)` is the sum of the per-face actions.

The face generators preserve the face-area form

```text
Q_kappa(x) = x_0^2 + kappa (x_1^2 + x_2^2),
```

which is the same quadratic form as `-B_f^2` in `spacetime_tetrahedron`. They
also commute with the dual Laplacian `kappa d_0^2 + d_1^2 + d_2^2`.

## Per-face spin carriers

`face_spin_carrier(kappa, l)` is `V_l(kappa)`: degree-`l` polynomials killed
by the dual Laplacian.

| `kappa` | Dimension | Weights | Casimir `L_1^2 + L_2^2 + kappa L_3^2` |
| --- | --- | --- | --- |
| `> 0` (spacelike) | `2l + 1` | `-l .. l` | `kappa l(l+1)` (`SO(3)` spin `l`) |
| `= 0` (null) | `2l + 1` | `-l .. l` | `0` identically on `V_l(0)` (`L_1, L_2` nilpotent; `x_0^l` is invariant) |
| `< 0` (timelike) | `2l + 1` | `-l .. l` | `kappa l(l+1)` (finite-dimensional, non-unitary `SO(1,2)`) |

## Invariant spaces

`closure_invariant_space(kappa, spins)` computes the exact kernel on
`tensor_f V_{l_f}(kappa)`, for one to four faces. It first restricts to total
`L_3`-weight 0, then takes the kernel of `G_1 +/- i G_2` there.

Dimensions:

| Spins | `kappa = +1, +0.3, -0.3, -1` | `kappa = 0` |
| --- | --- | --- |
| `(1,1,1,1)` | 3 | 6 |
| `(2,2,2,2)` | 5 | 12 |
| `(3,3,3,3)` | 7 | 18 |
| `(1,1,1,2)` | 2 | 6 |
| `(0,1,1,1)` | 1 | 2 |

Off the null case the dimension equals the `SO(3)` coupling count
(`compact_coupling_count`). For spin 1 the space is spanned by the classical
pairings `B_kappa(x^f, x^g) B_kappa(x^h, x^k)`, with
`B_kappa(x, y) = x_0 y_0 + kappa (x_1 y_1 + x_2 y_2)`.

## One family across the three geometries

- **Rescaling.** For `kappa != 0`, the substitution `x_0 -> x_0 / sqrt(kappa)`
  carries `g_kappa` to `g_1`. Hence `Inv_kappa = D(kappa) Inv_1`, which
  `rescaled_invariant_space` computes using a filtration-adapted basis so the
  conditioning remains `O(1)` at both small and large `|kappa|`. It matches
  the direct computation to `1e-12` for `kappa = 0.3, 2, -0.3, -1`. For
  `kappa < 0` the root is imaginary: this is Weyl's unitarian trick. The Wick
  map `x_0 -> i x_0` carries `Inv_kappa` onto `Inv_{-kappa}`.
- **Null limit.** As `kappa -> 0` from either side, `D(kappa) Inv_1`
  converges at rate `O(kappa)` to the same subspace. That subspace is the
  associated graded of `Inv_1` for the `x_0`-degree filtration
  (`null_limit(...).limit_basis`). The limit is Wick-invariant and lies inside
  `Inv_0`.
- **Null excess.** `Inv_0` is strictly larger than the limit. In a null
  tetrahedron the normal lies inside the tetrahedron and its `ISO(2)`
  stabilizer fixes it, so every carrier contains the invariant `x_0^l`.
  Invariants can therefore contract faces with the normal. Two examples are
  `det(x^f, x^g, x^h) x_0^(k)` for spin 1 and, in general, `x_0^{l_f}` times a
  null invariant of the other faces (`normal_contracted_invariants`).
  - For spins `(1,1,1,1)`, the limit plus the normal-contracted family span
    `Inv_0`: 3 + 4, with overlap 1, gives 6.
  - For `(2,2,2,2)` they span 8 of the 12 dimensions. The remaining 4 are
    spanned by the chiral two-pair `ISO(2)` invariants
    `(z_a x_0^(b) - x_0^(a) z_b)^2 (zbar_c x_0^(d) - x_0^(c) zbar_d)^2`
    (`z = x_1 + i x_2`), which stay harmonic on every face while pairing two
    faces holomorphically and the complementary two antiholomorphically.

## States and the evidence boundary

- **Spacelike (`kappa > 0`).** `Q_kappa` is positive definite and invariant,
  so `P(x) exp(-sum_f Q_kappa(x^(f))/2)` is a normalizable invariant state for
  every `P` in `Inv_kappa`. These are `SO(3)` intertwiner states with integer
  spins. The orbital realization gives no half-integer spins.
- **Timelike and null (`kappa <= 0`).** The form is indefinite or degenerate
  and the orbits are noncompact, so no nonzero invariant state is
  normalizable. The polynomial invariants here are the finite-dimensional,
  non-unitary continuation, not the unitary Conrady-Hnybida intertwiners of
  `intertwiners.py`. Those need the distributional, regulated constructions
  that remain the open noncompact gate in `RESEARCH_STATUS.md`.
- **Evidence.** The representation, carriers, invariant spaces, rescaling,
  Wick map and null limit are exact finite linear algebra (Tier A). Calling
  the `kappa <= 0` spaces intertwiners is a continuation, not a unitary
  result.

A natural next step is coherent intertwiners: project
`tensor_f (m_f . x)^{l_f}`, peaked on the face fluxes of a
`SpacetimeTetrahedron`, onto `Inv_1`, then carry the result through
`D(kappa)`.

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

Writing `w=x_0`, `z=x_1+i*x_2`, and `r=|m|`, the weight-`m` harmonic is
constructed directly (use `zbar` for negative `m`):

```text
H_m = sum_{j=0}^{floor((l-r)/2)} c_j kappa^j w^(l-r-2j) z^r (z zbar)^j,
c_0 = 1,
c_{j+1} = -c_j (l-r-2j)(l-r-2j-1) / [4(j+1)(r+j+1)].
```

Each column is normalized after scaling at large `|kappa|`. The ladder
coefficients are analytic and have exact structural zeros; their action is
checked independently against the CW Schrödinger matrices and harmonic
equation. Thus near-null generators are not inferred by subtracting noisy
eigenvectors.

| `kappa` | Dimension | Weights | Casimir `L_1^2 + L_2^2 + kappa L_3^2` |
| --- | --- | --- | --- |
| `> 0` (spacelike) | `2l + 1` | `-l .. l` | `kappa l(l+1)` (`SO(3)` spin `l`) |
| `= 0` (null) | `2l + 1` | `-l .. l` | `0` identically on `V_l(0)` (`L_1, L_2` nilpotent; `x_0^l` is invariant) |
| `< 0` (timelike) | `2l + 1` | `-l .. l` | `kappa l(l+1)` (finite-dimensional, non-unitary `SO(1,2)`) |

## Invariant spaces

`closure_invariant_space(kappa, spins)` computes the joint kernel on
`tensor_f V_{l_f}(kappa)`, for one to four faces. It first restricts to total
`L_3`-weight 0. For **every nonzero `kappa`**, it computes the kernel at
the well-conditioned compact reference `kappa=1`, checks its rank against
the compact coupling count, and transports it in chiral coordinates using
the exact diagonal similarity with a filtration-adapted normalization.
The solver never infers the dimension from the singular values of an
ill-conditioned nonzero `kappa` constraint matrix. Exactly zero `kappa`
dispatches instead to the rational solver below. The returned Cartesian
and normalized carrier coordinates are floating point; both dimension and
constraint residual are validated. `relative_constraint_residual` is the
maximum column residual after scaling each generator by its largest entry
and dividing by the number of faces; `constraint_residual` is the absolute
Frobenius residual. The singular-value diagnostics refer to the compact
reference, and are undefined (NaN) for the exact null branch.

Tensor products are contracted against the invariant columns one face at a
time: the full Cartesian-by-carrier Kronecker matrix is never allocated.

Dimensions:

| Spins | `kappa = +1, +0.3, -0.3, -1` | `kappa = 0` |
| --- | --- | --- |
| `(1,1,1,1)` | 3 | 6 |
| `(2,2,2,2)` | 5 | 12 |
| `(3,3,3,3)` | 7 | 18 |
| `(4,4,4,4)` | 9 | 24 |
| `(5,5,5,5)` | 11 | 30 |
| `(1,1,1,2)` | 2 | 6 |
| `(0,1,1,1)` | 1 | 2 |

Off the null case the dimension equals the `SO(3)` coupling count
(`compact_coupling_count`). For spin 1 the space is spanned by the classical
pairings `B_kappa(x^f, x^g) B_kappa(x^h, x^k)`, with
`B_kappa(x, y) = x_0 y_0 + kappa (x_1 y_1 + x_2 y_2)`.

### Exact sparse null kernel

`null_chiral_invariant_space(spins)` returns the independent rational kernel
vectors in the unnormalized chiral weight-zero monomials. At `kappa=0`,
`H_m = w^(l-|m|) z^|m|` for positive weight and uses `zbar` for negative
weight. The two translation generators are

```text
L_+ = -2i w d_zbar,    L_- = -2i w d_z.
```

They move only inward toward `m=0`, with coefficient `-2i |m|`. The common
factor can be removed, leaving sparse integer rows indexed by translated
weight tuples. Rational row elimination and back-substitution return a
complete basis: each free coordinate is an independent pivot certificate,
and every vector is checked against the original integer rows exactly.
There is no dense Cartesian expansion, no SVD, and no rank tolerance in
this API. It is useful for higher spins when a dense Cartesian output is
unneeded. The existing `closure_invariant_space(0, spins)` converts those
exact vectors to normalized carrier and Cartesian coordinates on demand.

Exact sparse elimination confirms `dim Inv_0(l,l,l,l) = 6l` for integer
`1 <= l <= 7`; this is a verified finite range, not a general proof.
The compact count is `2l+1` analytically. For example at `l=4`, the
former dense Cartesian-by-carrier intermediate would require
`50625 * 6561 * 16` bytes (5.31 GB); the new dense Cartesian result is
`50625 * 24 * 16` bytes (19.44 MB), and the sparse-only API is smaller still.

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
- **Null excess.** `Inv_0` contains the limit and can be strictly larger (not
  for every spin tuple; `(1,1,0,0)` has dimension one on both sides). In a null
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
- **Timelike and null (`kappa <= 0`).** In the ambient Schrödinger space
  `L^2(R^(3n), dx)`, no nonzero invariant vector is normalizable. At null
  `kappa`, a translation of `x_1 / x_0` on any face with `x_0 != 0` tiles a
  full-measure set by disjoint unit intervals. At negative `kappa`, a boost
  rescales a light-cone coordinate; disjoint multiplicative annuli tile its
  nonzero set. Both flows preserve Lebesgue measure, so invariance would
  replicate any nonzero norm infinitely often. This does not exclude
  distributional or quotient-measure constructions. The polynomial invariants here are the finite-dimensional,
  non-unitary continuation, not the unitary Conrady-Hnybida intertwiners of
  `intertwiners.py`. Those need the distributional, regulated constructions
  that remain the open noncompact gate in `RESEARCH_STATUS.md`.
- **Evidence.** The representation and similarity identities are exact
  (Tier A), with a rational certificate for the null chiral kernel and
  validated numerical coordinates elsewhere. Calling
  the `kappa <= 0` spaces intertwiners is a continuation, not a unitary
  result.

Coherent intertwiners building directly on these spaces are now implemented in
`coherent_intertwiners.py` (see `COHERENT_INTERTWINERS.md`): projecting
`tensor_f (m_f . x)^{l_f}` in the exact `g_kappa`-invariant Fischer/Krein
metric `G_{F,kappa}` reproduces exact `SU(2)` Livine-Speziale intertwiners at
`kappa > 0`, exposes the Wick-isospectral compact dihedral spectrum `[-1 - 1/l, 1]` on
finite-dimensional `Inv_{kappa < 0}` (confirming why unitary infinite-
dimensional `SU(1,1)` and `ISO(2)` representations are required for hyperbolic
dihedral and transverse null peaking), and measures `O(c^{-2})` distance to
`Inv_0^lim` for the reference contraction scan. The nondegenerate primary
ray is represented in unit curvature with log-scaled analytic transport;
the scan is not a proof of a unique unitary contracted state.

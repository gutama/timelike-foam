# Flat SU(2) sectors of the Poincare sphere

Module: `src/timelike_foam/poincare_sphere.py`.
Example: `examples/poincare_sphere_sectors.py`, which writes
`examples/poincare_sphere_sectors.json`.
Tests: `tests/test_poincare_sphere.py` (27 tests, about 3 s).

This is a scaffold for three experiments on the Poincare homology sphere
`Sigma(2,3,5) = S^3 / 2I`. Here `2I` is the binary icosahedral group of order
120. It acts freely on `S^3 = SU(2)` by left multiplication. A flat `SU(2)`
connection on `Sigma(2,3,5)` is, up to gauge, a homomorphism `2I -> SU(2)` up
to conjugacy. There are exactly three:

| sector | holonomy | rotation numbers `(l_1, l_2, l_3)` | irreducible | `CS mod 1` |
| --- | --- | --- | --- | --- |
| `trivial` | `rho(g) = I` | `(0, 0, 0)` | no (commutant dimension 4) | `0` |
| `rho` | the defining embedding `2I < SU(2)` | `(1, 1, 1)` | yes | `119/120 = -1/120` |
| `rho_galois` | `rho` composed with the outer automorphism of `2I` | `(1, 1, 3)` | yes | `71/120 = -49/120` |

The holonomies are given on generators `s, t, u` with
`s^2 = t^3 = u^5 = s t u = -1`. The rotation numbers are read from
`tr rho(x_i) = 2 cos(pi l_i / a_i)` with `a = (2, 3, 5)`. The Chern-Simons
values come from the Fintushel-Stern formula `CS = -e^2 / (4 * 30) mod 1` with
`e = sum_i (+-) l_i * 30 / a_i`. The code checks that `e^2 mod 120` does not
depend on the signs. Both values agree with the literature values `-1/120` and
`-49/120` (Fintushel and Stern 1990; Kirk and Klassen 1990).

## Experiment 1: binary polyhedral holonomy benchmark (Tier A)

For each of `2T`, `2O` and `2I` the module:

- builds the group in `SU(2)` by closure from two quaternion generators and
  stores the multiplication table;
- finds generators with `s^2 = t^3 = u^n = s t u = -1` (`n = 3, 4, 5`) that
  generate the whole group;
- computes the character table from the class-algebra structure constants
  (Burnside's method) without hard-coded values, and checks orthonormality;
- lists the flat `SU(2)` sectors of `S^3 / G` as two-dimensional unitary
  representations with determinant one. Reducible sectors are pairs `chi + chi^{-1}`
  of one-dimensional characters. Irreducible sectors are two-dimensional
  irreps with `det = (chi(g)^2 - chi(g^2))/2 = 1`.

| group | order | classes | irrep dimensions | flat `SU(2)` sectors |
| --- | --- | --- | --- | --- |
| `2T` | 24 | 7 | 1, 1, 1, 2, 2, 2, 3 | 3 (trivial, `omega + omega-bar`, one irreducible) |
| `2O` | 48 | 8 | 1, 1, 2, 2, 2, 3, 3, 4 | 4 (trivial, `sign + sign`, two irreducible) |
| `2I` | 120 | 9 | 1, 2, 2, 3, 3, 4, 4, 5, 6 | 3 (trivial, two irreducible) |

For `2I` all nine irreps are also built as explicit matrices: `Sym^0` to
`Sym^5`, the Galois twists `Sym^1'` and `Sym^2'`, and the four-dimensional
`Sym^1 (x) Sym^1'`. `Sym^3` has a rational character, so its Galois twist is
equivalent to it. Each irrep is checked to be a homomorphism, and the nine
characters match the nine rows of the Burnside table one to one.

The Galois automorphism is built from the presentation. It sends `(s, t)` to a
pair `(s', t')` that satisfies the same relations with `tr u' = -1/phi`
instead of `phi`. The code checks that it is a bijective homomorphism. It
exchanges the trace `phi` and trace `-1/phi` classes, so it is not inner.

## Experiments 2 and 3: twisted matter determinants

A `2I`-equivariant graph on `S^3` is stored as a voltage graph on its quotient.
Each quotient edge `(i, j, g)` lifts to the cover edges `(i, h) -> (j, h g)`.
Two graphs are built:

| graph on `S^3` | cover vertices / edges | quotient on `Sigma(2,3,5)` | voltages |
| --- | --- | --- | --- |
| 600-cell (vertices = `2I`) | 120 / 720 | 1 vertex, 6 loops | the six order-10 elements with trace `phi`, one per inverse pair |
| 120-cell (vertices = cells of the 600-cell) | 600 / 1200 | 5 vertices, 10 edges, 4-regular | read off from the free left action on the 600 cells |

In both cases the cycle holonomies generate all 120 elements of `2I`, so the
cover is connected.

Experiment 2 uses the twisted boson operator
`Delta_rho + m^2 = (m^2 + deg_i) - sum_e (rho(g_e) on i->j, rho(g_e)^{-1} on j->i)`.
Experiment 3 uses the twisted naive Dirac operator with the conventions of
`matter_graph.graph_dirac`: `D_ii = i m`, `D_ij += rho(g)/2`,
`D_ji -= rho(g)^{-1}/2`, with loops allowed on the quotient.

The exact identities tested (Tier A as finite algebra):

- cover factorization: `log det` on the cover, built with the regular
  representation, equals `sum_pi dim(pi) log det_pi` over the nine irreps, for
  both operators and both graphs (residual about `1e-13`);
- the cover Dirac operator agrees with an independent call to `graph_dirac` on
  the derived graph;
- gauge invariance under `g_e -> k_i^{-1} g_e k_j` and under conjugation of
  `rho` by a random `SU(2)` element;
- exact massless determinants over `Q(sqrt 5)` for the stored orientations
  (upper sign `rho`, lower sign `rho_galois`), checked to relative `1e-10`
  together with a perturbation that must fail:

  | quotient | boson | naive Dirac |
  | --- | --- | --- |
  | 600-cell/2I | `126 -+ 54 sqrt(5)` | `(9 -+ 3 sqrt(5))/2` |
  | 120-cell/2I | `158166 -+ 67410 sqrt(5)` | `(17 -+ 5 sqrt(5))/512` |

- Galois conjugacy at `m = 1, 2` on the 600-cell quotient: `p` and `q` in
  `det = p +- q sqrt(5)` are integers over 4 (boson) or 16 (Dirac) to `1e-8`;
- on the 600-cell quotient the neighbour sum is a class sum, so
  `Delta_rho = 12 - 6 chi(s)`. The gaps are `12 - 6 phi = 2.2918` and
  `12 + 6/phi = 15.7082`, and `det(Delta_rho) = 126 - 54 sqrt(5)`;
- the trivial sector has a zero mode at `m = 0` and the irreducible sectors do
  not (no `rho`-invariant vectors).

Reference values at `m = 0` (from the JSON):

| graph | sector | boson gap | `log det(Delta_rho)` | `log |det D_rho|` |
| --- | --- | --- | --- | --- |
| 600-cell/2I | `rho` | 2.2918 | 1.6587 | 0.1362 |
| 600-cell/2I | `rho_galois` | 15.7082 | 5.5084 | 2.0610 |
| 120-cell/2I | `rho` | 0.1459 | 8.9136 | -4.4771 |
| 120-cell/2I | `rho_galois` | 2.3820 | 12.6408 | -2.8997 |

### Zero modes and singular operators

At `m = 0` the trivial sector has a zero mode for both operators.
`log_determinant` raises `SingularOperatorError` when
`sigma_min <= 1e-10 max(1, sigma_max)`. `sector_determinants` stores `None`
with `boson_singular` / `fermion_singular` flags instead. `cover_factorization`
raises on any singular irrep block rather than compare roundoff-dominated log
determinants; massless factorization of nullities and pseudodeterminants is not
implemented. The example JSON is strict: singular log determinants are `null`
and the file is written with `allow_nan=False`.

### Edge orientation

`(i, j, g)` and `(j, i, g^{-1})` are the same unoriented edge. The boson
operator does not depend on which is stored. The naive Dirac hopping is
antisymmetric, so reversing one edge flips the sign of its hopping, which is
not a gauge transformation. The 600-cell quotient keeps, for each inverse
pair, the element with the lower index in the closure order; the 120-cell
quotient keeps each edge in the direction first found from the orbit
representatives. On the 600-cell, reversing the first loop changes the
massless Dirac determinants from `1.146` and `7.854` to `3` and `3`. The
fermionic sector splitting reported here therefore depends on this
orientation choice; gauge invariance does not establish orientation
independence.

### Sector sum

`sector_sum` combines the three sectors into
`Z_k = sum_rho exp(2 pi i k CS(rho)) det(D_rho)^{N_f} det(Delta_rho + m^2)^{-N_b}`.
The unit sector weights, the flavour numbers and the Chern-Simons phase are
choices, so this sum is Tier C. A factor with zero flavours is omitted, a
singular fermion numerator gives a zero term, and a singular boson denominator
raises `SingularOperatorError` because no regularization is specified. Tests
check periodicity in `k` with period 120, the massless zero-flavour sum `3`,
and the massless fermion-only sums `9` and `34/512`.

## What this does not establish

- No refinement. The two quotients are the two natural `2I`-equivariant
  regular graphs. A ladder of finer equivariant subdivisions is the next step
  for any continuum statement.
- The ratio of twisted determinants is not yet compared with the
  Reidemeister or Ray-Singer torsion of `Sigma(2,3,5)`. That needs the full
  twisted cellular chain complex of the dodecahedral space (2-cells and the
  3-cell), not only the 1-skeleton.
- The naive Dirac operator has doublers, no spin structure input, and depends
  on the edge orientations. A
  simplicial Dirac operator built from the frame on `S^3` is open.
- The sectors are coupled to the 3D Turaev-Viro spin foam in
  [POINCARE_SPIN_FOAM.md](POINCARE_SPIN_FOAM.md), which replaces the unit
  sector weights here with fitted spin-foam amplitudes. They are not coupled
  to the 4D EPRL, CH or effective spin foams. There is no claim that these
  determinants weight geometries in a physical 4D amplitude.

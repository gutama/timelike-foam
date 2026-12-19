# The Turaev-Viro spin foam on the Poincare sphere

Module: `src/timelike_foam/poincare_spin_foam.py`.
Example: `examples/poincare_spin_foam.py`, which writes
`examples/poincare_spin_foam.json` in about 25 s.
Tests: `tests/test_poincare_spin_foam.py` (15 tests, about 4 s).

This couples the flat-sector work of
[POINCARE_SPHERE_SECTORS.md](POINCARE_SPHERE_SECTORS.md) to a spin-foam
amplitude. The amplitude is the three-dimensional Euclidean spin foam of
`SU(2)` BF theory at a root of unity, i.e. the Turaev-Viro state sum, the
quantum-group regularization of the Ponzano-Regge model. It is the natural
first amplitude for `Sigma(2,3,5)`, because BF theory localizes on flat
connections, and the three flat `SU(2)` sectors are exactly what Experiment 1
classified. The four-dimensional Lorentzian amplitudes of the rest of the
package (EPRL, CH, effective spin foams) are not used here; see the open items.

## Results

1. **An exact state sum on `Sigma(2,3,5)` (Tier A).** The 600 tetrahedral
   cells of the 600-cell, modulo the free left action of `2I`, give a
   triangulation of `Sigma(2,3,5)` with one vertex, six edges, ten triangles
   and five tetrahedra. Every edge lies in five tetrahedra. The state sum on
   this triangulation equals `|tau_r|^2 / w^2` to `1e-13` for
   `r = 3, ..., 14`, where `tau_r` is the Reshetikhin-Turaev invariant (the
   Turaev-Walker theorem). For example `|tau_5|^2 = phi^4`.
2. **Two independent surgery computations agree (Tier A).** `tau_r` is
   computed from the `E8` plumbing (eight `-2` unknots) and from the Seifert
   star (centre `-1`, legs `-2, -3, -5`). The two are complex conjugates for
   every `r` from 3 to 59, as expected for opposite orientations.
3. **The spin-foam amplitude resolves into the flat sectors (Tier B).** A
   least-squares fit of `r^{-3/2} tau_r` over `r = 300..900` against all 120
   phases `exp(2 pi i r m/120)`, plus a decaying trivial term, puts its
   weight on exactly two phases. For the `E8` orientation these are
   `119/120` and `71/120`, which are `CS(rho) = -1/120` and
   `CS(rho') = -49/120` from Experiment 1. The star gives `1/120` and
   `49/120`. After a second pass with `1/r` corrections the relative residual
   is `2e-5`, and the sector amplitudes are:

   | sector | phase (`E8`) | `|A_rho|` fitted | `(sqrt(8/30)/pi) prod sin(pi l_i/a_i)` | `arg A_rho` |
   | --- | --- | ---: | ---: | --- |
   | `rho`, `l = (1,1,1)` | `119/120` | 0.083687 | 0.083673 | `-0.7500 pi` |
   | `rho'`, `l = (1,1,3)` | `71/120` | 0.135408 | 0.135385 | `-0.7500 pi` |

   The ratio is the golden ratio, as the Galois conjugation of Experiment 1
   suggests. The fitted moduli agree with the product of sines of the
   rotation numbers to `2e-4`. This product-of-sines form is what the
   Reidemeister torsion of a Brieskorn sphere gives in the stationary-phase
   analysis of Chern-Simons theory, but here it is an observed agreement, not
   a derivation. The trivial-sector coefficient is poorly determined.
4. **Matter coupled to the sectors (Tier C).** `coupled_sector_sum` evaluates
   `Z_r = sum_rho (A_rho + C_rho/r) r^{3/2} e^{2 pi i r CS(rho)} det(D_rho)^{N_f} det(Delta_rho + m^2)^{-N_b}`,
   with the twisted determinants of Experiments 2 and 3. Without matter it
   reproduces `tau_r` to `1e-4` at `r = 300` and `4e-4` at `r = 1000`. With
   one boson and one naive Dirac fermion on the 120-cell quotient, the
   dominant sector changes with the mass. `rho'` dominates at `m = 0.5`,
   `rho` at `m = 1`, and both are comparable at `m = 2`. The trivial sector is
   suppressed by `r^{-3/2}` relative to them. At `m = 0` the bosonic zero
   mode of the trivial sector makes the sum undefined, and the code raises
   `SingularOperatorError`.

## Conventions and the checks behind them

- `q = exp(i pi/r)`, `[n] = sin(n pi/r)/sin(pi/r)`, doubled spins
  `a = 2j in {0, ..., r-2}`, admissible triangles with `j1+j2+j3 <= r-2`.
- The 6j symbol is the quantum Racah-Wigner symbol. Its orthogonality and
  tetrahedral symmetries are tested.
- State sum:
  `TV_r = w^{-2V} sum prod_e (-1)^{2j_e}[2j_e+1] prod_f (-1)^{j_1+j_2+j_3} prod_t {6j}_t`,
  with `w^2 = r/(2 sin^2(pi/r))`. With these signs the 2-3 Pachner move holds
  to `1e-12` (tested for `r = 5, 6, 7`), and the boundary of the 4-simplex
  gives `TV_r(S^3) = w^{-2}`.
- Surgery: `tau_r = sum_c prod_v [c_v] theta_{c_v}^{e_v} <L_c> / (G_+^{b_+} G_-^{b_-})`
  with `theta_n = exp(i pi (n^2-1)/(2r))`, Hopf linking `[c_u c_v]`, and
  `tau_r(S^3) = 1`.

## Open

- **Four dimensions.** The Lorentzian EPRL, CH and effective spin foams of
  this package are amplitudes on 4D complexes. Coupling them to
  `Sigma(2,3,5)` would need a triangulation of `Sigma(2,3,5) x I` (or a
  4-manifold bounded by it, such as the `E8` plumbing) and boundary states
  peaked on the flat sectors. The five-tetrahedron triangulation here is a
  natural boundary for that.
- **Derivation of the coupling.** The multiplicative matter coupling assumes
  the matter determinant is evaluated on the flat connection of each
  sector. A spin foam with matter on the same triangulation, with the
  determinant inside the state sum, would test this.
- **The trivial sector.** Its coefficient is not stable under changes of the
  fitted range.
- **Orientation.** The naive Dirac sectors depend on edge orientation (see
  [POINCARE_SPHERE_SECTORS.md](POINCARE_SPHERE_SECTORS.md)), so the
  mass dependence of the dominant sector inherits that choice.

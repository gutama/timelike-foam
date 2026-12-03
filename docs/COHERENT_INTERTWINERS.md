# Coherent intertwiners across three causal regimes

`coherent_intertwiners.py` bridges classical tetrahedral geometry in
`spacetime_tetrahedron.py` (`SpacetimeTetrahedron`, four closed intrinsic face
fluxes `F_f` obeying `sum_f F_f = 0` and `-B_f^2 = Q_kappa(F_f)`) to quantum
coherent intertwiners across all three causal regimes: spacelike (`kappa > 0`),
null (`kappa = 0`), and timelike (`kappa < 0`).

The module separates two layers with explicit evidence boundaries:

1. **Finite-dimensional Clifford-Weyl harmonic coherent intertwiners (Tier A)**
   on the closure-invariant spaces `Inv_kappa` of `closure_invariants.py`.
2. **Unitary group-averaged coherent intertwiners** on the physical unitary
   representations of `SU(2)` (Tier A), `SU(1,1)` discrete series `D_k^+/-`
   (Tier B), and `ISO(2)` Bargmann induced representations `L^2(S^1)` (Tier A
   for 3-active-face rigid triangles; Tier B quadrature for 4-active-face
   regular linkages; singular closure levels require a regulator).

## 0. Clifford signatures, simple 2-vectors, and FTGC foundation

- **Algebras and signatures:** ambient Minkowski `Cl(1,3)` (`+---`), with
  intrinsic hyperplane subalgebras `Cl(0,3)` (`kappa > 0`), `Cl(1,2)`
  (`kappa < 0`), and degenerate `Cl(0,2,1)` (`kappa = 0`).
- **Simple 2-vectors and reversion pairing:** each tetrahedral face carries a
  simple 2-vector `B_f in Lambda^2 R^{1,3}` (`B_f ^ B_f = 0`). Because the
  Khosravi-Taylor reversion sign is `(-1)^{k(k-1)/2} = -1` for `k = 2`, the
  classical flux bilinear form equals the exact reversion scalar product:

  ```text
  <B_f ~B_g>_0 = -<B_f B_g>_0 = B_kappa(F_f, F_g) = F_{f,0} F_{g,0} + kappa (F_{f,1} F_{g,1} + F_{f,2} F_{g,2}).
  ```

  `classical_dihedral_invariants` divides `<B_f ~B_g>_0` by principal square
  roots `lambda_f = sqrt(Q_kappa(F_f))` (`+A_f` for spacelike faces, `+i A_f`
  for timelike faces, `0` for null faces), so timelike-timelike pairs carry a
  sign flip from `(+i)(+i) = -1`, spacelike-timelike pairs are purely
  imaginary, and at `kappa = 0` the degenerate `Lambda^2` pairing collapses to
  `sgn(F_{f,0}) sgn(F_{g,0}) = +/-1`.
- **Flat-face FTGC and pseudoscalar invertibility:** on the 3-simplex
  `M = Delta^3` with tangent 3-blade `w = V_trivector`, Taylor's Fundamental
  Theorem of Geometric Calculus `int_{dM} f (d->w) = int_M (nabla-> f) w` yields:
  - `f = 1`: metric-free face closure `sum_f B_f = 0` in all three regimes;
  - `f = x` (`nabla . x = 3`): translation-invariant located-carrier volume
    `sum_f x_f ^ B_f = 3 V_trivector` in all three regimes (including `kappa = 0`).
  Dividing FTGC by `w` (`d->w = n w`, equivalently the Hodge star
  `*: Lambda^2 -> Lambda^1`) is invertible iff `w^2 != 0` (`kappa != 0`). At
  `kappa = 0`, `w^2 = 0` makes the Hodge star non-invertible, which is why
  transverse null fluxes must be extracted with a Bargmann Witt partner `n_-`
  (`n_- |_ B_f`).
- **Quantum simplex law of cosines:** classical closure implies
  `sum_{g != f} <B_f ~B_g>_0 = -<B_f ~B_f>_0`, lifting with opposite quantum
  Casimir shifts across the three unitary regimes:
  - `SU(2)` (`kappa > 0`): `sum_{g != f} <J_f . J_g> = -j_f (j_f + 1)` (`+j_f` shift);
  - `SU(1,1)` (`kappa < 0`): `sum_{g != f} <K_f . K_g> = -k_f (k_f - 1)` (`-k_f` shift);
  - `ISO(2)` (`kappa = 0`): `sum_{g != f} <P_{fg}> = -rho_f^2` (zero shift, abelian translations).

## 1. Per-face harmonic coherent states and the Fischer/Krein metric

In `closure_invariants.py`, the per-face spin-`l` carrier is the harmonic
polynomial space `V_l(kappa) = ker(kappa d_0^2 + d_1^2 + d_2^2)` with
generators `L_1, L_2, L_3` obeying `[L_1, L_2] = i kappa L_3`,
`[L_2, L_3] = i L_1`, `[L_3, L_1] = i L_2`.

The linear flux operator

```text
L(F) = F_0 L_3 - F_1 L_2 + F_2 L_1
```

preserves `B_kappa(F, x) = F_0 x_0 + kappa (F_1 x_1 + F_2 x_2)` and transforms
covariantly under all three stabilizer rotors `exp(i t L_a)` for every
`kappa` (including `kappa = 0`). Its highest-weight harmonic coherent state
`face_coherent_state(kappa, F, l)` is the exact polynomial `(m . x)^l` with
`kappa m_0^2 + m_1^2 + m_2^2 = 0` and `L(F)(m . x)^l = lambda l (m . x)^l`:

- **Spacelike face (`Q_kappa(F) = A^2 > 0`):**
  - North chart (`F_0 >= 0`): `u = (F_1 + i F_2)/(A + F_0)`,
    `m = (-2 u, 1 - kappa u^2, i(1 + kappa u^2))`, eigenvalue `+A l`.
  - South chart (`F_0 < 0`): `v = (F_1 - i F_2)/(A - F_0)`,
    `m = (2 v, 1 - kappa v^2, -i(1 + kappa v^2))`, eigenvalue `+A l`.
  Both charts remain smooth at `kappa = 0`.
- **Timelike face (`Q_kappa(F) = -A^2 < 0`, `kappa < 0`):**
  purely real `m = (R, (-F_0 F_1 - A F_2)/R, (-F_0 F_2 + A F_1)/R)`
  (`R = hypot(F_1, F_2)`), exact boost eigenvalue `+i A l`, strictly Krein-null.
- **Null face (`Q_kappa(F) = 0`):** `(1, 0, 0)` (giving `x_0^l`) at `kappa = 0`
  or `F_0 = 0`, and `(F_0, kappa F_1, kappa F_2)` for `kappa < 0`, eigenvalue `0`.

For every `kappa != 0`, the diagonal monomial weight

```text
G_{F,kappa}(a_0, a_1, a_2) = a_0! a_1! a_2! kappa^{-(a_1 + a_2)}
```

defines the exact `g_kappa`-invariant metric `carrier_fischer_metric(kappa, carrier)`
making `L_1, L_2, L_3` Hermitian (`L_a^dag G_{F,kappa} = G_{F,kappa} L_a`):

- At `kappa > 0`, `G_{F,kappa}` is strictly positive definite and coincides with
  the Gaussian `L^2(R^3, kappa e^{-Q_kappa/2} / (2 pi)^{3/2} d^3 x)` inner
  product on `V_l(kappa)`. Each face state obeys exact flux matching and
  minimum-uncertainty dispersion `sqrt(kappa l)`.
- At `kappa < 0`, `G_{F,kappa}` is an indefinite Krein metric on `V_l(kappa)`.
  Because total `L_3`-weight zero forces `sum_f (a_{f,1} + a_{f,2})` to be even,
  the tensor-product metric `tensor_f G_{F,kappa}` restricts to a **strictly
  positive-definite** inner product on all of `Inv_kappa`.

For nonzero curvature, `cw_coherent_intertwiner_from_fluxes` solves the
Fischer/Krein projection in unit curvature `sgn(kappa) = +/- 1`, using
analytic chiral weight coefficients and log-scaled weight-zero amplitudes.
The state is transported back componentwise via the exact monomial rescaling
`c_a = |kappa|^{(a_1+a_2)/2} tilde_c_a` and its diagonal chiral analogue.
It is never reprojected in the ill-conditioned Cartesian coordinates.

- The authoritative ray is `unit_monomial_vector` (unit Euclidean norm),
  `unit_carrier_vector`, and `unit_log_amplitude`. Together they specify the
  physical projected state even when raw coefficients underflow.
- `monomial_vector` and `carrier_vector` are transported coordinates with the
  common factor `exp(cartesian_log_scale)` omitted. `invariant_coordinates`
  are diagnostic coordinates, not a stable reconstruction. Check
  `cartesian_resolved` and `transport_roundtrip_residual` before use.
- The metric norms have logarithmic representations; `carrier_fischer_metric`
  rejects raw weights outside floating-point range. The Krein projection
  ratio is not a probability, and is undefined for Krein-null products.
- Exact selection zeros and unresolved cancellation are distinct
  `projection_status` values. Curvature matching is exact, spin labels must
  be integers, and face classification is homogeneous in flux scale.

## 2. Finite-dimensional CW no-go findings (timelike ceiling and null pole collapse)

Testing peaking and dihedral expectations directly in `G_{F,kappa}` resolves the
open question noted at the end of `CLOSURE_INVARIANTS.md`:

- **Spacelike (`kappa > 0`, exact Livine-Speziale match):** projecting onto
  `Inv_kappa` in `G_{F,kappa}` equals exact `SO(3)` Haar group averaging. On
  `regular_spacelike_tetrahedron(kappa)`, `projection_ratio` matches
  `unitary_spacelike_coherent_intertwiner(...).norm_squared` to `~1e-16`
  (`8/81` at `l = 1`), pairwise dihedral expectations converge to `-1/3` at
  `O(1/l)`, and flipping one face suppresses the norm ratio by exact `4^{-l}`.
- **Timelike (`kappa < 0`, spectral ceiling witness):** Krein projection gives
  an exact `SO^+(1,2)`-invariant ray in `Inv_kappa` (stabilizer-covariant to
  `1e-13`). However, because `Inv_{-|kappa|} = W Inv_{+|kappa|}` is
  Wick-isospectral to compact `SO(3)` recoupling, the pairwise dihedral operator
  `(L_{f,1} L_{g,1} + L_{f,2} L_{g,2} + kappa L_{f,3} L_{g,3}) / (kappa l_f l_g)`
  on `Inv_kappa` is strictly bounded in `[-1 - 1/l, 1 + 1/l]` and **cannot**
  reproduce Lorentzian hyperbolic cosines `|cosh eta_{fg}| > 1` (for example
  `+1.2792` and `-1.1396` on `equal_area_timelike_disphenoid(0.35)`). True
  hyperbolic peaking requires infinite-dimensional unitary representations.
- **Null (`kappa = 0`, contraction vs pole collapse):** `scan_coherent_contraction`
  measures `O(c^{-2}) = O(|kappa|)` distance (slope `-2.0`) of the reference CW
  coherent ray to `Inv_0^lim subset Inv_0` from both `sign = +1` and
  `sign = -1`. At fixed spin `l_f`, however, `tilde_F_f = (F_{f,0}, sqrt(|kappa|) F_{f,perp})`
  collapses onto the `x_0` poles, discarding transverse shape data; preserving
  transverse geometry at `kappa = 0` uses the unitary `ISO(2)`
  representations `H_{rho_f} = L^2(S^1)`. The scan establishes subspace
  distance, not a unique limiting ray or a unitary representation contraction
  in the double-scaling limit.

## 3. Unitary group-averaged coherent intertwiners across all three regimes

### Spacelike (`unitary_spacelike_coherent_intertwiner`, Tier A)

Exact `SU(2)` invariant projection of Livine-Speziale coherent spinors
`|n_f>^{otimes 2 j_f}` via orthonormal Clebsch-Gordan recoupling, for positive
half-integer or integer spins `j_f >= 1/2` with integer total spin:
- Nonnegative norm from squared recoupling amplitudes, with logarithmic
  magnitudes rather than an absolute probability floor. Cancellation below
  numerical resolution is reported as unresolved, not as zero.
- Optional independent Haar quadrature requires `n_phi >= max(4, sum(j)+1)`
  and `n_theta >= max(4, ceil((sum(j)+1)/2))`; smaller grids are rejected.
- Obeys the exact `SU(2)` closure identity
  `sum_{g != f} <J_f . J_g> = -j_f (j_f + 1)` (`< 1e-13`).
- Matches `cw_coherent_intertwiner` in tested integer-spin and nonzero positive
  curvature cases on both `norm_squared` and all six pairwise expectations.

### Timelike (`unitary_timelike_coherent_intertwiner`, Tier B)

Unitary infinite-dimensional `SU(1,1)` Conrady-Hnybida coherent intertwiner for
timelike tetrahedra with four spacelike faces (`Q_kappa(F_f) > 0`), using exact
analytic Perelomov coherent-state matrix elements in `D_{k_f}^+` (`F_{f,0} > 0`)
and `D_{k_f}^-` (`F_{f,0} < 0`) with **zero Hilbert-space cutoff truncation**:

- Sheet parameter: `zeta_+ = sqrt(|kappa|) (F_1 - i F_2) / (F_0 + A)` for `D+`,
  `zeta_- = sqrt(|kappa|) (-F_1 + i F_2) / (-F_0 + A)` for `D-`, matching
  `representations.py` (`discrete_series_generators` and
  `perelomov_coherent_state`) to `1e-15`.
- Absolutely convergent whenever `sum_f k_f > 1`, with an explicit analytic
  upper bound `rapidity_tail_bound` for the omitted Cartan rapidity tail
  `eta > eta_max`.
- Labels must be positive half-integers. Short-circuits to exact `0.0` (Tier A)
  for same-sheet, central-character-incompatible, and forbidden one-vs-three
  discrete-series couplings (the single label must be at least the sum on
  the other sheet).
- Reports refined-grid differences for the norm and six weak observables,
  relative norm tail and observable error bounds, imaginary residual and
  closure residual. Unresolved or unconverged estimates are Tier Open with
  `quadrature_converged=False`, not validated nonnegative norms/moments.
- On `equal_area_timelike_disphenoid(0.35)`, obeys the exact `SU(1,1)` closure
  identity `sum_{g != f} <K_f . K_g> = -k_f (k_f - 1)` (`< 1e-12`), surpasses
  the compact `|cos theta| <= 1` ceiling, and converges monotonically to the
  exact hyperbolic cosines `+1.2792` and `-1.1396` at rate `O(1/k)` while
  suppressing broken closure exponentially.
- `compare_paired_ch_coherent_projection` bridges directly to
  `SharedTimelikeTetrahedron` and `TimelikeIntertwinerBasis.paired_discrete_series`,
  highlighting how the finite-cutoff 2D pair-singlet subspace differs from full
  `SU(1,1)` group averaging.
- **Honest limitation:** timelike or null faces (`Q_kappa(F_f) <= 0`) belong to
  the distributional continuous series `C_s^epsilon` and explicitly raise
  `NotImplementedError` (captured in `TetrahedronCoherentReport.unitary_limitation`
  by `coherent_intertwiner_for_tetrahedron`).

### Null (`unitary_null_coherent_intertwiner`, Tier A / Tier B)

Unitary `ISO(2) = SO(2) ltimes R^2` Bargmann coherent intertwiner on the
induced representations `H_{rho_f} = L^2(S^1)` with null Casimir
`L_1^2 + L_2^2 = rho_f^2 = |F_{f,perp}|^2` (and the 1D trivial-translation rep
when `rho_f = 0`):

- Integrating `R^2` analytically imposes the exact transverse closure delta
  function `delta^(2)(sum_f p_f)`, reducing the integral to a 1D 4-bar linkage
  when all four `rho_f > 0` (Tier B quadrature with sin-softened turning points)
  or a closed-form 2-branch rigid triangle when one face has `rho_f = 0` (Tier A),
  provided the closure level is regular. An empty polygon yields exact zero.
- A zero signed radius sum (including equal-radius quadrilaterals) is a
  collinear critical closure level. Its coarea measure can diverge; near-critical
  and singular cases raise `NotImplementedError` instead of using a Jacobian
  cutoff. Two-grid refinement checks regular 4-bar results.
- Averaging over `SO(2)` evaluates in closed form via exponentially scaled
  modified Bessel functions `I_{|M|}` (`scipy.special.ive`), avoiding overflow
  at large `sharpness`. The log norm is retained; global flux rescaling by
  `s > 0` gives a norm factor `s^{-2}` and moment factor `s^2`.
- Obeys exact transverse closure `sum_{g != f} <P_{fg}> = -rho_f^2` and
  `sum_{g != f} <X_{fg}> = 0` (`< 1e-13`), recovers all six Bargmann dot
  products `P_{fg} = F_{f,perp} . F_{g,perp}` and chiral cross products
  `X_{fg} = F_{f,perp} x F_{g,perp}` at rate `O(1/sharpness)`, and suppresses
  broken transverse closure exponentially (`~1e-20` at `sharpness = 20`).
- **Adjoint vs coadjoint `ISO(2)` covariance:** because the Killing form
  degenerates at `kappa = 0`, raw face fluxes transform in the adjoint rep
  (`F_{f,perp} -> F_{f,perp} - F_{f,0} t` under null boosts shifting the
  Bargmann partner `n_-`). With `gauge_fix_null_boost=False` (default), the
  packet peaks on the explicit Bargmann-frame fluxes `F_{f,perp}` and is
  strictly invariant under `SO(2)` (`axis="12"`). With
  `gauge_fix_null_boost=True`, `F_{f,perp}` is shifted to the canonical
  center-of-flux Bargmann frame `sum_f F_{f,0} F_{f,perp} = 0` (preserving
  transverse closure when `sum_f F_{f,0} = 0`), making the intertwiner invariant under all three `ISO(2)`
  stabilizer planes (`"01"`, `"02"`, and `"12"`).

## 4. Transfer boundaries and evidence summary

- **Parity / orientation caveat:** in `SU(2)` and `SU(1,1)`, the six pairwise
  expectations `<J_f . J_g>` and `<K_f . K_g>` are parity-even (2-face)
  invariants: they pin the tetrahedron's metric shape up to 3D mirror
  reflection. Distinguishing orientation requires the 3-face oriented volume
  operator `eps^{abc} J_{0,a} J_{1,b} J_{2,c}` (whereas
  `unitary_null_coherent_intertwiner` already probes parity-odd transverse
  chirality via `X_{fg}`).

| Construction | Regime | Tier | Key verification |
| --- | --- | --- | --- |
| `face_coherent_state`, `carrier_fischer_metric` | `kappa > 0, = 0, < 0` | A | Harmonic & eigenvalue residuals `< 1e-14`, `G_{F,kappa}` Hermiticity, exact stabilizer covariance |
| `cw_coherent_intertwiner` | `kappa > 0, = 0, < 0` | A | Exact `SU(2)` match at `kappa > 0`, Krein positivity & spectral ceiling at `kappa < 0`, `O(c^{-2})` contraction into `Inv_0^lim` |
| `unitary_spacelike_coherent_intertwiner` | `kappa > 0` | A | Positive orthonormal `SU(2)` recoupling, optional exact-degree Haar check, integer & half-integer spins, `4^{-l}` broken-closure suppression |
| `unitary_timelike_coherent_intertwiner` | `kappa < 0` (spacelike faces) | B when converged (A for selection zeros) | Analytic `D_k^+/-` overlaps, norm/observable tail bounds, refined-grid and closure checks, `|cosh eta| > 1` recovery |
| `unitary_null_coherent_intertwiner` | `kappa = 0`, regular closure level | A (3-active) / B (4-active, converged) | Analytic `R^2` delta + Bessel `SO(2)` average, closure and refinement checks, `O(1/sigma)` recovery of `P_{fg}, X_{fg}`, canonical `ISO(2)` invariance |
| Singular `ISO(2)` linkages | `kappa = 0` | open | Regulated group averaging required |
| Timelike/null faces in unitary `SU(1,1)` | `kappa < 0`, `Q_kappa(F_f) <= 0` | open | Requires distributional continuous-series `C_s^epsilon` coherent packets; raises `NotImplementedError` |

Runnable script: `examples/coherent_intertwiners_three_regimes.py`.
Tests: `tests/test_coherent_intertwiners.py`.

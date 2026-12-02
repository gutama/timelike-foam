# Bosonic focusing operator and null hinges

This note covers `focusing.py` and the null-hinge part of `curvature.py`. It
adds a complex-boson partner to the graph fermions of `matter_graph.py`. The
graph form of the focusing operator comes from the *Shear Clocks* paper. The
note also adds detectors for null (parabolic) hinge holonomies, which the
spectral obstruction `det(I-U)` cannot see.

## Covariant boson Laplacian

The fields are complex bosons `phi_v` in the same fiber as the graph fermions:
`C^2` on the six-vertex primal graph and Dirac `C^4` on the hinge ring. They
use the same links, with `U_ab` transporting the fiber at `b` to the fiber at
`a`. Each vertex carries a Hermitian positive fiber metric `H_v`. The form is

```
<phi, Delta phi> = sum_e w_e/2 [ |phi_b - U_ab^{-1} phi_a|^2_{H_b} + |phi_a - U_ab phi_b|^2_{H_a} ]
                 + m^2 sum_v |phi_v|^2_{H_v}
```

It has the following properties.

- `Delta` is Hermitian and positive definite for `m > 0`.
- At `m = 0` its kernel is the covariantly constant sections.
- Under `U_ab -> g_a U_ab g_b^{-1}` and `H_v -> g_v^{-dagger} H_v g_v^{-1}`,
  with any `g_v` in `SL(2,C)` including boosts, `Delta` changes by the
  congruence `G^{-dagger} Delta G^{-1}`.
- The two halves of an edge term agree when the link is `H`-isometric. The
  `symmetric` average does not depend on edge orientation. With `H = I` and
  `SU(2)` links it reduces to the usual covariant Laplacian
  `sum |phi_b - U^{-1} phi_a|^2`.
- A boost holonomy preserves no positive metric. This is why the metric is a
  field `H_v` that transforms, and not a fixed `I`.

`fiber_metric_from_normal(N) = N^0 I - N.sigma` gives the metric of a future
timelike observer `N`. It transforms correctly when `N` is moved by
`lorentz_from_sl2c`. The Dirac analogue is `dirac_fiber_metric(N) =
gamma_0 N-slash`. The invariant Dirac adjoint `gamma_0` is indefinite, so
positivity costs an observer.

## Focusing operator and its reading

The focusing operator is `F = Delta - K` with `K = diag(k_v H_v)`. It
transforms by the same congruence as `Delta` only because `K_v` is
proportional to `H_v`. A fixed `K = k I` gives frame-dependent determinants;
this is tested as a negative control.

The package uses the complex-boson convention. The density
`exp(-phi^dagger Delta phi)` has covariance `Sigma = Delta^{-1}`. Write
`Delta = L L^dagger`. Then

```
Phi = L^{-1} F L^{-dagger} = I - Sigma^{1/2} K Sigma^{1/2}
E[exp(phi^dagger K phi)] = det(Delta)/det(F) = det(Phi)^{-1}     (finite iff F > 0)
```

- The exponent is `-1`, not `-1/2`. The real-boson form `F_R = Sigma_R^{-1}/2
  - K_R` with reading `det(Phi_R)^{-1/2}` is the realification of this one.
  `det Phi_R = (det Phi)^2`, and the Morse index doubles.
- The complex reading needs no branch choice. Its analytic continuation has
  sign `(-1)^{n_-}`.

`focusing_analysis` returns the following:

- admissibility (`F > 0`);
- the Morse index `n_-` and the nullity;
- `log|det Phi|` and `sign det Phi = (-1)^{n_-}`;
- the reading, which is `inf` when the operator is not admissible, and its
  continuation.

`critical_couplings` solves `K_1 x = mu Delta x`. For `F(kappa) = Delta -
kappa K_1` the index is the number of `kappa_j = 1/mu_j` below `kappa`, and
`det Phi(kappa) = prod (1 - kappa mu_j)`.

### Graded weight

`graded_weight` returns `W = det(D)/det(F)` for one complex fermion and one
complex boson, without normalization. `relative_graded_weight` divides two
unnormalized weights, so a single reference configuration normalizes both
factors. The expression `(det D/det D_0) det(Phi)^{-1}` mixes references
unless `D_0 = D`, because `Phi` is normalized by the boson's own `Delta`.

### Curvature source (Tier C)

The glued pair has no closed interior hinge, so deficits are supplied.
`vertex_curvature_from_triangles` spreads each triangle charge `q_t` (for
example `A_t epsilon_t`) equally over its three vertices:
`k_v = kappa sum_{t containing v} q_t / 3`. The complex has 16 triangles.

## Null hinges

A null hinge has a holonomy that is a null rotation, `U = exp(s/2 l e) = I +
(s/2) l e` with `l^2 = 0` and `l.e = 0`. In this frame `l = n_+ =
(gamma_0 + gamma_3)/sqrt 2` and `e = gamma_1`.

- The generator is nilpotent and `U` is unipotent. `det(I - U) = 0` for every
  `s`.
- Every `U` with `s != 0` is conjugate to every other. Any class function of
  `U` is therefore constant in `s`. That includes the fermion ring and graph
  determinants, which are tested to equal their flat values.
- A null triangle has zero area. `NullHinge` is kept apart from
  `ReggeHinge`, which requires a positive area and contributes `A epsilon`.
  `ReggeHinge` still rejects `kind="parabolic"`.

Two detectors carry frame data and see `s`. Both are invariant under the
joint transformation of the holonomy and the frame data.

| Detector | Value in the reference frame | Frame dependence |
| --- | --- | --- |
| `holonomy_metric_defect(U, H) = tr(H^{-1}(U-I)^dagger H (U-I))` | `s^2` for the rest observer | `s^2 e^{-2 eta}` for an observer boosted by `eta` along `l` |
| `directed_two_site_determinant` with `C_1 = gamma_1 + n_-`, `C_2 = gamma_1`, diagonal `2I` | `(25 + 4s)^2 = (25 + 8 tau)^2` with `tau = s/2` | needs `U` and `C_i` transformed together |

The *Shear Clocks* paper states `(9 - 8 tau)^2` for the second detector in
signature `(3,1)`. The test reproduces that value after the map `gamma ->
i gamma`. The repo's `(+---)` value differs because `gamma_1^2 = -1` here:
the flat values are 625 and 81.

## Boson hinge ring

`boson_hinge_ring` is the boson partner of `hinge_link_dirac`. It uses the
same ring, the same closing-link holonomy and the same mass, with the metric
`dirac_fiber_metric(observer)` at every site.

| Kind | Fermion obstruction `det(I-U)` | Boson Laplacian |
| --- | --- | --- |
| elliptic | `16 sin^4(delta/4)` | `det Delta = (2cosh(n a) - 2cos(delta/2))^4` with `cosh a = 1 + m^2/2`; at `m = 0` this is `det(I-U)^2` |
| hyperbolic | `16 sinh^4(delta/4)` | no `H`-isometric observer exists; the gap and the defect are reported |
| parabolic | `0` for all `s` | massless: zero mode for all `s`. Massive, fixed observer: grows with `s`. Boosting the observer by `eta` along `l` equals rescaling `s -> e^{-eta} s` |

## Evidence boundary

- Exact (Tier A): the operator identities, covariance, the Morse and sign
  counts, the reading as a Gaussian moment, realification, and the null-hinge
  invisibility and detector invariance.
- Model (Tier C): triangle charges as the source of `K`, the boson ring
  comparison, and the choice of observer field `H_v`.
- Nothing here derives a matter action, a spin-foam measure, or a continuum
  focusing equation.

## Conceptual bridge to the orientation gate (not tested)

The *Shear Clocks* result relates Morse-index parity to the sign of a formal
determinant. It is not an explanation of this repository's open orientation
gate. That gate is derived CH node tensors plus joint convergence in the
representation and noncompact regulators. Admissibility of a Gaussian
weight does not bear on it.

- The orientation branch matrix `A_{sigma1 sigma2}` is a `2x2` complex
  overlap. It is not a Hermitian form, so it has no inertia to count.
- A later bridge would need a real quadratic form built from the same
  reconstructed geometry, for example the focusing operator with deficits
  from `reconstruct_geometry` on a refined complex. It would then ask whether
  the sign of `det Phi` correlates with the branch structure.
- That is a hypothesis to test once the CH gate is closed. It is not a
  current result.

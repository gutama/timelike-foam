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

The glued pair has no closed interior hinge, so deficits are supplied there.
The closed hinge below derives them from edge data instead.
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

## Closed hinge: the hinge star

`hinge_star.py` closes the cycle that the two-vertex pair leaves open. The
`n >= 3` simplices are `sigma_i = (0, 1, 2, a_i, a_{i+1})`. Each consecutive
pair shares the timelike tetrahedron `tau_i = (0, 1, 2, a_{i+1})`, so each
pair is an instance of the paper's carrier. The triangle `(0, 1, 2)` is then
interior. The complex has `n+3` vertices, `4n+3` edges, `6n+1` triangles,
`4n` tetrahedra and Euler characteristic 1.

Everything below is derived from the signed squared edge lengths, using the
existing reconstruction:

- **Simplices and gluing.** Each simplex is rebuilt in its own frame, and
  every shared tetrahedron is checked for shape matching.
- **Deficit.** The interior dihedral angles at the hinge are the angles
  between apex directions in the spacelike plane normal to the timelike
  hinge. The deficit is `epsilon = 2 pi - sum theta_i`.
- **Holonomy.** Develop `sigma_1 ... sigma_{n-1}` into the frame of
  `sigma_0`, then align `sigma_0` across the last shared tetrahedron. The
  resulting Poincare map fixes the hinge pointwise and rotates the oriented
  normal plane by `-epsilon`. All alignments are proper and orthochronous.
- **Spin lift.** The Dirac lift that is continuous from the flat star has
  eigenphases `+-epsilon/2` and obstruction `16 sin^4(epsilon/4)`.

`conical_hinge_star_edges` generates consistent edge data with a chosen
deficit, by cutting a wedge out of a cone. The reconstruction sees only the
numbers, and the tests recover the target deficit to `1e-11` for
`n = 3 ... 6`.

### Focusing on the dual ring (Tier C)

Matter sits on the dual ring: the sites are the simplices and the links are
the shared tetrahedra. Transport around a hinge needs this carrier, because a
primal vertex on the hinge has no unambiguous frame.

- **Links.** All links are the identity in developed gauge, except the
  closing link, which carries the derived spin holonomy.
- **Fiber metric.** It is built from a timelike observer in the hinge plane.
  The holonomy preserves this observer, so the links are `H`-isometric.
- **Source.** Each site gets `k = kappa A epsilon / n`.

With these choices `F` splits into twisted rings, which gives closed forms:

- `Phi` has eigenvalues `1 - k/lambda_j`, each four-fold, with
  `lambda_j = m^2 + 2 - 2 cos((2 pi j + epsilon/2)/n)`. The Morse index is
  therefore a multiple of 4.
- The operator is admissible exactly when
  `kappa A epsilon / n < m^2 + 4 sin^2(epsilon/(4n))`.
- The fermion ring determinant equals `hinge_link_dirac(epsilon)`, and the
  boson determinant equals `elliptic_boson_ring_determinant(epsilon)`. The
  supplied-deficit ring models are recovered from geometry.

The source grows linearly in `epsilon`, while the holonomy raises the ring
spectrum quadratically, so the outcome depends on the parameters.

| Parameters (`n = 3`, `A = 0.285`) | Where the operator is not admissible |
| --- | --- |
| `m = 0`, `kappa = 1` | `0 < epsilon < 3.520`: any positive deficit at first, then admissible again |
| `m = 0.25`, `kappa = 1` | a window `0.888 < epsilon < 2.593`, admissible on both sides |
| `m = 0.3`, `kappa = 2` | `epsilon > 0.5119` (`critical_hinge_deficit`) |
| `m = 0.3`, `kappa = 1` | nowhere |

The tests build geometries at 0.97, 1.00 and 1.03 times the critical deficit.
They confirm admissible, nullity 4, and Morse index 4 respectively. A
negative deficit (angle excess) defocuses.

These numbers are outputs of the model, not physics claims. The placement on
the dual ring, the even split of `A epsilon` over the sites, and the observer
field are choices. Only timelike (elliptic) hinges are handled. Spacelike
hinges, with boost holonomy and mixed dihedral angles, are not.

**Convention note.** For timelike facets, `LorentzianSimplex.dihedral_angle`
returns the angle between the outward normals, which is `pi` minus the
interior Regge angle. A test pins this relation. The function is not changed
here because nothing else in the package uses it.

## Evidence boundary

- Exact (Tier A): the operator identities, covariance, the Morse and sign
  counts, the reading as a Gaussian moment, realification, and the null-hinge
  invisibility and detector invariance. Also the hinge-star reconstruction:
  the derived deficit, the holonomy and its spin lift.
- Model (Tier C): triangle charges as the source of `K`, the boson ring
  comparison, the choice of observer field `H_v`, and dual-ring matter on the
  hinge star together with its admissibility windows.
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

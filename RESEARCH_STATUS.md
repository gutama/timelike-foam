# Research status

## Tier A: exact finite identities

- The shared tetrahedron has explicit incoming/outgoing boundary roles and an
  inverse-Gram resolution of identity.
- `SL(2,C)` Hermitian-matrix transport and the independent `Cl(1,3)` versor
  sandwich give the same proper orthochronous Lorentz matrix.
- Tetrad area blades are simple; Lorentz transformations preserve their scalar
  invariants.
- Ten signed squared edge lengths reconstruct a generic Lorentzian four-simplex
  exactly up to Poincare gauge and the selected parity branch when the edge Gram
  inertia is `(1,3,0)`. Null boundary subsimplices are rejected by default.
- A reconstructed two-simplex pair imposes all four shared-triangle metrics,
  checks the six independent shared edges, and aligns the common timelike
  tetrahedron with opposite apex sides.
- General simple and loxodromic bivector exponentials/logarithms reconstruct one
  another on the validated principal branch.
- SU(2) recoupling obeys half-integer admissibility. The cycle-space 15j equals
  the independent ten-index contraction at tested spins.
- Finite graph Grassmann integration gives `Z=det(D)`; the graph Dirac operator
  is gauge covariant and its determinant is gauge invariant.
- Disconnected matter graphs factorize exactly.
- The K5 tensor contraction agrees with an independent einsum path.
- The elliptic spin-holonomy obstruction is
  `det(I-U_spin)=16 sin(deficit/4)^4` in the stated Dirac convention.
- `CW(E,B)` graded PBW multiplication, `osp(E,B)` quadratics, Theorem 3.5
  Gaussian positivity, `Cl_kappa` three-geometry rotors/Wick duality, Bargmann
  Witt pairs (including `H(n_+/sqrt(2)) = f^dagger f = J f`, approached linearly by `dirac_fiber_metric`), and the
  unified spacetime tetrahedron across spacelike (`kappa>0`), null (`kappa=0`),
  and timelike (`kappa<0`) geometries (closure, `-B_f^2 = Q_kappa`, all-three
  signed-length reconstruction, `O(c^-2)` contraction, `g_kappa` and 4-face CW
  closure, and Lieb's `pi`-flux rule on the tetrahedral 4-cycle) hold as exact
  finite algebra (see [SPACETIME_TETRAHEDRON.md](docs/SPACETIME_TETRAHEDRON.md)).
- Finite-dimensional four-face closure invariants (`closure_invariants.py`) and
  coherent harmonic intertwiners (`coherent_intertwiners.py`) hold as exact
  finite algebra across all three geometries: per-face harmonic states match
  exact `SU(2)` Livine-Speziale recoupling at `kappa > 0`
  (at integer spins, with the separate unitary layer supporting half-integer
  spins and `4^{-l}` broken-closure suppression),
  Krein projection on `Inv_{kappa < 0}` is strictly positive definite yet
  bounded by the compact Wick spectral ceiling `<= 1 + 1/l`, and the reference
  coherent scan has `O(c^{-2})` distance to `Inv_0^lim` (see
  [CLOSURE_INVARIANTS.md](docs/CLOSURE_INVARIANTS.md) and
  [COHERENT_INTERTWINERS.md](docs/COHERENT_INTERTWINERS.md)).
- The unified spacetime four-simplex (`spacetime_four_simplex.py`) and upgraded
  `LorentzianSimplex` (`reconstruction.py`) verify all four simple-blade grades
  (`Cl_kappa(4)` edges, triangle 2-blades, oriented facet 3-blades, and 4-volume
  blade), exact-sign signature classification with scale-invariant causal checks,
  translation-invariant flat-face FTGC identities (`sum V_a = 0` and
  `sum (x_a + t) ^ V_a = 4 W`, including on null facets), `partial^2 = 0`
  parent-signed boundary cancellation, the exact analytic 4D Euclidean &
  Lorentzian Schlafli identity across all wedge types (with branch-validated FD
  cross-checks), signed-length reconstruction across all three 4D inertias
  (rejecting unresolved near-zero eigenvalues explicitly), 6-plane rotors with
  shear-invariant Carroll `kappa = 0` conormal/radical orientation, Wick
  duality, `O(c^-2)` contraction, 4D `CW(E,B)` `g_kappa^(4)` (volume-preserving
  connected `iso(3)` subgroup at `kappa = 0`, both Casimirs, 5D `Cl(1,4)`
  Bargmann lift) and 5-facet closure algebras, and `K_5` 4-cycle reflection
  positivity (see
  [SPACETIME_FOUR_SIMPLEX.md](docs/SPACETIME_FOUR_SIMPLEX.md)).
- The three-geometry hinge star (`hinge_backreaction.py`) extends signed-length
  reconstruction, derived deficits, `g_kappa` Poincare holonomies, continuous
  Dirac spin lifts, and `H(N)` fiber isometry across Euclidean (`kappa > 0`),
  Carroll-null (`kappa = 0`), and Lorentzian (`kappa < 0`) geometries, and
  establishes the intrinsic `kappa = 0` Carroll dihedrals, exact analytic 4D
  Carroll Schlafli identity (`sum A_t^{Car} dTheta_t^{Car} == 0` across
  all-spacelike and vertical-null topologies), `ISO(3)` Carroll-shear
  invariance of the bare Carroll sum, degree-`+1` radical rescaling
  homogeneity, and `O(|kappa|)` convergence of `I_grav^{HS}(kappa) / sqrt(|kappa|)`
  to the finite Carroll Regge-Hartle-Sorkin action `I_Car^{HS}` from both signs
  (see [HINGE_STAR_BACKREACTION.md](docs/HINGE_STAR_BACKREACTION.md)).
- The Euclidean 1-to-5 subdivision benchmark varies five genuinely interior
  edge squares with fixed outer boundary. It checks the flat vacuum family,
  four vertex-displacement Hessian null modes, the remaining negative
  Euclidean vacuum mode, and the ten hinge holonomies on one shared dual K5.
  A specified symmetric graph-fermion and focusing-boson action has a curved
  regular-boundary stationary root satisfying all five interior equations
  (see [BULK_REGGE_ONE_TO_FIVE.md](docs/BULK_REGGE_ONE_TO_FIVE.md)).
- General finite 4D complexes (`simplicial_complex.py`, `bulk_geometry.py`,
  `bulk_connection.py`) carry exact incidence checks, exact displacement
  Jacobians, the three-geometry Regge action with its exact Schlaefli
  gradient, the interior Carroll Schlaefli cancellation (residual `1.3e-15`
  on the Carroll `1-to-5` solution), the `O(c^-2)` Regge contraction, and one
  shared spin connection whose hinge-holonomy commutators scale as the squared
  deficit (see
  [BULK_GRAVITATIONAL_DYNAMICS.md](docs/BULK_GRAVITATIONAL_DYNAMICS.md)).

## Tier B: controlled truncations

- [Effective spin foams](docs/EFFECTIVE_SPIN_FOAMS.md) replace the EPRL
  vertex by the area Regge action with Gaussian gluing. On Delta3 at gamma = 0.1
  and labels 300 and 1000, the real mean differs from the classical
  deficit by at most 0.46% at alpha = 1 and 2.66% at alpha = 6.
  Smaller areas show larger deviations from the quadratic formula.
  Curved amplitudes
  lose coherence once gamma|eps|sqrt(j) exceeds about 14 to 16, or
  |eps|sqrt(gamma n) exceeds about 8 to 9, at alpha = 1. The quantum spread
  of the timelike deficit is 0.37 sqrt(alpha gamma/a) on the reference shape.
  That coefficient is specific to Delta3. On [refined complexes](docs/EFFECTIVE_REFINEMENT.md)
  the spread keeps the 1/sqrt(a) scaling but gains a gamma-independent
  length-Regge part, and no alpha gamma restores the Delta3 value on the 72
  complexes tested.
  The width constant and causally irregular configurations remain open.
- [Effective spin foam cosmology](docs/EFFECTIVE_COSMOLOGY.md) recovers the
  classical neck in a closed 600-cell universe. At equal heights the continuous
  one-loop volume stabilizes with time refinement. The discrete one-step sum
  gains a second saddle above Λ(l₁² + l₂²)/2 = 65.285. At Λl₁² = 62, 15% growth
  in l² and Λℓ_P² = 20, the sum-to-integral magnitude ratio is 114.20 with the
  published measure and 12.38 with the height measure. Longer discrete chains
  are sensitive to the integration window. Quantum bounces remain untested.
- [Dust in the effective cosmology](docs/EFFECTIVE_DUST_COSMOLOGY.md) gives the
  closed universe a big bang and a big crunch. The finite-step one-loop
  prefactor remains nonzero at zero size. The two-step endpoint ratio depends
  on the middle-slice measure and integration window. Discrete
  areas add false solutions when the mean step size is below 2.0% of the largest
  size, for any ℓ_P. Long discrete chains and irregular light cones are untested.
- [Adaptive refinement](docs/ADAPTIVE_COSMOLOGY.md) raises the speed from
  62.2% to 97.7% of GR at 3% of the GR maximum dust radius. The vacuum
  example at √Λ a = 10 has the same source. The [paper](paper/discrete_area_cosmology/README.md)
  tests a level-3 shell with two collective area spacings at identical
  boundaries. Extrapolation to zero radius and amplitudes across mesh
  changes remain open.
- [The area step](docs/AREA_STEP.md) of the total is ℓ_P² at every refinement
  level if faces carry independent quanta, as the model assumes. The reduced
  sum is uniform only if single faces spread by 0.7 to 0.9 steps. [The gluing
  term](docs/GLUING_SPREAD.md) gives that spread on the 600-cell once αγ a
  exceeds about 83 to 146 (a in ℓ_P²) at 25% growth. With [dust moving freely
  through the simplices](docs/DUST_COUPLING.md) it suppresses the slow false
  solution for long steps near the onset size, but not for short steps or far
  below the onset. Refined slices, chains of steps with free slices and a sum
  over all faces remain open.

- [Three four-simplices around one internal triangle](docs/DELTA3_PHASE.md)
  reproduce the Regge phase difference and boundary response on a selected
  Euclidean EPRL branch. Both curved examples fail the internal spin-step
  stationarity test. The [finite-spin sum](docs/DELTA3_INTEGRALS.md)
  contracts the internal intertwiners and includes every allowed spin.
  Cancellation weakens from J = 56 to 84 on all four fixed-spin boundaries.
  With an [extrinsic-curvature packet](docs/DELTA3_PACKET.md), this rebound
  survives only on UUU. At J = 112 both neighboring phases are within
  0.060 rad of the signed Regge step. Resolving
  [each orientation](docs/DELTA3_ORIENTATIONS.md) up to J = 196 shows all 64
  triples approaching their stationary phases with errors falling like 1/J.
  Their magnitudes agree within 3.5% and fall as J^-29.9, close to the counted
  J^-30. The magnitude discrepancy is an O(1/J) prefactor tilt in the
  internal spin, since [derived](docs/DELTA3_TILT.md). The
  [full spin sum](docs/DELTA3_SPIN_SUM.md) decays exponentially with J at
  fixed deficit, at the rate given by complex critical points. A deficit
  survives only up to about 4/J^(1/2) in this Euclidean gamma = 1/2 test.
  At [other gamma](docs/DELTA3_GAMMA.md) the bound is about
  2/(gamma J^(1/2)).

- `D_k+` and `D_k-` are finite sections; algebra/Casimir residuals are measured
  away from their cutoff boundaries.
- `C_s^epsilon` is a symmetric finite section with explicit boundary defects,
  parity, Plancherel density, `s_max`, and quadrature order.
- The Lorentzian EPRL engine truncates the principal-series spin tower, radial
  integral, quadrature, and bulk `l` sums.
- One Lorentz integration is gauge-fixed, giving four `B4` boosters. Bulk labels
  incident to that node are pinned as required by this decomposition.
- Booster normalization, Speziale phases, complete low-spin tensors, and all
  five recoupling trees are cross-validated against pinned `sl2cfoam-next`
  commit `052e4346` built with `-DRHO_GJ`. The digest-protected archive contains
  full `j=1/2` and `j=1` vertices; live production validation runs in CI.
- CH K5 tensors and coefficient archives retain backend and regulator metadata.
- The shared timelike-node intertwiner channels are derived rather than
  supplied: the joint kernel of the retained total `SU(1,1)` generators and
  the eigenvalue-one eigenspace of the Cesaro-regulated stabilizer average
  agree with each other and with the paired construction at machine precision,
  and a covariant source glued in the derived basis reproduces the supplied
  amplitude exactly. The Cartan `sinh` shell average is retained as a measured
  non-convergent control: Howe-Moore matrix-coefficient decay is strictly
  infinite dimensional and absent from every finite unitary section.
- Unitary `SU(1,1)` discrete-series (`D_k^+/-`) coherent intertwiners for
  spacelike-faced timelike tetrahedra use exact analytic Perelomov overlaps
  without Hilbert-space truncation, selection rules, norm/observable rapidity
  tail bounds and grid refinement, and exact
  `SU(1,1)` closure identities, recovering hyperbolic dihedrals `|cosh eta| > 1`
  at `O(1/k)` while timelike/null faces (`C_s^epsilon`) remain open. Unitary
  `ISO(2)` Bargmann coherent intertwiners on `L^2(S^1)` recover all six
  transverse dot and chiral invariants at `O(1/sigma)` with exact closure and
  full canonical `ISO(2)` invariance (closed-form Tier A for 3-active-face
  triangles; converged linkage quadrature Tier B for regular 4-active-face
  tetrahedra; singular closure levels require a regulator; see
  [COHERENT_INTERTWINERS.md](docs/COHERENT_INTERTWINERS.md)).
- Five-facet boundary extraction (`SpacetimeFourSimplex.boundary_tetrahedra`,
  `four_simplex_coherent_boundary`) assigns quantum labels globally to the ten
  canonical simplex triangles, checks all ten shared-triangle area-squared and
  `partial^2 = 0` constraints, and separates exact finite CW harmonic closure
  (`cw_harmonic_evidence`) from unitary completeness (`unitary_complete`):
  Tier A for complete all-Euclidean or rigid-null boundaries, Tier B only when
  all five unitary intertwiners are resolved with at least one controlled
  truncation (e.g., `mixed_causal_reference_simplex()`), and explicitly Tier
  Open whenever any boundary facet lacks a continuous-series or null-face
  unitary intertwiner.
- The reduced coherent CH source retains coherent-state tail diagnostics and
  cutoff scans.
- A nondegenerate geometric four-simplex with one timelike and four spacelike
  tetrahedra supplies quantized `j={1,2,3}` boundary data for full coherent CH
  integration. Two independent numerical paths agree within reported errors in
  all six sheet channels; the immutable run retains exact conventions and seeds.
- The two-vertex accumulator sums representation sectors and complete shared
  intertwiner resolutions together. The EPRL control varies four spins
  independently; the timelike paired-CH adapter sums the equal-`k` diagonal
  with both nonorthogonal channels and the inverse Gram matrix. Shell L1,
  cancellation, tail, extrapolation, and independent regulator diagnostics are
  retained. No bundled run passes every shell and regulator test.

## Tier C: model-dependent constructions

- The graph determinant field equation is induced from `-log|det(D)|` on a fixed
  combinatorial carrier.
- Regge action plus graph determinant is a finite-complex effective model.
- Hinge-link spectral gaps and shared-hinge determinant interactions demonstrate
  a mechanism, not a derived continuum matter action.
- The classical invariant ray associated with `K=gamma L` is a bridge to the
  bivector plane; it is not the weak quantum simplicity condition itself.
- The boson focusing source uses supplied triangle charges and an observer
  fiber metric. The covariance, Morse-index, and Gaussian-moment identities
  are exact; the source map and the hinge-ring comparison are models (see
  [FOCUSING.md](docs/FOCUSING.md)).
- The four-simplex `K_5` matter probe (`four_simplex_matter_probe`) attaches
  Dirac fermions and `H(N)`-metric focusing bosons to the 10-edge `K_5`
  1-skeleton with one active elliptic, parabolic, or hyperbolic `Cl(1,3)` rotor
  holonomy and bridges the focusing operator to `CW(E,B)` Gaussian positivity.
- The coupled hinge-star backreaction model (`hinge_backreaction.py`) combines
  the Hartle-Sorkin gravitational action (and its intrinsic `kappa = 0` Carroll
  limit) with dual-ring Dirac fermions and `H(N)`-metric focusing bosons over
  all `n` independent rim edge squares, solving stationary configurations with
  and without matter, measuring matter-induced shifts in curvature, geometry,
  spin holonomy, focusing admissibility margin, and `CW(E,B)` Gaussian
  positivity, and contrasting controlled `O(c^-2)` Carroll contraction from both
  signs against the collapse or destabilization of the naive unrescaled limit
  (see [HINGE_STAR_BACKREACTION.md](docs/HINGE_STAR_BACKREACTION.md)).
- Coupled bulk dynamics on finite complexes (`bulk_matter.py`,
  `bulk_dynamics.py`) solves unrestricted or explicitly constrained interior
  equations with dual-step certification. Results, all in
  `examples/bulk_dynamics_ledger.json`:
  - the asymmetric Euclidean `1-to-5` root has a split lifted spectrum and
    nonzero displacement/bulk mixing;
  - mixed-causal Lorentzian `2-to-4`, and `1-to-5` with the interior vertex
    pinned, have both deficit types on `1-to-5`;
  - the Carroll `1-to-5` root has three exact spatial zero modes;
  - controlled `O(c^-2)` contraction from both signs is found on the full
    `2-to-4` branch and on the constrained `1-to-5` family; unrestricted
    finite-kappa `1-to-5` attempts are recorded separately. Controlled and
    naive solves use matched initialization and iteration budgets;
  - two fermion discretizations are compared;
  - the fixed-boundary `1-to-5`, `1-to-9`, `1-to-13` ladder has bulk counts
    `(1, 2, 3)` and displacement ranks `(4, 8, 12)`.

  The matter model, the roots and the spectra are model evidence (see
  [BULK_GRAVITATIONAL_DYNAMICS.md](docs/BULK_GRAVITATIONAL_DYNAMICS.md)).

## Open research gates

- The Poincare sphere scaffold (`poincare_sphere.py`) has exact sector and
  determinant identities on two fixed quotient graphs. Still open: an
  equivariant refinement ladder, the twisted cellular chain complex and its
  Reidemeister torsion compared with the determinant ratios, a spin-structure
  Dirac operator, and a four-dimensional spin-foam coupling. The 3D
  Turaev-Viro spin foam on `Sigma(2,3,5)` is now computed exactly and
  resolved into the flat sectors; the matter coupling to it is a model
  choice (see [POINCARE_SPHERE_SECTORS.md](docs/POINCARE_SPHERE_SECTORS.md)
  and [POINCARE_SPIN_FOAM.md](docs/POINCARE_SPIN_FOAM.md)).
- The bulk benchmark now covers nonsymmetric coupled solutions, Lorentzian
  shared transport, and the intrinsic clocked Carroll limit on general finite
  complexes. Still open:
  - free-vertex stationary points on the mixed-causal Lorentzian `1-to-5` and
    the nested Euclidean levels, whose free solves do not certify;
  - the Lorentzian refinement ladder;
  - the response to boundary data;
  - any refinement or continuum statement.

- Resolve the noncompact rapidity tail and gauge-fixed-node stability of the
  mixed-causal CH coefficient beyond the present `R=1` reference.
- Cross-validate mixed-causal full CH coefficients against a convention-exact
  independent production implementation; the pinned public critical-point code
  does not calculate nonperturbative coefficients.
- Extend the full-integral benchmark from achronal/heterochronal interfaces to
  orthochronal and distributional continuous-series parachronal faces.
- Derive the per-vertex K5 CH node tensors, including the transverse `SL(2,C)`
  boost directions and generic four-label recoupling, from the regulated group
  integral. The shared-node paired intertwiner projector is now derived, but
  the K5 network tensors remain supplied finite tensors.
- Extend the timelike CH internal sum from the equal-`k` paired-discrete slice
  to four independent discrete/mixed face labels and normalized full-vertex
  SU(1,1) recoupling tensors.
- Establish joint representation, noncompact, principal-series, quadrature,
  and finite-section convergence for a physical two-vertex amplitude. The
  current shell and regulator flags are diagnostics, not an infinite-sum proof.
- Derive the matched signed-length geometry from stationary CH/EPRL boundary
  bivectors and intertwiners rather than supplying Regge edge data directly.
- Derive a simplicial Dirac operator, measure, and torsion coupling from the same
  discrete tetrad/connection data, not only the shared combinatorial carrier.
- Establish refinement/coarse-graining behavior. No continuum, anomaly,
  renormalization, or phenomenological claim is made by this package.

# Changelog

## Unreleased

- Summed the Δ₃ amplitude over its internal spin and predicted the result from
  complex critical points of all 64 orientation triples
  (`examples/delta3_spin_sum.py`, `docs/DELTA3_SPIN_SUM.md`). Curved boundary
  data are suppressed exponentially in J. Repeated at γ = 1/5, 1/3 and 3/5
  (`examples/delta3_gamma.py`, `docs/DELTA3_GAMMA.md`), where the gravitational
  decay rate scales as (γε)².
- Added a [closed 600-cell cosmology](docs/EFFECTIVE_COSMOLOGY.md) with
  classical and one-loop refinement through 32 time steps. The solver checks
  positive lengths and the requested branch, and retains Λ and winding for
  slice shifts. The [benchmark](examples/effective_cosmology_benchmark.json)
  compares the published shell measure with a height measure. Both give the
  same finite-step threshold for a second saddle and very different amplitudes.
- Added [dust](docs/EFFECTIVE_DUST_COSMOLOGY.md) to the closed 600-cell
  cosmology (`effective_dust_cosmology.py`), with classical evolution from the
  big bang, one-step discrete sums, one-loop amplitudes and two-step endpoint
  integrals. The solver checks for a resolved recollapse. Added a combined
  [Λ and dust paper](paper/discrete_area_cosmology/README.md). `shell` and `step_sum` accept a dust mass.
- Added [adaptive spatial refinement](docs/ADAPTIVE_COSMOLOGY.md) of the closed
  cosmology (`adaptive_cosmology.py`), with refined 600-cells of up to 307,200
  tetrahedra, a rule for switching between them, and discrete one-step sums for
  two scalings of the area step. A mesh past its turning point is no longer
  selected with zero speed, and the dust time is integrated between switches.
- Added [the area step under refinement](docs/AREA_STEP.md) (`area_step.py`):
  independent face quanta give the total area a step of one Planck area at every
  level, with a quantified condition on the spread of single faces.
  `dust_step_sum` accepts a weight for each area step.
- Added [the spread from the gluing term](docs/GLUING_SPREAD.md)
  (`gluing_spread.py`): one 600-cell step cut into 2,400 four-simplices, the
  face area above which label sums are smooth, and the damping of the slow
  false solution, which depends on the dust discretization. Exact one-label
  sums on the 5-cell check the prediction.
- Added [dust moving freely through the 4-simplices](docs/DUST_COUPLING.md)
  (`path_lengths` and the `dust` option of `GluedSlab`). It leaves no averaging
  weights, and shows when the gluing term suppresses the false solution.
- Added `effective_refinement.py`: refinement of curved effective spin foams
  (1-to-5 moves and cut hinges on Delta3) with every bulk area integrated at
  quadratic order, including the curvature of the metric surface in area
  space, dynamical area-weighted coarse deficits on cut hinges, and direct
  sums over all bulk area labels with a stated regulator and tangent-ellipsoid
  clipping guard. The Delta3 deficit spread 0.37 sqrt(gamma/a) does not
  survive: interior edges add a gamma-independent length-Regge part that
  running alpha gamma cannot remove. Ledger (including `worst_condition`) in
  `examples/effective_refinement_benchmark.json`, write-up in
  [EFFECTIVE_REFINEMENT.md](docs/EFFECTIVE_REFINEMENT.md), and a new section,
  abstract and verdict in the effective spin foam manuscript.
- Derived the O(1/J) neighbor tilt of the Δ₃ amplitude from the next order of
  stationary phase (`examples/delta3_tilt.py`, `docs/DELTA3_TILT.md`), with
  third derivatives of the coherent action, a packet-width scan and a
  measurement of spectral overlap in the orientation split.
- Added the manuscript *Curvature in Lorentzian Effective Spin Foams*
  (`paper/effective_spin_foams/`), with an α = 6 supplementary ledger at the
  published gluing width and figures drawn from both ledgers. Revised after
  review: closed form of the one-hinge sum (`one_hinge_gaussian`), exact sums
  around Lorentzian spacelike hinges on Δ₃, corrected window constants
  (the earlier pooled fits included truncated and large-u rows), the
  pencil form of the non-metric suppression, a measure-power option, and an
  adaptive area-length inversion with a local Jacobian check. Added
  matched-interval timelike spectra, 8/10/12/14-width convergence checks
  for the spread, bounded tolerances for cancellation-sensitive ratios,
  and a verification command for the supplementary ledger.
- Added `poincare_spin_foam.py`: the Turaev-Viro (3D `SU(2)` BF) spin foam on
  a five-tetrahedron triangulation of `Sigma(2,3,5)` from the 600-cell,
  checked against the Reshetikhin-Turaev invariant from the `E8` and Seifert
  surgery presentations; a large-`r` fit that resolves the amplitude into the
  two irreducible flat sectors at their Chern-Simons phases; and a Tier C
  coupling of the twisted matter determinants to the sector amplitudes. See
  [POINCARE_SPIN_FOAM.md](docs/POINCARE_SPIN_FOAM.md).
- Added `branch_regulator_scan.py` and the `timelike-foam-branch-scan` CLI: the
  branch-resolved two-vertex matrix `A[sigma_L, sigma_R]` summed over equal-`k`
  paired CH shells with the exact finite-section Gram inverse, with the
  SU(1,1) section cutoff removed by two independent routes (Richardson in
  `1/N` and a direct section-free limit) and the shell cutoff removed to
  `k_max = 48`. Scale-free branch observables converge in all four settings
  (fixed or area-scaled channel actions, face power `p = 0, 1`). No global
  orientation is selected; branch consistency is selected only for
  area-scaled actions, with measure-dependent strength. Ledger in
  `paper/data/branch_regulator_scan.json`, write-up in
  [BRANCH_REGULATOR_SCAN.md](docs/BRANCH_REGULATOR_SCAN.md), and a draft
  manuscript note in `paper/notes/branch_regulator_removal.md` (manuscript
  claims unchanged).
- Added `effective_spin_foam.py`: Euclidean and Lorentzian effective spin foams
  (area Regge action with Gaussian gluing) on any finite 4-complex, with a
  per-simplex area-to-length map, exact one-hinge sums (`one_hinge_sum`) and a
  quadratic mode analysis (`mode_analysis`). The benchmark
  `examples/effective_spin_foam_benchmark.py` scans Delta3 and the 1-to-5/9/13
  ladder; see `docs/EFFECTIVE_SPIN_FOAMS.md`.
- Added `poincare_sphere.py`, a scaffold for three experiments on the Poincare
  sphere `Sigma(2,3,5) = S^3/2I`: a binary polyhedral holonomy benchmark for
  `2T`, `2O`, `2I` (closure, presentation, Burnside character tables, flat
  `SU(2)` sector counts, Fintushel-Stern Chern-Simons invariants), and twisted
  boson and naive-Dirac determinants in the three flat sectors on the 600-cell
  and 120-cell quotients, with exact cover factorization, gauge invariance and
  Galois-conjugacy checks. See
  [POINCARE_SPHERE_SECTORS.md](docs/POINCARE_SPHERE_SECTORS.md).
- Added `hinge_backreaction.py`: three-geometry (`kappa > 0, = 0, < 0`) closed
  hinge star assembling `n >= 3` reconstructed `SpacetimeFourSimplex`es around
  an internal triangle hinge (`reconstruct_three_geometry_hinge_star`), deriving
  deficit angles, `g_kappa` Poincare holonomies, continuous Dirac spin lifts,
  and invariant `H(N)` fiber metrics directly from signed squared edge lengths;
  intrinsic `kappa = 0` Carroll dihedrals (`carroll_simplex_dihedrals`), exact
  analytic 4D Carroll Schlafli identity (`carroll_schlafli_variation`, with
  `ISO(3)` Carroll-shear invariance of the bare Carroll sum and degree-`+1`
  radical rescaling), cancellation-free rescaled boundary dihedrals
  (`rescaled_boundary_dihedral`), and the controlled Carroll Regge-Hartle-Sorkin
  limit; coupled gravitational-matter effective action with exact analytic
  gradients (`evaluate_hinge_backreaction_action`), damped-Newton stationary
  solver (`solve_stationary_hinge_star`), vacuum vs pure-fermion vs coupled
  backreaction comparison (`compare_vacuum_and_matter_hinge_star`), and
  controlled `O(c^-2)` vs naive unrescaled Carroll contraction studies
  (`scan_carroll_backreaction_contraction`), with tests, example script, and
  `HINGE_STAR_BACKREACTION.md`. Boundary dihedrals reuse the reference
  configuration's offset branch, so `Psi_b - Psi_bar_b` stays continuous at
  `kappa > 0` (`rescaled_boundary_dihedral` takes `branch=` and requires
  `hinge=` at `kappa > 0`); a naive solve that raises keeps its message in
  `failure_reason` and is labelled `unstable-naive-limit` only when it left the
  admissible domain (`HingeDomainError`), `solver-error` otherwise.
- Added `spacetime_four_simplex.py`: unified four-simplex (`SpacetimeFourSimplex`)
  across all three 4D geometries (`kappa > 0` Euclidean `Cl(0,4)`, `kappa = 0`
  Carroll-type degenerate null `Cl(0,3,1)` with volume-preserving connected
  `ISO(3)` subgroup and 5D `Cl(1,4)` Bargmann lift, and `kappa < 0` Lorentzian
  `Cl(1,3)`), bringing the four-simplex layer to parity with `SpacetimeTetrahedron`.
  Includes exact-sign `kappa` classification with Sylvester inertia and
  unit-signature conditioning, scale-invariant causal classification, all four
  simple-blade grades and translation-invariant flat-face FTGC identities
  (`sum V_a = 0`, `sum (x_a + t) ^ V_a = 4 W`, and `partial^2 = 0` parent-signed
  cancellation), exact analytic 4D Euclidean & Lorentzian Schlafli identity
  (`schlafli_variation`, with unit-free relative residuals alongside the
  area-valued absolute ones) with branch-validated FD cross-check, signed-length
  reconstruction across all three 4D inertias (rejecting unresolved near-zero
  eigenvalues explicitly, with `edge_gram_resolution` stating exactly which
  simplices round-trip through their edge squares), 6-plane rotors with shear-invariant `kappa = 0`
  conormal/radical orientation, Wick duality, `O(c^-2)` contraction scans,
  five-facet `SpacetimeTetrahedron` + coherent-intertwiner boundary assembly
  (`four_simplex_coherent_boundary`) with global 10-triangle quantum label
  consistency and separate CW harmonic vs unitary completeness/OPEN status,
  4D `CW(E,B)` `g_kappa^(4)` (with both Casimirs & 5D Bargmann lift) and
  five-facet closure algebras, massless-safe `K_5` Dirac/focusing/RP probes,
  example script, tests, and `SPACETIME_FOUR_SIMPLEX.md`.
- Fixed `LorentzianSimplex.dihedral_angle` in `reconstruction.py` for two
  timelike facets sharing a spacelike hinge (returning `kind="hyperbolic"`,
  `arccosh(|g|)`, `wedge_sign`, and `signed_schlafli_value` instead of clipping
  into `[-1, 1]` as elliptic), made triangle causal classification scale-invariant,
  added non-crashing `kind="null"` dihedrals, optional `facet_normal(..., allow_null=True)`,
  oriented facet 3-blades (`facet_trivector`), `four_volume_blade`, FTGC residuals,
  strictly validated normalized even spin-versor transport (`apply_lorentz_versor`),
  `to_spacetime_tetrahedra`, `facet_incidence_signs`, and
  `boundary_of_boundary_cancellation_residual`.
- Added `coherent_intertwiners.py`: coherent intertwiners peaked on classical
  tetrahedral geometry (`SpacetimeTetrahedron`) across spacelike (`kappa > 0`),
  null (`kappa = 0`), and timelike (`kappa < 0`) regimes. Includes exact
  per-face harmonic coherent states, the `g_kappa`-invariant Fischer/Krein
  metric `G_{F,kappa}` with log-scaled unit-curvature chiral transport,
  exact `SU(2)` Livine-Speziale recoupling projection (integer and
  half-integer spins), a finite-dimensional timelike witness that the dihedral
  spectrum stays compact (`[-1 - 1/l, 1]`), unitary infinite-dimensional `SU(1,1)` discrete-series (`D_k^+/-`)
  Conrady-Hnybida coherent intertwiners with rapidity tail bounds and a two-cutoff
  scan against `TimelikeIntertwinerBasis.paired_discrete_series` (whose paired
  moments grow with the cutoff, so the scan is Tier Open), unitary `ISO(2)`
  Bargmann (`L^2(S^1)`) coherent intertwiners with exact `R^2` closure, Bessel
  `SO(2)` averaging, and optional canonical null-boost gauge fixing, plus
  `O(c^-2)` contraction subspace-distance scans, tests, example script, and `COHERENT_INTERTWINERS.md`.
  Explicit resolution status, selection rules, norm/observable convergence
  checks, and regular-null-linkage restrictions prevent false finite norms.
- Added invariant states of the four-face closure constraints
  `G_a^tot |Psi> = 0` across spacelike, null, and timelike geometries: exact
  invariant spaces on harmonic face polynomials, the rescaling family
  `Inv_kappa = D(kappa) Inv_1`, the Wick map, and the null limit inside the
  possibly larger null invariant space. Added an exact rational sparse
  chiral null solver, rank-checked compact transport for nonzero kappa,
  analytic harmonic carriers and tensor contractions without dense Kronecker
  intermediates; validate all spin labels and numerical tolerances.
- Added `clifford_weyl.py` and `spacetime_tetrahedron.py`: exact graded PBW
  Clifford-Weyl algebra `CW(E,B)` (`ai.viXra:2611.0071`), three-geometries
  `Cl_kappa` rotors/Wick/Bargmann Witt pairs (`ai.viXra:2611.0066`, bridged to
  `(+---)` `dirac_fiber_metric`), and a unified spacetime tetrahedron across
  spacelike (`kappa>0`), null (`kappa=0`), and timelike (`kappa<0`) geometries
  with `sum B_f = 0`, `-B_f^2 = Q_kappa`, signed-length reconstruction across
  all three Minkowski inertias, simplex-facet extraction including null facets,
  `O(c^-2)` contraction, `CW` `g_kappa` and four-face closure algebras,
  focusing-to-Gaussian positivity bridge, `K_4` matter probes, and Lieb's
  `pi`-flux reflection positivity on the tetrahedral 4-cycle.
- Hardened Clifford-Weyl PBW validation, immutable cache data and coefficient
  summation; replaced factorial super-symmetrization with a memoized recurrence.
  Added scale-aware Gaussian diagnostics, exact-sign near-null classification,
  stable intrinsic tetrahedron invariants, frame validation, and an independent
  finite-action comparison of the combined CW generators with ambient rotors.
- Added the hinge star: `n` Lorentzian four-simplices around a closed timelike
  hinge, each adjacent pair being the two-vertex carrier. The deficit,
  Poincare holonomy and continuous spin lift are derived from edge data, and
  the focusing operator on the dual ring has a closed form with derived
  admissibility windows.
- Added a complex-boson focusing operator on the matter graph: an
  `H_v`-metric covariant Laplacian that keeps boosts and positivity,
  `F = Delta - K` with `K_v = k_v H_v`, Morse index, `det(Phi)^{-1}` reading,
  critical couplings, and a consistently normalized graded weight.
- Added null (parabolic) hinges, an `H`-metric holonomy defect, the directed
  two-site determinant in `(+---)`, and a boson companion to the hinge-link
  ring.

- Derived the shared timelike-node intertwiner channels from the regulated SU(1,1) stabilizer integral along two independent paths (joint-kernel SVD and Cesaro-regulated group average), with a measured non-convergent Cartan shell-average control and a gluing-compatible derived basis.

- Added simultaneous four-face representation and complete shared-intertwiner
  sums for two vertices, with four-spin EPRL and paired timelike-CH adapters.
- Added inverse-Gram channel-term ledgers, nested-shell L1/cancellation/tail
  diagnostics, Aitken estimates, independent regulator scans, a JSON CLI, and
  invariant/direct-sum regression tests.
- Added spectral reconstruction of generic nondegenerate Lorentzian
  four-simplices from ten signed squared edge lengths.
- Added hard shape matching for all four triangles of the shared timelike
  tetrahedron, with twelve triangle-metric and six independent-edge diagnostics.
- Added Poincare frame alignment with invariant, side-of-facet, and orientation
  diagnostics, and integrated the reconstructed pair into the research stack.
- Added a nondegenerate mixed-causal CH reference simplex with one timelike and
  four spacelike tetrahedra, ten spacelike triangles, and quantized `1:2:3`
  area labels.
- Added complete gauge-fixed coherent CH integration over four `SL(2,C)` and
  ten `CP1` variables, independent nested-QMC and product-rule estimators, a
  joint variance stress control, regulator scans, exact boundary invariants,
  a CLI, and a digest-protected six-channel Tier B reference run.

## 0.4.0 - 2026-07-15

- Matched EPRL booster Haar normalization and Speziale phases to a pinned
  `sl2cfoam-next` build using the package's `rho=gamma*j` convention.
- Added complete native vertex tensors and exact five-node recoupling-tree maps.
- Added a ctypes production adapter, digest-protected full low-spin references,
  native convergence comparisons, and live external-code CI.

## 0.3.0 - 2026-07-15

- Added NumPy `Cl(1,3)` and independently validated `SL(2,C)` Lorentz transport.
- Added Lorentzian simplex reconstruction, twistor fluxes, closure, and shape checks.
- Added continuous CH sections, Plancherel quadrature, K5 tensors, and archives.
- Added SU(2) recoupling, principal-series boosters, and a four-booster EPRL vertex.
- Added graph fermion determinants, cycle currents, and the induced field equation.
- Added Regge hinges, hinge-link spectra, two-hinge backreaction, and coupled actions.
- Added the end-to-end shared-complex CLI, 43-test suite, CI, and repository metadata.

## 0.2.0

- Added orientation branches, antipode controls, Haar-inversion null experiment,
  coefficient benchmarks, and cutoff extrapolation.

## 0.1.0

- Initial two-vertex timelike-tetrahedron gluing kernel.

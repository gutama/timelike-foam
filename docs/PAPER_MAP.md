# Paper-to-code map

## Matter-first dynamics (2606.0064)

- `lorentz.py`: `SL(2,C)`/spacetime-algebra transport and bivector logarithms.
- `reconstruction.py`: signed-length Lorentzian Gram reconstruction on both
  four-simplices, complete shared-tetrahedron metric matching, and frame
  alignment. See `LORENTZIAN_RECONSTRUCTION.md` for the classical/dynamical
  transfer boundary.
- `matter_graph.py`: graph Dirac determinant, cycle holonomies, propagator current,
  and induced stationarity equation.
- Evidence boundary: induced finite model; no Einstein continuum claim.

## Matter-first spin foams (2606.0074)

- `reconstruction.py`: simplicity invariant ray, closure/admissibility bridge,
  and shared shape checks.
- `recoupling.py`: four-valent intertwiners and 15j.
- `eprl.py` and `sl2cfoam.py`: certified principal-series generators, normalized
  and phased `B4`, complete four-booster tensors, exact tree changes, and pinned
  production-code validation.
- `ch.py`: discrete/continuous CH sectors and full K5 tensor contraction.
- `internal_sum.py`: simultaneous internal-face and shared-intertwiner sums,
  with separate representation-shell and backend-regulator convergence tests.

## Matter backreaction on hinges (2606.0077)

- `curvature.py`: Regge deficits, spin lifts, obstruction, hinge-link Dirac, and
  parity-odd plane pairing.
- `backreaction.py`: disconnected factorization, shared-hinge determinant
  interaction, and coupled finite effective action.

## Focusing operator and null hinges (Shear Clocks)

- `focusing.py`: `H_v`-metric covariant boson Laplacian, focusing operator
  `F = Delta - K` with `K_v = k_v H_v`, Morse index, `det(Phi)^{-1}` reading,
  critical couplings, graded fermion/boson weight, and the supplied-deficit
  vertex map.
- `curvature.py`: `NullHinge`, `holonomy_metric_defect`, the directed
  two-site determinant in `(+---)`, and `boson_hinge_ring`.
- `hinge_star.py`: `n` simplices around one interior timelike triangle. Each
  adjacent pair is the two-vertex carrier. The deficit, holonomy and spin
  lift are derived from edge data, and dual-ring focusing has a closed form.
- See `FOCUSING.md`. The orientation-gate bridge there is a hypothesis, not a
  result.

## Orientation continuation

- `orientation.py`, `branches.py`, and `null_controls.py`: physical boundary
  antipode, all four simplex branches, and the Haar-coordinate inversion null.
- `ch_benchmark.py`: a geometric mixed-causal four-simplex, all four free
  `SL(2,C)` and ten `CP1` integrals, independent QMC/product paths, and the
  uncertainty-bearing six-sheet-channel reference. It currently resolves
  implementation consistency, not a nonzero coefficient or rapidity tail.
- `benchmark.py` and `ch.py`: reduced-source controls, K5 tensor contraction,
  and external full-CH archives still needed before interpreting a nonzero
  orientation signal in the shared-tetrahedron basis.
- `internal_sum.py`: closes the finite summation-mechanics gate. Its timelike
  adapter is still the equal-`k` reduced-source slice, and its reference scans
  do not pass all regulator tests, so it does not close the dynamical
  orientation-selection gate.
- `sl2cfoam.py`: closes the analogous spacelike-EPRL low-spin validation gate;
  it does not substitute for mixed-causal full-CH coefficients.

## Clifford-Weyl algebra and three geometries (2611.0071, 2611.0066)

- `clifford_weyl.py`: exact graded PBW engine for `CW(E,B)`, super-symmetrization
  `Q` and symbol star product, `osp(E,B)` quadratics, graded Gaussian positivity
  (Theorem 3.5), `Cl_kappa` rotors and Wick rotation, Bargmann Witt pairs,
  Krein symmetry (bridged to `dirac_fiber_metric`), `PhaseSpaceKappa`, and
  finite Fock-space graded reflection positivity.
- `spacetime_tetrahedron.py`: unified spacetime tetrahedron across spacelike
  (`kappa > 0`), null (`kappa = 0`), and timelike (`kappa < 0`) geometries in
  `Cl(1,3)` and `CW(E,B)`, signed-length reconstruction across all three
  Minkowski inertias, simplex-facet extraction, `O(c^-2)` contraction, `K_4`
  Dirac/focusing probes, focusing-to-Gaussian positivity bridge, and Lieb's
  `pi`-flux rule on the tetrahedral 4-cycle. See `SPACETIME_TETRAHEDRON.md`.
- `closure_invariants.py`: invariant states of the four-face closure
  constraints across the three geometries: per-face chiral spin carriers,
  exact sparse rational null kernel, rank-checked rescaling family
  `D(kappa) Inv_1`, and the null limit.
  See `CLOSURE_INVARIANTS.md`.
- `coherent_intertwiners.py`: coherent intertwiners peaked on classical
  tetrahedral geometry across spacelike, null, and timelike regimes: CW
  harmonic Fischer/Krein projection (establishing the exact `SU(2)` match,
  finite-dimensional timelike compact dihedral spectrum, and `O(c^-2)` subspace distance),
  unitary `SU(2)` / `SU(1,1)` (`D_k^+/-`) / `ISO(2)` (`L^2(S^1)`) group
  averaging with selection rules and convergence diagnostics, and a two-cutoff
  scan against `TimelikeIntertwinerBasis.paired_discrete_series` (cutoff-divergent, Tier Open). Singular null closure
  levels and continuous-series coherent packets remain open.
  See `COHERENT_INTERTWINERS.md`.
- `spacetime_four_simplex.py`: unified four-simplex across Euclidean (`kappa > 0`),
  Carroll-type degenerate null (`kappa = 0`, volume-preserving connected `ISO(3)`
  subgroup with 5D `Cl(1,4)` Bargmann lift), and Lorentzian (`kappa < 0`,
  lossless bridge to `LorentzianSimplex`) geometries: exact-sign signature and
  scale-invariant causal checks, all four simple-blade grades, flat-face FTGC
  (`sum V_a = 0`, `sum (x_a + t) ^ V_a = 4 W`) and `partial^2 = 0` identities,
  exact analytic 4D Euclidean & Lorentzian Schlafli identity across all wedge
  types, all-three-inertia signed-length reconstruction, 6-plane rotors, Wick
  duality, `O(c^-2)` contraction, five-facet coherent intertwiner boundary
  assembly with global 10-triangle label consistency and explicit CW/unitary
  completeness tiers, 4D `CW(E,B)` `g_kappa^(4)` and 5-facet closure algebras,
  and massless-safe `K_5` matter/RP probes.
  See `SPACETIME_FOUR_SIMPLEX.md`.
- `hinge_backreaction.py`: three-geometry (`kappa > 0, = 0, < 0`) closed hinge
  star assembling `n >= 3` reconstructed `SpacetimeFourSimplex`es around an
  internal triangle hinge, deriving deficit, `g_kappa` Poincare holonomy,
  continuous Dirac spin lift, intrinsic `kappa = 0` Carroll dihedrals, the exact
  analytic 4D Carroll Schlafli identity, `ISO(3)` shear invariance of the bare
  Carroll sum, the controlled Carroll Regge-Hartle-Sorkin limit, coupled
  gravitational-matter effective action and stationary solutions over all `n`
  rim edge squares, matter-induced shifts in curvature/geometry/focusing, and
  controlled `O(c^-2)` vs naive unrescaled Carroll contractions.
  See `HINGE_STAR_BACKREACTION.md`.

## Clifford–Weyl dynamics of causal four-simplices

- [Manuscript source and independent verification](../paper/causal_four_simplex_dynamics/README.md):
  the intrinsic Carroll Schlaefli identity, rescaled gravitational action,
  twisted-ring spectra, weak-matter susceptibility, fourfold flux-curvature
  theorem, and local stationary contraction.
- `hinge_backreaction.py`: signed-edge reconstruction and effective
  boundary-rim stationary solver. The manuscript's standalone verifier
  instead evaluates the explicit local coordinate family, with no package
  import, and checks the committed numerical ledger.
- Evidence boundary: finite mixed boundary-value dynamics. The interior
  hinge is curved by varying boundary rim edges; the manuscript does not
  claim independent bulk equations or physical time evolution.


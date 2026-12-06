# Architecture

The package is organized around one transfer chain:

```text
SimplicialTwoVertexComplex
  |-- LorentzianSimplex / tetrads / area blades
  |-- CH and EPRL boundary representations
  |-- two-vertex inverse-Gram gluing
  |-- primal 1-skeleton graph Dirac determinant
  `-- triangle hinges / deficits / Regge action
```

## Modules

- `complex.py`: canonical pair of four-simplices sharing `(1,2,3,4)`, its
  vertices, edges, triangles, tetrahedra, boundary and cycle rank, plus the
  carrier-bound geometry-reconstruction entry point.
- `lorentz.py`: NumPy `Cl(1,3)`, `SL(2,C)` transport, versors, area blades,
  holonomies, and the `R=exp(-Omega/2)` curvature convention.
- `clifford_weyl.py`: exact PBW Clifford-Weyl algebra `CW(E,B)`, `osp(E,B)`
  quadratics, graded Gaussian positivity, three-geometries `Cl_kappa` rotors and
  Wick rotation, Bargmann null Witt pairs, Krein symmetry, `PhaseSpaceKappa`,
  and finite Fock-space graded reflections. It imports only `conventions` at
  load time; its two `(+---)` Dirac bridge methods import `curvature` lazily.
- `closure_invariants.py`: Schrodinger representation of the four-face closure
  algebra, analytic per-face chiral spin carriers `V_l(kappa)`, rank-checked
  compact transport, exact rational sparse `ISO(2)` kernel, tensor contraction
  into Cartesian coordinates, and the associated-graded null limit.
- `coherent_intertwiners.py`: coherent intertwiners peaked on classical
  tetrahedral geometry across all three causal regimes: exact per-face harmonic
  coherent states and Fischer/Krein projection onto `Inv_kappa` (with unit-
  curvature log-scaled chiral transport, `O(c^-2)` subspace-distance scan, and the finite-dimensional
  timelike compact-dihedral-spectrum witness), exact `SU(2)` Livine-Speziale recoupling,
  unitary `SU(1,1)` discrete-series (`D_k^+/-`) Conrady-Hnybida averaging with
  selection rules, rapidity tail bounds, refinement and a two-cutoff paired-CH scan,
  and unitary `ISO(2)` Bargmann induced-rep averaging (`L^2(S^1)`) on regular
  closure levels. Unresolved numerical estimates are explicitly flagged.
- `spacetime_four_simplex.py`: unified four-simplex across all three 4D
  geometries (Euclidean `kappa>0`, Carroll-type degenerate null `kappa=0` with
  volume-preserving connected `ISO(3)` subgroup and 5D `Cl(1,4)` Bargmann lift,
  Lorentzian `kappa<0`), exact-sign signature and scale-invariant causal checks,
  all four simple-blade grades and flat-face FTGC / `partial^2=0` identities,
  exact analytic 4D Euclidean & Lorentzian Schlafli identities with branch-validated
  FD cross-checks, signed-length reconstruction across all three inertias,
  6-plane rotors, Wick duality, `O(c^-2)` contraction, five-facet
  `SpacetimeTetrahedron` + coherent-intertwiner boundary assembly with global
  10-triangle label consistency and separate CW/unitary completeness tiers,
  4D `CW(E,B)` `g_kappa^(4)` and five-facet closure algebras, and massless-safe
  `K_5` Dirac/focusing/RP probes.
- `spacetime_tetrahedron.py`: unified spacetime tetrahedron across all three
  geometries (spacelike `kappa>0`, null `kappa=0` with Bargmann partner,
  timelike `kappa<0`), signed-length reconstruction in all three inertias,
  simplex-facet extraction, `CW(E,B)` `g_kappa` and four-face closure algebras,
  `O(c^-2)` contraction, `K_4` matter probes, focusing-to-Gaussian bridge, and
  bipartite reflection positivity.
- `reconstruction.py`: signed-length Lorentzian Gram reconstruction, generic
  boundary validation, all-four-triangle shape matching, shared-facet Poincare
  alignment, embedded areas/normals/dihedrals (including hyperbolic timelike
  facets across spacelike hinges and null-facet support), oriented 3-blades and
  FTGC identities, Lorentz versor transport, `to_spacetime_tetrahedra`, spinor
  fluxes, and closure.
- `representations.py` and `ch.py`: discrete and continuous SU(1,1) sections,
  Plancherel quadrature, K5 CH node tensors, and coefficient archives.
- `ch_benchmark.py`: geometric one-timelike/four-spacelike boundary generation,
  homogeneous CH coherent functions, four gauge-unfixed KAK group integrals,
  ten projective face integrals, independent QMC/product estimators, regulator
  scans, invariant diagnostics, and the digest-protected six-channel reference.
- `recoupling.py` and `eprl.py`: SU(2) invariants, 15j, principal-series boosts,
  normalized/phased `B4`, and scalar or complete gauge-fixed EPRL vertices.
- `sl2cfoam.py`: pinned production-build attestation, doubled-spin adapter,
  five exact recoupling-tree maps, live ctypes backend, immutable reference
  archive, and absolute/shape comparison reports.
- `ch_node_derivation.py`: derived shared-node intertwiner channels from
  the regulated stabilizer group integral, with algebraic joint-kernel and
  Cesaro-average paths and the Cartan shell-average negative control.
- `intertwiners.py`, `vertex.py`, and `gluing.py`: shared timelike-tetrahedron
  state space and basis-independent two-vertex contraction.
- `internal_sum.py`: nested four-face representation domains, complete
  inverse-Gram shared-intertwiner contraction, Lorentzian EPRL and paired-CH
  adapters, shell/L1/tail diagnostics, and independent regulator scans.
- `matter_graph.py`: gauge-covariant graph Dirac operator, determinant, cycle
  gauge fixing, currents, and the induced field equation.
- `curvature.py` and `backreaction.py`: Regge deficits, spin lifts, hinge links,
  determinant correlations, and coupled effective actions.
- `hinge_star.py` and `hinge_backreaction.py`: closed `n >= 3` four-simplex
  hinge stars across Euclidean (`kappa > 0`), Carroll-null (`kappa = 0`), and
  Lorentzian (`kappa < 0`) geometries with derived deficits, `g_kappa` Poincare
  holonomies, continuous Dirac spin lifts, intrinsic `kappa = 0` Carroll
  dihedrals and exact analytic 4D Carroll Schlafli identity, controlled
  Carroll Regge-Hartle-Sorkin limit, coupled gravitational-matter effective
  action over all `n` rim edge squares, stationary backreaction solver,
  focusing/Gaussian positivity shifts, and controlled `O(c^-2)` vs naive
  unrescaled Carroll contraction scans.
- `bulk_regge.py`: the fixed-boundary Euclidean `1-to-5` benchmark of PR #18
  (five radial edge squares, exact Schlaefli gradient, one shared dual `K5`
  `Spin(4)` connection, symmetric matter stationary root).
- `simplicial_complex.py`: `SimplicialFourComplex` for general finite 4D
  complexes (tetrahedron incidence 1 or 2, connected dual graph, cyclic hinge
  links), the `1-to-5`, `2-to-4` and nested `1-to-9`/`1-to-13` builders, flat
  reference coordinates in all three geometries (regular, asymmetric,
  volume-balanced nested Euclidean, Carroll-connected, mixed-causal
  Lorentzian), and the exact vertex and Carroll displacement Jacobians.
- `bulk_geometry.py`: three-geometry Regge/Hartle-Sorkin action on a complex
  with branch-tracked dihedral angles, the exact Schlaefli gradient, the
  exact intrinsic `kappa = 0` Carroll action `I_Car^(3)(q)` and the two-sided
  `O(c^-2)` Regge contraction check.
- `bulk_connection.py`: one spin connection per complex, lifted along a
  spanning tree of the dual graph (SVD polar lift for `kappa < 0`), `H(N)`
  observer fiber metrics, hinge holonomies and Carroll shear links.
- `bulk_matter.py`: gauge-covariant fermions (`symmetric_hopping` or
  `simplicial_dirac`) and `H(N)` focusing bosons on the dual graph, with
  `unscaled`, `carroll` and `naive` scalings of the coupled action.
- `bulk_dynamics.py`: the coupled stationary-point solver (curvilinear Schur
  complement over the flat displacement family and its bulk complement),
  lifted displacement/bulk spectra, two-sided Carroll contraction scans
  with separate full/constrained certification and matched solver budgets,
  matter-discretization comparison, and the refinement ladder. See
  [BULK_GRAVITATIONAL_DYNAMICS.md](BULK_GRAVITATIONAL_DYNAMICS.md).
- `stack.py`: a small end-to-end workflow proving that these layers can consume
  the same combinatorial carrier.

## Backend seams

`VertexSourceBackend` returns shared-boundary coefficient vectors. Current
implementations include the reduced coherent source, complete finite K5 CH tensor
networks, and versioned external CH coefficient archives. Replacing a backend does
not change gluing, matter insertion, or orientation logic.

The mixed-causal benchmark presently returns fixed-boundary coherent scalar
coefficients. It is intentionally not wired into `ArchivedCHVertexSource` as an
intertwiner-channel tensor: that transfer requires a normalized coherent-state
transform and a regulator-converged coefficient vector.

`InternalSectorBackend` is the next seam outward. It returns both vertex
coefficient vectors and the metric on the complete shared channel space for one
four-face representation sector. The generic accumulator is independent of the
EPRL or CH evaluator, but the bundled timelike CH basis currently supports only
the equal-`k` paired-discrete slice.

## Scaling boundaries

- A timelike intertwiner ambient state scales as `cutoff^4`; use small cutoffs for
  dense diagnostics and factorized paths for scans.
- The cycle-space 15j sums six magnetic variables instead of ten.
- The principal-series boost is diagonalized in tridiagonal fixed-`m` blocks.
- Radial and principal-series cutoffs must grow together; production references
  separate common normalization drift from component-wise tensor-shape error.
- Full bulk `l` sums remain exponential. Use `free_edges` and report all cutoffs.
- Bulk dynamics on a complex costs one matter evaluation per finite-difference
  stencil point; the chart Hessian needs `O(n_int^2)` of them. A matter
  evaluation takes about 0.07 s on `1-to-9` and `1-to-13`, so the pinned
  ladder solves take seconds to tens of seconds. Run with
  `OPENBLAS_NUM_THREADS=1`.
- Four independent internal-face grids add `(s+1)^4-s^4` configurations in
  shell `s`; each sector then contracts the complete shared-channel metric.
- A generic K5 tensor contraction has high treewidth; bond dimensions must remain
  explicit in publications and benchmarks.
- Direct joint CH integration is cancellation dominated. The primary comparison
  factorizes the ten conditional CP1 integrals in two numerically independent
  ways and reports replica plus quadrature errors. Rapidity-tail convergence is
  a separate gate.

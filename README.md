# timelike-foam

`timelike-foam` is a finite-complex research framework for two spin-foam
vertices glued through a shared timelike tetrahedron. Geometry, Lorentzian
EPRL/Conrady-Hnybida representation data, graph fermions, Regge hinges, and
orientation controls live in one Python package and share one combinatorial
two-complex.

The repository is designed for reproducible research, not for hiding open
physics behind a single function called “the full amplitude.” Every result is
tagged as an exact finite identity, a controlled truncation, a model-dependent
construction, or an open research target.

## What is integrated

| Layer | Native implementation | Status |
| --- | --- | --- |
| Geometry | `Cl(1,3)`, `SL(2,C) -> SO+(1,3)`, tetrads, simple area blades, Lorentz holonomy logarithms, generic signed-length simplex-pair reconstruction, complete shared-tetrahedron shape matching | exact finite algebra |
| CH | `D+`, `D-`, principal continuous sections, Plancherel quadrature, timelike intertwiners, K5 tensor contraction, external archives, dual-integrator mixed-causal coherent coefficients | cutoff explicit / internally benchmarked |
| EPRL | SU(2) recoupling, cycle-space 15j, normalized radial `B4`, complete four-booster tensors, pinned `sl2cfoam-next` validation | cutoff explicit / production cross-validated |
| [One internal triangle](docs/DELTA3_PHASE.md) | Euclidean EPRL critical phase on three glued four-simplices compared with the Regge action and its boundary response | fixed-spin phase agreement / independent spin-step obstruction on curved examples |
| [Direct internal spin sum](docs/DELTA3_INTEGRALS.md) | Same complex, four equal-area shapes and four scales, all allowed internal spins and intertwiners | cancellation varies nonmonotonically with scale and deficit |
| [Extrinsic-curvature packet](docs/DELTA3_PACKET.md) | Three independent boundary spin offsets select the gravitational orientation | signed Regge step recovered within 0.060 rad at J = 112, residual magnitude mismatch |
| [Per-orientation scaling](docs/DELTA3_ORIENTATIONS.md) | All 64 orientation triples, each with its own packet, at J = 28 to 196 | phase errors fall like 1/J, magnitudes scale as J^-29.9 against a counted J^-30, O(1/J) prefactor tilt |
| [Neighbor tilt derived](docs/DELTA3_TILT.md) | One-loop stationary phase for the O(1/J) imbalance between s = J − 4 and J + 4 | limits −22.2 to −29.2, all 256 measured values at J = 196 within 1.03 |
| [Full spin sum and flatness](docs/DELTA3_SPIN_SUM.md) | Internal-spin sum on eight Δ₃ shapes compared with complex critical points of all 64 orientation triples | curved sums decay like exp(−cJ) with c ≈ 0.06 ε² for small ε, size and phase predicted without fitted input |
| [Spin sum at other γ](docs/DELTA3_GAMMA.md) | The same exact sum and prediction at γ = 1/5, 1/3, 1/2 and 3/5 | gravitational decay rate c = k(γε)² with k = 0.21–0.31, so smaller γ tolerates more curvature at fixed J |
| [Effective spin foams](docs/EFFECTIVE_SPIN_FOAMS.md) | Area-Regge amplitude with Gaussian gluing on Δ₃ (Euclidean, Lorentzian timelike and spacelike hinges) and the 1-to-5/9/13 ladder | Small-\|u\| half-coherence scale x ≈ 8–16 at α = 1 and 3.3–6.5 at α = 6, with finite-area errors quantified |
| [Refined effective spin foams](docs/EFFECTIVE_REFINEMENT.md) | Curved Δ₃ refined to 31 bulk areas, all integrated at quadratic order, with direct five-area sums | the 0.37 √(γ/a) deficit spread does not survive refinement and running αγ cannot restore it; the mean deficit does |
| [Effective spin foam cosmology](docs/EFFECTIVE_COSMOLOGY.md) | Closed 600-cell universe with Λ. Stationary paths and one-loop volumes through 32 time steps, discrete chains through five | The equal-height one-loop volume stabilizes. A second saddle appears above Λ(l₁² + l₂²)/2 = 65.285. Its weight depends strongly on the measure. |
| [Dust in the effective cosmology](docs/EFFECTIVE_DUST_COSMOLOGY.md) | Closed 600-cell universe with dust, a big bang and a big crunch. One-step discrete sums, one-loop amplitudes, two-step endpoint integrals | No evidence that the singularity is resolved. Discrete areas add false solutions below 2.0% of the largest size. The endpoint ratio depends on the middle-slice weight and integration window. [Paper](paper/discrete_area_cosmology/README.md) |
| [Adaptive refinement of the cosmology](docs/ADAPTIVE_COSMOLOGY.md) | Closed universe with dust or Λ on up to 307,200 tetrahedra, refined as cells expand faster | At 3% of the GR maximum dust radius the speed ratio improves from 0.622 to 0.977. The [paper](paper/discrete_area_cosmology/README.md) compares two total area spacings on the selected mesh. The zero-radius limit remains open. |
| [Area step under refinement](docs/AREA_STEP.md) | Sum over independent quanta on up to 358,560 faces, reduced to the total area | The total area keeps its step ℓ_P² at every level if single faces spread by about 0.7 to 0.9 steps. The fixed mean step contradicts independent quanta. The homogeneous model does not fix the spread. |
| [Spread from the gluing term](docs/GLUING_SPREAD.md) | One dust step of the 600-cell cut into 2,400 four-simplices, every timelike face with its own quantum | At 25% growth the faces spread enough once αγ a exceeds 83 to 146 (a in ℓ_P²). Shorter steps need larger faces. |
| [Dust moving through the 4-simplices](docs/DUST_COUPLING.md) | Free particles crossing one step of the 600-cell, false and ordinary solution compared at equal mass | At leading order the false solution costs more in every case tried. It is strongly suppressed for long steps near the onset size, but the cost per step falls as the fourth power of the growth, so short steps lose the suppression. |
| Internal sums | four-label EPRL shells, equal-`k` paired CH shells, complete inverse-Gram intertwiner sums, L1/tail/regulator diagnostics | cutoff explicit / no bundled fully converged point |
| Matter | graph Dirac operator, exact determinant, propagator, cycle holonomies, gauge covariance, induced field equation | exact finite / model dependent |
| [Poincare sphere sectors](docs/POINCARE_SPHERE_SECTORS.md) | binary polyhedral groups `2T`, `2O`, `2I`; the three flat `SU(2)` sectors of `Sigma(2,3,5)` with Chern-Simons invariants; twisted boson and naive-Dirac determinants on the 600-cell and 120-cell quotients | exact finite / scaffold, no refinement |
| [Poincare sphere spin foam](docs/POINCARE_SPIN_FOAM.md) | Turaev-Viro state sum on a 5-tetrahedron triangulation of `Sigma(2,3,5)`, equal to `|tau_r|^2` from two surgery presentations; large-`r` fit resolves the amplitude into the two irreducible flat sectors at their Chern-Simons phases; matter determinants coupled per sector | exact finite / asymptotic fit / model coupling |
| Curvature | Regge deficits, spin holonomies, hinge-link Dirac spectra, two-hinge determinant interaction, parity-odd pairing | finite-complex model |
| Orientation | typed boundary roles, antipode, branch matrix, Haar-inversion null control | exact finite / controlled source |
| Bulk dynamics | general finite 4D complexes, three-geometry Regge/Schlaefli and Carroll limit, shared spin connection, coupled matter stationary points, lifted spectra, `O(c^-2)` contraction, refinement ladder | exact finite geometry / model dynamics |
| Clifford-Weyl / Three geometries | graded PBW `CW(E,B)`, `Cl_kappa` rotors/Wick/Bargmann Witt pairs, unified spacelike/null/timelike `SpacetimeTetrahedron`, `g_kappa` and 4-face closure, focusing-Gaussian bridge, Lieb `pi`-flux reflection positivity | exact finite / K4 probe model |

## Installation

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

Python 3.11 or later is required. Runtime dependencies are NumPy and SciPy.

## Quick start

Run the integrated two-vertex workflow:

```bash
timelike-foam-stack --cutoff 4 --deficit 0.2 --mass 0.7
```

Run the cutoff scan and orientation controls:

```bash
timelike-foam-two-vertex --cutoffs 3 4 5 6 8 10
timelike-foam-orientation --cutoff 16
timelike-foam-ch-benchmark --channels 0 1 2 3 4 5
timelike-foam-internal-sum --backend ch --shell-cutoff 3 --section-cutoff 8
```

Run all invariant and regression tests:

```bash
python -m unittest discover -s tests -v
```

Run the fixed-boundary Euclidean bulk benchmark:

```bash
python examples/bulk_regge_one_to_five.py
```

The [1-to-5 Regge benchmark](docs/BULK_REGGE_ONE_TO_FIVE.md) varies five
interior edge squares at fixed outer boundary and uses a single shared
dual K5 spin connection. Its symmetric matter stationary solution is a
finite effective model, not a positive-Hessian minimum or a continuum limit.

Run and verify the general-complex bulk dynamics ledger (several minutes):

```bash
OPENBLAS_NUM_THREADS=1 python examples/bulk_dynamics_benchmark.py --verify
```

The [bulk gravitational dynamics](docs/BULK_GRAVITATIONAL_DYNAMICS.md) engine
solves coupled Regge + matter equations on finite 4D complexes in Euclidean,
mixed-causal Lorentzian and intrinsic Carroll geometry. It covers the `1-to-5`
and `2-to-4` moves, a nested `1-to-9`/`1-to-13` ladder, two fermion
discretizations, and two-sided `O(c^-2)` contraction evidence (full `2-to-4`,
constrained `1-to-5`, with separate unrestricted continuation attempts).

## Python API

```python
from timelike_foam import ResearchStackConfig, calculate_research_stack

result = calculate_research_stack(
    ResearchStackConfig(cutoff=4, deficit=0.2, fermion_mass=0.7)
)

print(result.gluing.total_amplitude)
print(result.coupled_action.total_euclidean)
print(result.geometry.shape_matching.matches)
print(result.same_complex)
```

Generic Lorentzian four-simplices can be reconstructed independently from their
ten signed squared edge lengths and admitted to the two-vertex carrier only
after all shared metrics match:

```python
from timelike_foam import (
    SimplicialTwoVertexComplex,
    calculate_research_stack,
    edge_squared_data,
)

carrier = SimplicialTwoVertexComplex()
left_edges = edge_squared_data(carrier.left_simplex, left_coordinates)
right_edges = edge_squared_data(carrier.right_simplex, right_coordinates)
geometry = carrier.reconstruct_geometry(left_edges, right_edges)
result = calculate_research_stack(geometry=geometry)

print(geometry.left.simplex.four_volume)
print(geometry.right.simplex.four_volume)
print(geometry.shape_matching.triangle_metric_constraints)  # 12
print(geometry.shape_matching.independent_edge_constraints)  # 6
print(geometry.alignment.opposite_sides)
```

The precise Gram-signature, generic-boundary, alignment, and claim boundaries
are documented in [Lorentzian reconstruction](docs/LORENTZIAN_RECONSTRUCTION.md).

The EPRL engine gauge-fixes one redundant Lorentz integration and therefore
uses four, not five, booster factors:

```python
from timelike_foam.eprl import compute_eprl_vertex
from timelike_foam.recoupling import K5_EDGES, K5_NODES

spins = {edge: 0.5 for edge in K5_EDGES}
intertwiners = {node: 0.0 for node in K5_NODES}

vertex = compute_eprl_vertex(
    spins,
    intertwiners,
    gamma=0.4,
    l_cut=0,
    j_max=3.5,
    radial_cutoff=0.8,
    quadrature_points=24,
)
print(vertex.amplitude, vertex.boosted_nodes)
```

Complete low-spin tensors can be translated to the exact production
recoupling convention before comparison:

```python
from timelike_foam import compute_eprl_vertex_tensor, to_sl2cfoam_vertex_tensor

native = compute_eprl_vertex_tensor(spins, gamma=1.2, l_cut=1)
production_axes, channels = to_sl2cfoam_vertex_tensor(
    native.amplitudes, spins
)
```

The pinned source revision, `RHO_GJ` build requirement, booster measure, phase,
node orders, complete reference tensors, and error ledger are documented in
[the `sl2cfoam-next` cross-validation report](docs/SL2CFOAM_CROSS_VALIDATION.md).

Internal face representations and complete shared-node intertwiners can be
summed in the same nested-shell calculation:

```python
from timelike_foam import (
    eprl_internal_configurations,
    reference_eprl_internal_backend,
    sum_internal_sectors,
)

result = sum_internal_sectors(
    eprl_internal_configurations(shell_cutoff=0),
    reference_eprl_internal_backend(
        radial_cutoff=0.5,
        quadrature_points=8,
    ),
)
print(result.amplitude, result.converged)
print(result.shells[-1].l1_increment_fraction)
```

The paired CH adapter performs the corresponding inverse-Gram sum for a shared
timelike tetrahedron. Its present representation domain is the equal-`k`
diagonal, while the EPRL adapter is a spacelike-sector control with four
independent spins. Exact measures, diagnostics, reference scans, and the
remaining generic CH gate are documented in
[Coupled two-vertex internal sums](docs/INTERNAL_SUMS.md).

CH continuous sectors are explicit finite sections with a separately reported
Plancherel quadrature:

```python
from timelike_foam.ch import CHContinuousQuadrature, finite_ch_section
from timelike_foam.geometry import CHFaceLabel

face = CHFaceLabel.continuous(s=0.7, gamma=1.2, parity=0.5)
section = finite_ch_section(face, cutoff=8)
quadrature = CHContinuousQuadrature.gauss_legendre(
    s_max=4.0, points=32, parity=0.5
)
print(section.invariant_residuals())
```

A geometric mixed-causal four-simplex coefficient can be evaluated through two
independently sampled full-integral paths:

```python
from timelike_foam import (
    CHIntegrationRegulator,
    benchmark_ch_coefficient,
    mixed_causal_reference_boundary,
)

report = benchmark_ch_coefficient(
    mixed_causal_reference_boundary(channel=0),
    CHIntegrationRegulator(rapidity_cutoff=1.0, gauge_fixed_node=0),
)
print(report.qmc.value, report.qmc.standard_error)
print(report.product.value, report.product.standard_error)
print(report.z_score, report.consistent)
```

The six-channel values, geometric invariants, exact measure conventions,
regulator scan, and external-code audit boundary are documented in the
[mixed-causal CH benchmark](docs/CH_MIXED_CAUSAL_BENCHMARK.md).

## Scientific boundary

The package now integrates the complete *research stack*, but it does not claim
to solve the full theory:

- A finite EPRL vertex is not a continuum or refinement limit.
- The internal-sum engine closes a finite contraction-mechanics gate. The
  bundled EPRL radial scan and paired-CH finite-section scan do not yet
  stabilize, and no infinite or regulator-independent amplitude is claimed.
- The dual-integrator CH benchmark is a full coherent integral for a fixed
  achronal-plus-heterochronal boundary at an explicit rapidity cutoff. Its
  current uncertainties do not resolve a nonzero coefficient or the noncompact
  tail. It is not a parachronal calculation and not yet a production-code
  cross-validation.
- The bundled reduced CH source remains distinct from that benchmark. Full K5
  tensors and archived coefficients retain provenance and regulators.
- The matter-first graph field equation is an induced finite model, not a
  derivation of Einstein's equations.
- The hinge calculations demonstrate holonomy sensitivity and determinant
  correlations on finite complexes; they do not derive the spin-foam measure.
- The boson focusing operator is exact finite Gaussian algebra. Its curvature
  source is supplied on the two-vertex pair and derived from edge data on the
  hinge star; the matter placement and source map remain model choices. Null-hinge strengths are frame dependent and are seen
  only by detectors that carry an observer or hopping frame.
- A tetrad area blade, Holst momentum, representation generator, and curvature
  bivector are distinct typed objects.
- Bulk dynamics on finite complexes gives certified stationary points of a
  specified effective action on fixed small complexes. These are not path-integral
  minima or a continuum limit. Free-vertex stationary points on the
  mixed-causal Lorentzian `1-to-5` and the nested Euclidean levels are not
  certified, so those runs pin the interior vertices and report the residual
  displacement force. Finite-kappa `1-to-5` contraction fits are likewise
  explicitly restricted; they are not certificates of full stationarity.

See [Research status](RESEARCH_STATUS.md),
[Architecture](docs/ARCHITECTURE.md), [Conventions](docs/CONVENTIONS.md), and
the [Evidence ledger](docs/EVIDENCE_LEDGER.md) before using numerical results in
a paper.

## Repository setup

The project includes GitHub Actions CI, citation metadata, contribution guidance,
and an MIT license. After creating an empty GitHub repository, connect and publish:

```bash
git remote add origin https://github.com/gutama/timelike-foam.git
git push -u origin main
```

## Manuscripts

- [Orientation Transport Across a Timelike Tetrahedron](paper/orientation_transport_two_vertex.tex)
- [Coherent Quantum Tetrahedra Across Three Geometries](paper/coherent_quantum_tetrahedra/coherent_quantum_tetrahedra.tex)
- [Hypercomplex Clifford–Weyl Quantization](paper/hypercomplex_clifford_weyl/hypercomplex_clifford_weyl.tex)
- [Clifford–Weyl Dynamics of Causal Four-Simplices](paper/causal_four_simplex_dynamics/causal_four_simplex_dynamics.tex)

The [theory structure review](paper/theory_review/README.md) assesses how the
four manuscripts fit together, gives two proposed proofs, and provides
reproducible checks of gluing, orientation and matter response.

PDFs are generated, not committed. Build all of them into `output/pdf/` with
`python paper/build_papers.py` (needs the package, Matplotlib and a TeX
distribution with `latexmk`), or download the `papers-pdf` artifact from the
latest CI run on `main`.

See the [manuscript index](paper/README.md) for LaTeX sources, numerical data,
and reproduction instructions.

## Citation

Use `CITATION.cff` and cite the specific paper or numerical backend that supplies
the coefficients used in a calculation.

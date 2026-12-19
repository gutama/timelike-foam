# Theory structure review

**12 December 2026** · [Reviewed revision e58d5b5](https://github.com/gutama/timelike-foam/tree/e58d5b5efd00cc8210d4fcdba6b8eba2461a4cde) · [Full review in LaTeX](timelike-foam-review.tex)

The four manuscripts share a description of finite causal geometry. Two
dynamical calculations still need to be connected. One contracts quantum
vertex data across a shared tetrahedron. The other solves a specified
Regge–matter action. The central open question is whether the same
boundary amplitude reproduces the phase and matter response of that action.

This is a research review. The two proposed proofs below are specific to
the stated representations and remain open to independent scrutiny.

## Findings and tests

| Question | Finding at the reviewed revision | Where to check |
| --- | --- | --- |
| How large is the null closure space? | For four positive integer spins its dimension is six times the smallest spin. With three positive spins it is two, and with fewer it is one. | [Polynomial proof](null-closure.tex) and 135 exact checks |
| Why do two paired channels persist? | The common hard magnetic cutoff forces a two-dimensional kernel for the equal-label paired section. Increasing that cutoff alone cannot recover all unitary channels. | [Truncated generator proof](paired-channels.tex) and 18 finite cases |
| What does the two-vertex sum vary? | There is one internal tetrahedron and no internal triangles. All four shared triangle spins belong to the boundary. Three default face types disagree with the discrete source. | Geometry and gluing, JSON key `carrier` |
| Which orientation results survive a basis change? | Transporting both coefficient vectors and the inverse Gram matrix preserves the contraction. Re-evaluating the weighted source can change the contrast. The shell convergence flag can also change at fixed amplitude. | Numerical controls, keys `orientation`, `shell` |
| What drives the measured matter force? | The intrinsic benchmarks isolate the bosonic curvature source. A spin-frame boost changes the raw focusing spectrum while preserving the generalized spectrum with the observer metric. | Bulk dynamics, keys `2_to_4`, `1_to_5` |

**Update, 12 December 2026.** [PR #24](https://github.com/gutama/timelike-foam/pull/24)
changed the contraction scan to fit the absolute change in $\ln|\det F|$
from the intrinsic reference. The [updated scan](https://github.com/gutama/timelike-foam/blob/a75864558de433c0a1214a62ee0ea64943879645/docs/BULK_GRAVITATIONAL_DYNAMICS.md#L359-L380)
reports Lorentzian slopes of −2.002 for the full 2-to-4 solve and −2.003
for the constrained 1-to-5 solve. The review ledger retains the original
spectral diagnostics for comparison.

**Proposed next calculation.** Match the causal types, areas and shape of
the boundary data to the vertex source. Then use three four-simplices around
one internal triangle and compare spin-foam phase differences with changes
of the Regge action under the same boundary deformation. The section
“The next decisive calculation” gives the controls for that comparison.

**Follow-up.** The [three-vertex benchmark](../../docs/DELTA3_PHASE.md)
carries out the fixed-spin stationary-phase part of this test in the
Euclidean EPRL sector. It compares branch-resolved phase differences and a
boundary derivative with the Regge action, includes a non-geometric
control, and tests the internal spin variation separately. The
[finite-spin calculation](../../docs/DELTA3_INTEGRALS.md)
contracts the internal intertwiners and sums all allowed spins for four
shapes at four scales. The resulting interference depends on both shape
and scale. The [extrinsic-curvature packet](../../docs/DELTA3_PACKET.md)
selects the target frequency band and tests the signed internal phase.
The [per-orientation scaling](../../docs/DELTA3_ORIENTATIONS.md) follows
all 64 orientation triples to J = 196. The limit of the full spin sum
remains open.

## Build the review

Run the following from the repository root with `latexmk` and TeX Live.

```bash
python paper/build_papers.py --only timelike-foam-review
```

The PDF is generated at `output/pdf/timelike-foam-review.pdf`. The full
paper build also includes it in the `papers-pdf` CI artifact. Building the
PDF does not run the numerical checks.

## Reproduce the diagnostics

The [diagnostic script](review_timelike_foam.py) uses the repository's
Python dependencies. The [reference results](data/timelike-foam-results.json)
used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0. The commands below use
the current checkout. To repeat the baseline after the implementation
changes, point `PYTHONPATH` at the `src` directory of a separate checkout
of the reviewed revision.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PWD/src"
mkdir -p output
python paper/theory_review/review_timelike_foam.py --null --bulk > output/review-rerun.json
python paper/theory_review/compare_results.py output/review-rerun.json
```

The [comparison](compare_results.py) ignores the values of the top-level
`python`, `numpy` and `scipy` version fields. It requires matching keys,
types, list lengths and ordering. Integers, flags and strings must agree
exactly. For floating-point results it uses `math.isclose` with relative
tolerance `1e-6` and absolute tolerance `1e-11` for near-zero residuals.
These tolerances apply only to the comparison. The diagnostic assertions
still run at their original thresholds. A mismatch prints the affected
JSON paths and returns a nonzero exit code.

Without flags the script checks incidence, the disphenoid control, paired
generators, orientation and shell convergence. The `--null` option checks
exact kernel dimensions and polynomial ranks. The `--bulk` option reruns
the intrinsic references and the full or constrained Lorentzian solutions.
None of these requires an external sl2cfoam-next installation.

Complex values use `[real, imaginary]` pairs. Bulk errors are absolute
differences from the intrinsic reference for the lowest raw eigenvalue
of F and the lowest generalized eigenvalues of (F, H) and (F, Δ).
The slopes use just the final three samples. Version metadata and
floating-point results may differ across environments. Some controls
deliberately expose basis and frame dependence.

## Additional verification

The [verification record](data/verification.txt) covers the baseline unit
suite, standalone hinge checks and exact jet calculations. The live
sl2cfoam-next integration was skipped because the external library and
production data were unavailable. The full CH quadrature archive was not
regenerated.

Run these commands from the same root with the environment above. The
exact jet calculation used SymPy 1.14.0. Running a temporary copy keeps
the existing ledger intact. Compare the generated results with the
[hypercomplex manuscript data](../hypercomplex_clifford_weyl/README.md)
after excluding runtime fields.

```bash
python -m unittest discover -s tests -v
(cd paper/causal_four_simplex_dynamics && python verify_standalone.py)
WORK=$(mktemp -d)
cp paper/hypercomplex_clifford_weyl/generate_verification.py "$WORK/"
python "$WORK/generate_verification.py" --max-l 5 --cross-check-max-l 5
```

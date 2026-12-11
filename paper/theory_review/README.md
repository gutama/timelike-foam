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
| What does the two-vertex sum vary? | There is one internal tetrahedron and no internal triangles. All four shared triangle spins belong to the boundary. Three default face types disagree with the discrete source. | Review page 4 and JSON key `carrier` |
| Which orientation results survive a basis change? | Transporting both coefficient vectors and the inverse Gram matrix preserves the contraction. Re-evaluating the weighted source can change the contrast. The shell convergence flag can also change at fixed amplitude. | Page 5 and keys `orientation`, `shell` |
| What drives the measured matter force? | The intrinsic benchmarks isolate the bosonic curvature source. A spin-frame boost changes the raw focusing spectrum while preserving the generalized spectrum with the observer metric. | Page 6 and keys `2_to_4`, `1_to_5` |

**Proposed next calculation.** Match the causal types, areas and shape of
the boundary data to the vertex source. Then use three four-simplices around
one internal triangle and compare spin-foam phase differences with changes
of the Regge action under the same boundary deformation. Page 7 gives the
controls for that comparison.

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
diff -u paper/theory_review/data/timelike-foam-results.json output/review-rerun.json
```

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

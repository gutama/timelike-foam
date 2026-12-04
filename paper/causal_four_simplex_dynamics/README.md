# Clifford–Weyl Dynamics of Causal Four-Simplices

**Ginanjar Utama — December 4, 2026**

This is the standalone manuscript and independent numerical verification
package for the finite hinge-star effective action described in the paper.

The manuscript derives the Carroll Schläfli identity, exact twisted-ring
spectra, the linear matter response, a fourfold cycle flux-curvature criterion,
and a local theorem for the naive contraction (including the four-site saddle).
The finite stationary problem varies boundary rim edges, **not** independent
bulk edges.

## Contents

- `causal_four_simplex_dynamics.tex` — manuscript source.
- `references.bib` — bibliography.
- `figures/` — generated vector PDF figures used in the manuscript.
- `data/hinge_dynamics.json` — full parameterized numeric ledger, with solver
  statuses, gradients, eigenvalues, residuals, curves and local roots.
- `data/local_roots_table.tex` — generated stationary-branch comparison table.
- `verify_standalone.py` — independently evaluates the paper's equations
  directly in a local coordinate gauge. It checks the ledger's converged
  stationary configurations, spectra, flux curvature, weak-matter response,
  contraction scans, local saddle roots, and Carroll Schläfli and shear
  identities. No project-specific dependencies are needed.
- `plot_verification.py` — generates both figures and the local-roots table
  from the committed ledger.

## Reproduce

Use Python 3 with NumPy, SciPy, and Matplotlib, and a LaTeX distribution with
the standard AMS, Latin Modern, microtype, geometry, enumitem, natbib and
hyperref packages. The original numerical environment is recorded in the JSON
ledger. From this source directory:

```sh
python -m pip install numpy scipy matplotlib
OPENBLAS_NUM_THREADS=1 python verify_standalone.py
python plot_verification.py
latexmk -pdf -interaction=nonstopmode -halt-on-error causal_four_simplex_dynamics.tex
```

The repository-wide build command, run from the root, is
`python paper/build_papers.py --only causal_four_simplex_dynamics`.
It regenerates the figures and table and writes the rendered manuscript
to `output/pdf/causal_four_simplex_dynamics.pdf` without recomputing
the numerical ledger.

All 30 controlled contraction points were converged and admissible. The
standalone verification reproduces the main comparison deficits to within
approximately 8e-14 on the tested environment; the checked quantities can
differ slightly across numerical environments.
The naive scan retains failed points, with exception messages, and uses
JSON `null` for unavailable numerical values. The local root experiment
targets the near-flat branch and includes the four-site saddle; it is not
the same as the production damped-Newton minimization scan.

The material is sufficient to compile the manuscript without running the
computation, and to repeat the numerical checks without a project-specific
library. The standalone calculation uses an explicit coordinate gauge instead
of repeating the general signed-edge Gram reconstruction, so machine-roundoff
residuals are not expected to match bit for bit. No external manuscript build
service is needed.

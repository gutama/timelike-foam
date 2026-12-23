# Discrete Area Effects in Spin Foam Cosmology

[Manuscript](discrete_area_cosmology.tex) by Ginanjar Utama, December 2026.

The paper compares the [positive cosmological constant](../../docs/EFFECTIVE_COSMOLOGY.md)
and [pressureless dust](../../docs/EFFECTIVE_DUST_COSMOLOGY.md) models. It assumes
equal spatial edges on each slice, timelike trapezoids and spacing ℓ_P² for the
total area of a shell. The extra stationary point depends on this choice.
The dust endpoint calculation compares two smooth windows. It supplies no
probability for a bounce or for a singular slice.

## Reproduce the draft

Run from the repository root with Python 3.11 or 3.12, NumPy, SciPy, Matplotlib,
latexmk and a standard TeX Live installation. The PDF build draws the two figures
from the committed ledgers and writes `output/pdf/discrete_area_cosmology.pdf`.

```bash
python -m pip install . matplotlib
python paper/build_papers.py --only discrete_area_cosmology
python -m unittest discover -s tests -p 'test_effective*cosmology*.py'
python paper/discrete_area_cosmology/verify.py
```

Recompute both complete numerical ledgers without overwriting them with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/effective_cosmology_benchmark.py --verify
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/effective_dust_cosmology_benchmark.py --verify
```

The [vacuum ledger](../../examples/effective_cosmology_benchmark.json) contains
the volume, refinement and area scans. The [dust ledger](../../examples/effective_dust_cosmology_benchmark.json)
contains the collapse and area scans, direct zero-boundary evaluations and 24
two-window ratios, each with five numerical or measure controls.

## Checks beyond the ledger comparison

[verify.py](verify.py) evaluates the dust clock by adaptive quadrature using
v = √8 cos θ. It derives the speed relative to GR in both models and checks
the 600-cell threshold. For Table 2 it reconstructs the phase using a
half-angle identity, sums the unit grid and integrates each unit interval
by Gauss–Legendre quadrature with 12 and 20 nodes. These tests do not call
the production action or sum. For Table 4 it uses the production action
derivatives, independently solves for the stationary heights, and evaluates
the leading endpoint coefficients by complex-step differentiation.

The slope check uses only ε = 0.15 and 0.30. The amplitude windows exclude
the diagonal, and their finite-ε sensitivity is illustrated in Section 7.
Time refinement keeps the spatial triangulation fixed.

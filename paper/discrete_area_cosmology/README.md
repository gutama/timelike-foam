# Discrete Area Effects in Spin Foam Cosmology

[Manuscript](discrete_area_cosmology.tex) by Ginanjar Utama, December 2026.

The paper compares the [positive cosmological constant](../../docs/EFFECTIVE_COSMOLOGY.md)
and [pressureless dust](../../docs/EFFECTIVE_DUST_COSMOLOGY.md) models. Sections 2–7 use regular spatial cells. Sections 8–12 include
[spatial refinement](../../docs/ADAPTIVE_COSMOLOGY.md), retain the unequal
edges and compare two collective spectra for the total timelike area. The
mesh is selected at each physical size. The calculation gives neither
a transition amplitude between meshes nor a probability of a bounce.

## Reproduce the draft

Run from the repository root with Python 3.11 or 3.12, NumPy, SciPy, Matplotlib,
latexmk and a standard TeX Live installation. The PDF build draws the three figures
from the committed ledgers and writes `output/pdf/discrete_area_cosmology.pdf`.

```bash
python -m pip install . matplotlib
python paper/build_papers.py --only discrete_area_cosmology
python -m unittest discover -s tests -p 'test_*cosmology.py'
python paper/discrete_area_cosmology/verify.py
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python paper/discrete_area_cosmology/verify_refinement.py
```

Recompute the three benchmark ledgers without overwriting them with

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/effective_cosmology_benchmark.py --verify
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/effective_dust_cosmology_benchmark.py --verify
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python examples/adaptive_cosmology_benchmark.py --verify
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

## Spatial refinement checks

The [adaptive benchmark](../../examples/adaptive_cosmology_benchmark.json)
supplies the mesh data and the switching radii. The extra calculations for
Figure 3 and Tables 6–7 are in [refinement_checks.json](refinement_checks.json).
[verify_refinement.py](verify_refinement.py) reproduces these results by default.
Use its `--write` flag only to regenerate this file.

- Compare 151 dust radii with their equal-source vacuum counterparts. Integrate
  the dust clock on separate intervals at the switches with 32 and 64 nodes.
- Check shortest-edge limiting cosines and bracket a stationary point in
  every positive winding sector allowed by each scaled spacing at x = 0.08.
  The count concerns sectors before applying the speed taper.
- At x = 0.08 the two boundaries and their mean all select level 3. Hold the
  boundaries, measure, ε and physical area cutoff fixed across the two sums.
  The reference integrates directly in the square root of the distance from
  the null limit using the same action, bypassing numerical area inversion.
  Compare 12 and 20 nodes per panel and cutoffs of 8 and 12 times the ordinary
  stationary area. The final small-ε control tests the scaled spacing alone.

The input named `trapezoid` scales the total spacing by the edge count divided
by 720. Its interpretation as a fixed increment applies to the mean area.
The calculation has one area label even when the individual trapezoids differ.
The adaptive curves cover x from 0.03 through 0.8, away from the turning points.

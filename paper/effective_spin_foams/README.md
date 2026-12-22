# Curvature in Lorentzian Effective Spin Foams

**Ginanjar Utama — December 22, 2026**

The manuscript examines the curvature window and deficit spread on the
3–3 complex. It also tests the Regge limit and studies refinement: the
non-metric modes on flat backgrounds, and the deficit spread on refined
curved complexes, where the Δ₃ result does not survive.

## Contents

- `effective_spin_foams.tex`: manuscript source.
- `references.bib`: bibliography (all DOIs checked against Crossref).
- `generate_data.py`: reruns the six Δ₃ scans (Euclidean, Lorentzian
  timelike and spacelike hinges) and the observable at α = 6,
  the width at which the gluing exponent equals the published Lorentzian
  model's, and writes `data/paper_normalisation.json`.
- `plot_figures.py`: draws the three figures from
  `examples/effective_spin_foam_benchmark.json` (α = 1) and
  `data/paper_normalisation.json` (α = 6). It recomputes nothing.
- `figures/`: generated, not committed.

## Reproduce

```bash
PYTHONPATH=src python examples/effective_spin_foam_benchmark.py --verify   # α = 1 ledger
PYTHONPATH=src python paper/effective_spin_foams/generate_data.py --verify # α = 6 ledger
PYTHONPATH=src python examples/effective_refinement_benchmark.py --verify  # refinement ledger
python paper/build_papers.py --only effective_spin_foams                   # figures + PDF
```

The verification commands leave the ledgers unchanged. Omit the flag to
regenerate a ledger. The curvature scans use eight widths. The spread
uses twelve with checks at eight, ten and fourteen. The main ledger also
compares unit and half-unit timelike steps on a common interval.
The [numerical notes](../../docs/EFFECTIVE_SPIN_FOAMS.md) describe the
branch selection and comparison tolerances.

In repository terms the metric-configuration and Schläfli checks are Tier A
(exact identities); the Δ₃ sums, refinement modes and observable are Tier B
(fixed complexes, one model input α). The manuscript itself avoids the tier
labels.

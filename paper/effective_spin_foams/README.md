# Curvature in Lorentzian Effective Spin Foams

**Ginanjar Utama — December 19, 2026**

The manuscript examines the curvature window and deficit spread on the
3–3 complex. It also tests the Regge limit and studies how refinement
affects non-metric modes.

## Contents

- `effective_spin_foams.tex`: manuscript source.
- `references.bib`: bibliography (all DOIs checked against Crossref).
- `generate_data.py`: reruns the six Δ₃ scans (Euclidean, Lorentzian
  timelike and spacelike hinges) and the observable at α = 6,
  the width at which the gluing exponent equals the published Lorentzian
  model's, and writes `data/paper_normalisation.json` (about one minute).
- `plot_figures.py`: draws the three figures from
  `examples/effective_spin_foam_benchmark.json` (α = 1) and
  `data/paper_normalisation.json` (α = 6). It recomputes nothing.
- `figures/`: generated, not committed.

## Reproduce

```bash
PYTHONPATH=src python examples/effective_spin_foam_benchmark.py --verify   # α = 1 ledger
PYTHONPATH=src python paper/effective_spin_foams/generate_data.py          # α = 6 ledger
python paper/build_papers.py --only effective_spin_foams                   # figures + PDF
```

In repository terms the metric-configuration and Schläfli checks are Tier A
(exact identities); the Δ₃ sums, refinement modes and observable are Tier B
(fixed complexes, one model input α). The manuscript itself avoids the tier
labels.

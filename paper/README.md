# Research manuscripts

PDFs are generated, not committed. Build all of them into `output/pdf/` with
`python paper/build_papers.py` (needs the package, Matplotlib and a TeX
distribution with `latexmk`), or download the `papers-pdf` artifact from the
latest CI run on `main`. Each
figure is redrawn from its committed numerical ledger; the ledgers themselves
are only recomputed by the generator commands below.

## Orientation continuation manuscript

This directory contains the continuation to *Orientation and Antipodes in the
Lorentzian EPRL Vertex*. The new manuscript studies a fixed two-vertex complex
with one shared timelike tetrahedron.

The source is [`orientation_transport_two_vertex.tex`](orientation_transport_two_vertex.tex);
it builds to `output/pdf/orientation_transport_two_vertex.pdf`.

The calculation deliberately separates three levels of evidence:

1. exact finite algebra and Lorentzian Regge reconstruction;
2. controlled finite-cutoff EPRL/Conrady-Hnybida calculations;
3. open claims requiring generic mixed-causal coefficients and regulator
   removal.

Regenerate the numerical ledger and figure from the source tree with

```bash
PYTHONPATH=src python paper/generate_continuation_data.py
```

(`--figure-only` redraws the figure from the committed ledger). The CH
regulator-removal ledger for branch selection is regenerated separately with
`PYTHONPATH=src python paper/generate_branch_regulator_scan.py`; its draft
manuscript note is [`notes/branch_regulator_removal.md`](notes/branch_regulator_removal.md). Build the
manuscript with

```bash
python paper/build_papers.py --only orientation_transport_two_vertex
```

The reproducibility baseline is remote `main` commit
`e8d14221b1ce471401966082b8e06245e829b88e`.

## Effective spin foams

*Curvature in Lorentzian Effective Spin Foams* reports the effective spin foam
benchmark: Regge limit, curvature window, refinement modes and the
deficit-spread observable, at the repository's width (α = 1) and at the
published one (α = 6).

- Rendered PDF: `python paper/build_papers.py --only effective_spin_foams`
- [LaTeX manuscript](effective_spin_foams/effective_spin_foams.tex)
- [Source, data and reproduction instructions](effective_spin_foams/README.md)

## Discrete area effects in spin foam cosmology

The [manuscript](discrete_area_cosmology/discrete_area_cosmology.tex) compares the
finite-step saddle threshold in the closed Λ and dust models, tests the
two-step dust endpoint estimate and compares two collective area spacings
on a refined 600-cell with 307,200 tetrahedra.

- Build with `python paper/build_papers.py --only discrete_area_cosmology`
- [Reproduction instructions and independent checks](discrete_area_cosmology/README.md)

## Coherent quantum tetrahedra

*Coherent Quantum Tetrahedra Across Three Geometries: Clifford–Weyl closure,
a compact spectral obstruction, and noncompact group averaging* is a separate
boundary-kinematics manuscript based on the coherent-intertwiner development.

- Rendered PDF: `python paper/build_papers.py --only coherent_quantum_tetrahedra`
- [LaTeX manuscript](coherent_quantum_tetrahedra/coherent_quantum_tetrahedra.tex)
- [Source, data and reproduction instructions](coherent_quantum_tetrahedra/README.md)

Its numerical baseline is commit `12594b4d7e6781be27e20f137d96352b4257294a`.
It establishes the finite CW spectral obstruction and reports unitary group
averaging on the regular discrete-series and null domains; it does not claim
a full spin-foam amplitude or a physical regulator removal.

## Hypercomplex Clifford–Weyl quantization

*Hypercomplex Clifford–Weyl Quantization: Parity, positivity, and the null
closure obstruction* develops a scalar-ring extension of the graded
Clifford–Weyl algebra, independently of the causal geometry parameter.

- Rendered PDF: `python paper/build_papers.py --only hypercomplex_clifford_weyl`
- [LaTeX manuscript](hypercomplex_clifford_weyl/hypercomplex_clifford_weyl.tex)
- [Source, exact verification, and reproduction instructions](hypercomplex_clifford_weyl/README.md)

The reference carrier is pinned to commit
`f2cf62227bd83b9a0355e68b81e87eefcaaca8ca`. The paper proves the joint
Hermiticity and positivity selection criterion, distinguishes nilpotent
scalar kernel defects from genuine geometric null intertwiners, and
reports exact jet-lifting dimensions through equal spin five and three
mixed-label controls, each recomputed in a second, monomial basis. The indefinite and nilpotent scalar cases are
algebraic deformations, not positive-norm physical quantum theories.

## Clifford–Weyl dynamics of causal four-simplices

*Clifford–Weyl Dynamics of Causal Four-Simplices: Matter backreaction and the
Carroll limit of a hinge star* develops the coupled finite-complex
variational problem, exact flux-curvature criterion, weak-matter response,
and controlled Carroll contraction.

- Rendered PDF: `python paper/build_papers.py --only causal_four_simplex_dynamics`
- [LaTeX manuscript](causal_four_simplex_dynamics/causal_four_simplex_dynamics.tex)
- [Source, independent verification, and reproduction instructions](causal_four_simplex_dynamics/README.md)

The paper is self-contained and its verification requires only standard
numerical libraries. It reports stationary boundary backreaction on a
closed hinge star, not independent bulk gravitational equations.

## Theory structure review

The [review and reproduction guide](theory_review/README.md) compares the four
manuscripts and the bulk solver at commit `e58d5b5`. It separates exact
boundary results from finite-cutoff calculations and identifies the missing
derivation connecting spin-foam gluing to the Regge–matter action.

Build just the review with `python paper/build_papers.py --only timelike-foam-review`.

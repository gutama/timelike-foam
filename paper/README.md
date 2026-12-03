# Research manuscripts

## Orientation continuation manuscript

This directory contains the continuation to *Orientation and Antipodes in the
Lorentzian EPRL Vertex*. The new manuscript studies a fixed two-vertex complex
with one shared timelike tetrahedron.

The source is [`orientation_transport_two_vertex.tex`](orientation_transport_two_vertex.tex)
and the current rendered manuscript is
[`../output/pdf/orientation_transport_two_vertex.pdf`](../output/pdf/orientation_transport_two_vertex.pdf).

The calculation deliberately separates three levels of evidence:

1. exact finite algebra and Lorentzian Regge reconstruction;
2. controlled finite-cutoff EPRL/Conrady-Hnybida calculations;
3. open claims requiring generic mixed-causal coefficients and regulator
   removal.

Regenerate the numerical ledger and figure from the source tree with

```bash
PYTHONPATH=src python paper/generate_continuation_data.py
```

Build the manuscript with

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error \
  -output-directory=output/pdf paper/orientation_transport_two_vertex.tex
```

The reproducibility baseline is remote `main` commit
`e8d14221b1ce471401966082b8e06245e829b88e`.

## Coherent quantum tetrahedra

*Coherent Quantum Tetrahedra Across Three Geometries: Clifford–Weyl closure,
a compact spectral obstruction, and noncompact group averaging* is a separate
boundary-kinematics manuscript based on the coherent-intertwiner development.

- [Rendered PDF](../output/pdf/coherent_quantum_tetrahedra.pdf)
- [LaTeX manuscript](coherent_quantum_tetrahedra/coherent_quantum_tetrahedra.tex)
- [Source, data and reproduction instructions](coherent_quantum_tetrahedra/README.md)

Its numerical baseline is commit `12594b4d7e6781be27e20f137d96352b4257294a`.
It establishes the finite CW spectral obstruction and reports unitary group
averaging on the regular discrete-series and null domains; it does not claim
a full spin-foam amplitude or a physical regulator removal.

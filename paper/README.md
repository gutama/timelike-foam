# Orientation continuation manuscript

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

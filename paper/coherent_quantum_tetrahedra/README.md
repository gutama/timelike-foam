# Coherent Quantum Tetrahedra Across Three Geometries

Ginanjar Utama — standalone manuscript based on `gutama/timelike-foam`, commit
[`12594b4d7e6781be27e20f137d96352b4257294a`](https://github.com/gutama/timelike-foam/tree/12594b4d7e6781be27e20f137d96352b4257294a).

[Rendered manuscript (PDF)](../../output/pdf/coherent_quantum_tetrahedra.pdf).

## Contents

- `coherent_quantum_tetrahedra.tex`: self-contained argument, tables, and references to the figure and bibliography.
- `references.bib`: reference metadata (BibTeX).
- `figures/coherent_geometries.pdf`: vector figure used in the manuscript; PNG preview also supplied.
- `data/coherent_results.json`: complete numerical ledger, repository commit, geometry coordinates, software versions, pairwise moments and quadrature diagnostics.
- `generate_coherent_data.py`: numerical and figure reproduction, including the independent equal-radius endpoint divergence witness.

## Compile the paper

From this directory, existing data and figures suffice to compile the LaTeX independently of the code repository:

```sh
latexmk -pdf coherent_quantum_tetrahedra.tex
```

Or run `pdflatex`, `bibtex coherent_quantum_tetrahedra`, and `pdflatex` twice.

## Reproduce the numerical results

Check out the above commit of `timelike-foam` in a separate directory. Use Python 3.12, NumPy, SciPy and Matplotlib (the run used Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0 and Matplotlib 3.10.8). From this manuscript directory:

```sh
OPENBLAS_NUM_THREADS=1 PYTHONPATH=/path/to/timelike-foam/src python generate_coherent_data.py
```

This regenerates the ledger and both figure formats. The regular examples are controlled numerical boundary-state diagnostics, not full vertex amplitudes. The critical equal-radius diagnostic is a partial integral with explicitly excluded endpoints, not a prescription for a regulated physical state. For the exact source tests, run from the repository checkout:

```sh
PYTHONPATH=src python -W error -m unittest discover -s tests -p test_coherent_intertwiners.py
```

All 31 tests in that suite passed when preparing the paper.

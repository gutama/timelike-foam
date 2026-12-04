# Hypercomplex Clifford–Weyl Quantization

Ginanjar Utama. Standalone source and reproducibility package.

The rendered PDF is generated, not committed: from the repository root, `python paper/build_papers.py --only hypercomplex_clifford_weyl` writes `output/pdf/hypercomplex_clifford_weyl.pdf`.

## Files

- `hypercomplex_clifford_weyl.tex`, `references.bib`: manuscript and bibliography.
- `generate_verification.py`: independent exact integer and rational verification of the graded products, involutions, full spin-one Cartesian kernels, chiral geometric jet ranks, and a monomial-basis recomputation of every jet rank that uses neither the chiral recurrence nor the ladder coefficients.
- `data/exact_verification.json`: verified results, including finite test counts, exact ranks, scalar-kernel dimensions, and positive local Smith orders inferred from successive jets.
- `plot_verification.py`, `figures/`: figure generator and the PNG preview. The vector `figures/hypercomplex_closure.pdf` used by the manuscript is generated, not committed.

## Reproduction

The reference four-face carrier is the implementation and theory in [timelike-foam at `f2cf622`](https://github.com/gutama/timelike-foam/tree/f2cf62227bd83b9a0355e68b81e87eefcaaca8ca). The independent exact verification script does not import it.

The recorded run used Python 3.13.18 and SymPy 1.14.0. From the source directory, with SymPy and Matplotlib available:

```sh
python generate_verification.py --max-l 5 --cross-check-max-l 5
python plot_verification.py
latexmk -pdf hypercomplex_clifford_weyl.tex
```

The first command takes about two minutes, almost all of it in the spin-five monomial cross-check; with the default `--cross-check-max-l 4` it takes under half a minute.

The first command uses no floating-point rank thresholds. It independently checks both nonzero causal signs, the exact null carrier, the scalar-dual dimension formula, and the sequence of geometric jet dimensions for equal spins 1–5 and three mixed tuples. Reaching the generic dimension certifies stabilization of the leading-space dimension by the local Smith formula. Each jet chain is then recomputed in the `w^a z^b zbar^c` monomial basis of the total-weight-zero carrier, imposing the `t`-dependent Laplacian and the summed raising and lowering constraints directly, and must agree and stay stable one order further. The committed ledger is sufficient to build the manuscript without regenerating the numerical results: run only the last two commands.

The results pertain to the specified algebra and harmonic closure carriers. They are not a physical positive-norm hyperbolic or dual quantization, a derivation of Planck's constant, or a full Lorentzian spin-foam amplitude.

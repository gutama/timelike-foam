# Coupled two-vertex internal sums

## Status and amplitude

This module is a Tier B fixed-two-complex calculation. For four shared face
labels `lambda=(lambda_0,...,lambda_3)` and a complete shared-intertwiner basis,
it evaluates

\[
\mathcal A_{\Lambda,N}
=\sum_{\lambda\in\Lambda}
 w_f(\lambda)w_e(\lambda)
 \sum_{\alpha,\beta}
 \overline{V_L^\alpha(\lambda;N)}
 (G_\lambda^{-1})_{\alpha\beta}
 V_R^\beta(\lambda;N).
\]

`Lambda` is a finite nested representation domain and `N` denotes all backend
regulators. The representation and intertwiner contractions are accumulated in
the same sector loop. A fixed-channel extrapolation is never substituted for
the complete inverse-Gram resolution.

The contraction is exactly basis independent at each finite cutoff. The
existence or regulator independence of the infinite sum is a separate question.

## Implemented sectors

| Adapter | Shared labels | Intertwiner resolution | Current boundary |
| --- | --- | --- | --- |
| Lorentzian EPRL control | four independently varied SU(2) spins | every admissible canonical four-valent SU(2) channel; `G=I` | standard spacelike-tetrahedron EPRL causal sector, not the timelike CH interface |
| Paired CH | one common `k` varied along `(k,k,k,k)` | both nonorthogonal paired `D+,D-,D+,D-` channels with the exact finite-section `G^-1` | shared timelike tetrahedron, but only the equal-`k` diagonal and the selected `VertexSourceBackend` |
| Generic backend seam | any four-label grid | any finite positive Gram metric | caller must supply convention-matched complete vertex coefficient vectors |

The EPRL adapter calls the native gauge-fixed four-booster vertex for every
shared intertwiner. Its production cross-validation covers the underlying
low-spin vertices after exact recoupling-tree translation; it does not prove
convergence of the new internal sum.

The bundled CH reference source remains a reduced coherent boundary model. The
new accumulator can accept a replacement full-vertex source without changing
its contraction, but generic four-label SU(1,1) recoupling and a normalized
full mixed-causal CH coefficient vector remain open.

## Declared conventions

- spacetime signature `(+---)`;
- EPRL simplicity labels `(rho,k)=(gamma*j,j)` and canonical K5 leg orders;
- canonical dual gluing `c_L^dagger G^-1 c_R`;
- EPRL face weight `product_f (2*j_f+1)^p`;
- paired-discrete CH face weight `product_f (2*k_f-1)^p`;
- shared-edge weight `1` in both bundled adapters;
- CH sheet order `D+,D-,D+,D-`, with opposite incoming/outgoing boundary roles;
- every `l`, principal-spin, radial, quadrature, or finite-section cutoff is
  preserved in result metadata.

The exponent `p` and edge weight are measure choices, not harmless numerical
settings. Comparisons must match them exactly.

## Representation-shell diagnostics

For four independent grids the shell number is the largest of the four grid
indices. Shell `s` therefore adds `(s+1)^4-s^4` configurations: `1, 15, 65, ...`.
The paired CH slice has one common-`k` configuration per shell.

Each shell reports:

- complex increment and cumulative amplitude;
- cancellation-insensitive sum of absolute channel terms;
- relative complex increment;
- shell fraction of the cumulative absolute sum;
- cancellation ratio `|partial amplitude| / cumulative L1 sum`;
- phase change, channel-pair count, Gram conditioning, and every skipped label
  with its backend-supplied reason.

`converged=True` requires the relative increment and the L1 fraction to pass
their tolerances in every requested final stable shell. It also requires a
geometric L1 tail estimate, built from the largest ratio in that stable window,
to pass an explicit relative tail tolerance. Empty or nondecreasing windows
cannot establish convergence. Three partial sums may also produce a complex
Aitken estimate; its reported difference is only the distance from the last
partial sum. Both estimates are diagnostics, not proofs—slow divergent series
can defeat any finite local-ratio test.

If every requested sector is inadmissible, the finite-domain amplitude is
reported as zero with every skipped label retained, but `converged` remains
false; a selection-rule zero at one cutoff is not evidence about later shells.

## Regulator diagnostics

`scan_internal_regulators` accepts an ordered list of complete calculations.
It compares their full amplitudes while preserving the shell result at every
point. This deliberately distinguishes two failure modes:

1. the representation shells do not stabilize at a fixed numerical regulator;
2. the shell sum stabilizes, but changes under radial, quadrature,
   principal-spin, bulk-`l`, or CH finite-section refinement.

A regulator scan should vary one declared path at a time. Its `stabilized` flag
does not override `shell_converged` and is not a statement about refinement or
the continuum. The bundled adapters reject scans that change gamma, external
boundary/source data, orientation, representation kind, or face-weight
convention while presenting the change as a numerical regulator.
`path_converged` is true only when both the final shell result and that one
regulator path pass; it says nothing about regulator directions not scanned.

## Reference diagnostics

The following deterministic low-cutoff checks exercise the machinery. They are
not production amplitudes.

| Run | Final partial amplitude | Last shell relative / L1 | Result |
| --- | ---: | ---: | --- |
| EPRL, `j_f=0.5,1.5`, `p=1`, `R=0.5`, Gauss `q=4`, `l_cut=0`, `j` padding `3` | `4.21980515e-22` | `0.889420 / 0.889420` | shell not converged |
| paired CH, `k=1.5,...,3`, `p=1`, section `N=8` | `6.91996914-0.10608058i` | `0.567785 / 0.567620` | shell not converged |
| paired CH, `k=1.5,...,12`, `p=0`, section `N=8`, tolerances `1e-2` | `0.06111681-0.00120607i` | `0.001974 / 0.001954` | diagonal shell and tail criteria pass; tail fraction `0.00794` |

The separate regulator checks are equally important:

| Fixed sector/domain | Regulator path | Last relative change | Result |
| --- | --- | ---: | --- |
| EPRL `j_f=0.5`, `R=0.5`, padding `3` | Gauss `q=4,6,8` | `2.48e-10` | quadrature stabilizes |
| EPRL `j_f=0.5`, `R=0.5`, `q=6` | principal-spin padding `2,3,4` | `8.49e-5` | finite-section control stabilizes at `1e-2` |
| EPRL `j_f=0.5`, `q=4`, padding `3` | `R=0.4,0.5,0.6` | `0.96896` | radial cutoff does not stabilize |
| paired CH `k=1.5,...,12`, `p=0` | section `N=4,6,8,10` | `0.34639` | finite-section cutoff does not stabilize |

No bundled reference point therefore passes both representation-shell and all
relevant regulator checks. The implementation closes the summation-mechanics
gate, not the physical convergence gate.

## Usage

Run a complete low-cutoff sum and retain its JSON ledger:

```bash
timelike-foam-internal-sum --backend ch --shell-cutoff 3 \
  --section-cutoff 8 --face-amplitude-power 1 \
  --tail-tolerance 0.01 --require-convergence --output ch-sum.json

timelike-foam-internal-sum --backend eprl --shell-cutoff 1 \
  --radial-cutoff 0.5 --quadrature-points 8 \
  --principal-j-max-padding 4 --output eprl-sum.json
```

`--require-convergence` returns status `2` after writing the ledger when the
three shell criteria fail, which is useful in reproducible pipelines.

Build a regulator path in Python:

```python
from timelike_foam import (
    InternalRegulatorCase,
    paired_ch_internal_configurations,
    reference_paired_ch_internal_backend,
    scan_internal_regulators,
)

configurations = paired_ch_internal_configurations(
    tuple(1.5 + 0.5 * shell for shell in range(22))
)
cases = tuple(
    InternalRegulatorCase(
        label=f"N={cutoff}",
        configurations=configurations,
        backend=reference_paired_ch_internal_backend(
            section_cutoff=cutoff,
            face_amplitude_power=0,
        ),
    )
    for cutoff in (4, 6, 8, 10)
)
scan = scan_internal_regulators(
    cases,
    shell_relative_tolerance=1e-2,
    shell_l1_tolerance=1e-2,
)
```

The same fast diagnostic is runnable as `python examples/internal_sum_scan.py`.

## Validation and primary sources

Tests cover rectangular shell completeness, direct-sum equivalence, arbitrary
invertible basis changes, paired CH inverse-Gram gluing, complete EPRL shared
channels, tail diagnostics, and the separation of shell from regulator
stability.

- [Lorentzian EPRL vertex with finite Immirzi parameter](https://arxiv.org/abs/0711.0146)
- [Conrady-Hnybida general Lorentzian model](https://arxiv.org/abs/1002.1959)
- [Spin foams with timelike surfaces](https://arxiv.org/abs/1003.5652)
- [Exact mixed-causal coherent-state formulas](https://arxiv.org/abs/2106.15635v4)
- [Pinned production EPRL convention ledger](SL2CFOAM_CROSS_VALIDATION.md)
- [Mixed-causal CH numerical ledger](CH_MIXED_CAUSAL_BENCHMARK.md)

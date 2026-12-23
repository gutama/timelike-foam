# Does a smaller γ let more curvature survive on Δ₃?

**Yes. The gravitational decay rate falls like γ².** The
[full spin sum](DELTA3_SPIN_SUM.md) at γ = 1/2 showed that curved boundary
data are suppressed like exp(−cJ). We repeat it at γ = 1/5, 1/3 and 3/5. For
all four values and four shapes the rate of the gravitational triple is

$$
c=k\,(\gamma\varepsilon)^2,\qquad 0.21\le k\le 0.31 .
$$

It therefore loses a factor e at |ε| ≈ 2/(γ√J). The tolerated deficit is
about 4/√J at γ = 1/2 and 10/√J at γ = 1/5. Curvature still dies at fixed γ
when J → ∞. It survives if γ²J stays bounded.

This is a Tier B result for Euclidean Spin(4) EPRL on one complex with one
family of boundary packets. No limit γ → 0 is taken.

![Size of the spin sum for each γ, exact and predicted](delta3_gamma.svg)

## Which values of γ

The chiral spins (1 ± γ)s/2 must be integers at the internal triangle. If one
internal step moves them by coprime p and m, then γ = (p − m)/(p + m) and s
advances by p + m.

| γ | (p, m) | step in s | J in multiples of |
| ---: | --- | ---: | ---: |
| 1/5 | (3, 2) | 5 | 35 |
| 1/3 | (2, 1) | 3 | 21 |
| 1/2 | (3, 1) | 4 | 28 |
| 3/5 | (4, 1) | 5 | 35 |

The shapes, areas and normals are those of the wide family. One boundary
offset moves the rim spins by (p + m)/2. The Gaussian of the packet keeps a
fixed width 0.8√J in these spins, so the boundary state changes with γ only
through its phase and its lattice.

The hinge phase of the gravitational triple per step is (p − m)ε, which
equals (p + m)γε. For odd p + m the exterior angles alone give an extra π.
It cancels against the phase common to both chiralities. The tests confirm
this on the critical brackets, and the exact amplitudes have the same sign.

## Decay rates

Each entry is c, with k = c/(γε)² in brackets, from the complex critical
point of the gravitational triple.

| γ | A | B | LLL | UUU |
| ---: | ---: | ---: | ---: | ---: |
| 1/5 | 0.000419 (0.273) | 0.000945 (0.245) | 0.006090 (0.309) | 0.005930 (0.223) |
| 1/3 | 0.001124 (0.264) | 0.002572 (0.241) | 0.016101 (0.294) | 0.016329 (0.221) |
| 1/2 | 0.002377 (0.248) | 0.005563 (0.231) | 0.033164 (0.270) | 0.036067 (0.217) |
| 3/5 | 0.003269 (0.237) | 0.007765 (0.224) | 0.044825 (0.253) | 0.051089 (0.213) |

The factor k varies with shape, and by about 20% at most with γ at fixed
shape. A quadratic estimate explains the scaling. The hinge phase per unit
of s is γε, and the real part of the hinge variance changes by less than 1%
across these γ. Its imaginary part grows roughly with γ, which lowers k
slightly.

## Exact sums against the prediction

Each entry is |Σ_s Z_s / Z_J|, exact / predicted. The prediction adds the
critical points of all 64 orientation triples and has no fitted input. The
last column is J times the largest complex relative error over the shapes.

| γ | J | spins | A | B | LLL | UUU | largest error × J |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1/5 | 35 | 22 | 1.8111 / 1.6408 | 1.8838 / 1.7211 | 1.5549 / 1.3967 | 1.7234 / 1.6054 | 4.0 |
| 1/5 | 70 | 43 | 2.7638 / 2.6350 | 2.9851 / 2.8531 | 2.2154 / 2.1025 | 2.4760 / 2.3671 | 3.8 |
| 1/5 | 105 | 29 | 3.1800 / 3.0823 | 2.8975 / 2.8120 | 2.0651 / 1.9957 | 1.6822 / 1.6316 | 3.7 |
| 1/3 | 42 | 43 | 4.0634 / 3.7693 | 4.0718 / 3.7453 | 1.9887 / 1.8547 | 2.2005 / 1.9973 | 4.3 |
| 1/3 | 63 | 64 | 4.5385 / 4.3316 | 4.2396 / 4.0350 | 1.7017 / 1.6231 | 1.9164 / 1.8093 | 3.7 |
| 1/3 | 84 | 85 | 5.1469 / 4.9711 | 4.7104 / 4.5397 | 1.3860 / 1.3374 | 1.5422 / 1.4728 | 4.0 |
| 1/3 | 105 | 47 | 5.5703 / 5.4170 | 4.9397 / 4.7953 | 1.0972 / 1.0663 | 1.2132 / 1.1695 | 3.9 |
| 1/2 | 28 | 22 | 2.8104 / 2.5872 | 3.1162 / 2.9551 | 2.5837 / 2.2603 | 3.6123 / 3.4444 | 5.2 |
| 1/2 | 56 | 43 | 2.5682 / 2.4269 | 2.3276 / 2.1747 | 1.5275 / 1.4289 | 0.3433 / 0.3884 | 7.7 |
| 1/2 | 84 | 64 | 3.1120 / 3.0232 | 2.8271 / 2.7252 | 0.8232 / 0.7859 | 0.5034 / 0.4848 | 4.2 |
| 3/5 | 35 | 22 | 2.1859 / 1.8303 | 4.5967 / 3.7152 | 11.6060 / 11.3152 | 10.7027 / 10.1727 | 14.0 |
| 3/5 | 70 | 43 | 1.8638 / 1.7649 | 1.2798 / 1.1806 | 3.3210 / 3.1904 | 0.2218 / 0.2221 | 5.9 |
| 3/5 | 105 | 29 | 1.0381 / 1.0175 | 1.1086 / 1.0772 | 0.9148 / 0.8869 | 0.1563 / 0.1525 | 3.5 |

The largest error times J is close to 4 at γ = 1/5 and 1/3, so the 1/J law
holds there as well. It is larger where the 64 terms nearly cancel or where
mixed triples are strong, as at J = 35 for γ = 3/5.

The full sum shows the effect of γ on the two most curved shapes. On UUU,
|𝓡| is 1.68 at γ = 1/5, 1.21 at γ = 1/3 and 0.16 at γ = 3/5, all at J = 105.
At γ = 1/2 it is 0.15 at J = 112. On the weakly curved shapes A and B the
suppression is still small at these J, and the lattice step in the prefactor
matters more than the decay. The sums there are not ordered by γ.

At J = 105 only |s − J| up to about √(45 J) is evaluated. The first omitted
terms are below 10⁻¹² of the central one. Smaller J use every spin.

## Other orientations at larger γ

A small decay rate of the gravitational triple does not mean it dominates.
At γ = 1/5 and 1/3 it decays slowest on all four shapes, by a factor of at
least 4 in the rate. At γ = 1/2 the margin on LLL is only 3%. At γ = 3/5 it
is no longer the slowest on LLL and UUU. On LLL three triples with two (−−)
cells decay at 0.0090 against 0.0448, and dominate the sum at every J by
these formulas. The packet selects a slope only modulo the offset lattice,
and at γ = 3/5 the (−−) slope lies close to the gravitational one on L cells.
Part of this is therefore a property of the packet family.

## What this does not show

- The rate is a property of fixed boundary data at large J. It does not
  decide whether the flatness problem persists in a continuum limit, where
  the number of faces grows as well.
- Smaller γ needs larger steps p + m and coarser offsets, so the packet
  separates orientations less well. At γ = 1/7 the lattice brings a
  (−−) slope within 0.45 rad of the gravitational one on L cells. That case
  was left out.
- Faces carry unit weight. A weight s^p changes prefactors only.
- Lorentzian signature, other complexes and refinement are not tested.

## Reproduce

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
python -m unittest tests.test_delta3_gamma -v
python examples/delta3_gamma.py --summary
python examples/delta3_gamma.py --gamma 1/3 --spin 42 --verify --jobs 4
python examples/plot_delta3_gamma.py
```

The tests recompute the smallest J at three values of γ, check the fusion
tensor for an odd step against explicit magnetic sums, and compare the
[ledger](../examples/delta3_gamma.json) at γ = 1/2 with that of the
[original sum](DELTA3_SPIN_SUM.md).

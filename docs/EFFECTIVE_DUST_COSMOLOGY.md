# Dust in the effective spin foam cosmology

The [closed universe with Λ](EFFECTIVE_COSMOLOGY.md) has no singularity. Here Λ
is replaced by dust, which gives general relativity a big bang and a big crunch.
Dust is the simplest matter that does this, because its only parameter is its
total mass. We ask whether the effective spin foam removes the singularity.

**We found no evidence that it does.**

- **Classically the singularity stays.** The universe reaches zero size in a
  finite time and its density diverges. The expansion speed stays below a
  light-like limit, but that is a property of the fixed spatial lattice.
- **The one-loop prefactor remains finite** at zero initial size for 16 to
  256 equal dust-time steps, with the chosen Van Vleck measure.
- **The two-step endpoint contribution depends on the measure and window.**
  Its small-ε behaviour agrees with a nonstationary endpoint estimate.
- **Discrete areas add stationary points** when the mean step size falls below
  2.0024% of the maximum on the 600-cell with the reduced area spacing. The
  threshold is independent of ℓ_P. The amplitude depends on the measure and ε.

[Read the combined Λ and dust manuscript](../paper/discrete_area_cosmology/README.md).

![Expansion speed, one-step magnitude ratio and two-step endpoint ratio](effective_dust_cosmology.svg)

This is a Tier B calculation in a symmetry-reduced model. The code is
[`effective_dust_cosmology.py`](../src/timelike_foam/effective_dust_cosmology.py).
The ledger comes from
[the benchmark](../examples/effective_dust_cosmology_benchmark.py), which
`--verify` recomputes.

## What was known and what is new

[Dittrich, Gielen and Schander](https://arxiv.org/abs/2109.00875) (Sec. VI)
added classical dust to this shell model. They left open whether discrete areas
could resolve the singularity. [Jercher and Steinhaus](https://arxiv.org/abs/2312.11639)
studied classical Lorentzian Regge cosmology with a massless scalar field.
[Jercher, Simão and Steinhaus](https://arxiv.org/abs/2411.08109) considered a
massive scalar in a 2+1 dimensional spin foam. Here we compare the 3+1
dimensional dust and Λ thresholds, test the dust sum and evaluate a
two-step integral near zero middle size.

## The model

The geometry, area spacing and measures are those of
[EFFECTIVE_COSMOLOGY.md](EFFECTIVE_COSMOLOGY.md) with Λ = 0. Dust rests at the
centres of the frusta, so its proper time is the height h of a step:

$$
8\pi G\,S = n_e\,b\,\delta - 2 n_t (A_2-A_1)\,\beta - 8\pi G M\,h .
$$

Lengths are in units of the largest edge length l_max. This fixes
8πGM = n_e δ₀ with δ₀ = 0.12839 the deficit of a static 600-cell. The only
quantum parameter is ε = ℓ_P²/l_max². For speed v = dl/dτ the height equation is

$$
\frac{\delta(v)}{\sqrt{1-v^2/8}} = \frac{\delta_0}{l},
$$

and for a finite step l is the mean (l₁ + l₂)/2.

## Classical collapse

At equal mass and equal three-volume, in the limit of short steps:

| Triangulation | Lifetime / GR | Largest radius / GR |
| --- | ---: | ---: |
| 5-cell | 1.024 | 0.709 |
| 16-cell | 1.014 | 0.830 |
| 600-cell | 1.004 | 0.980 |

Near zero size the lattice departs from general relativity. In general
relativity v diverges, while here v² < 8 because the trapezoids must stay
timelike. The 600-cell speed is 10% low at 0.2 l_max, 29% low at 0.05 l_max and
46% low at 2% of l_max. **Results below a few percent of l_max therefore
describe this lattice and not the continuum.** The density M/l³ still diverges.

With finite steps of equal dust time, the time from the big bang to l = 0.5 is
0.4741 for one step and 0.4763 for 32 (0.4767 in the limit). Convergence is slow
because the first step starts at the singularity. The time from 0.5 through the
largest size and back is 3.973 at 32 steps (3.968 in the limit).

## Extra stationary points from discrete areas

Integer areas see each deficit only modulo 2π. A sum over areas therefore also
has stationary points where δ is replaced by δ + 2π. With dust and unequal boundary sizes the first such finite saddle exists when

$$
\frac{l_1+l_2}{2} < \frac{\delta_0}{\delta_0+2\pi}\,l_{\max} = 0.0200\,l_{\max}.
$$

The onset is 0.178 l_max on the 16-cell and 0.292 l_max on the 5-cell. It does not
contain ℓ_P, and it assumes that the total timelike area changes in steps of
ℓ_P². More false solutions, with further multiples of 2π, appear at smaller sizes.

**The onset is a speed.** At equality the extra saddle is at infinite height
and the ordinary solution has |v| = 2.4893 on the 600-cell. The same threshold
applies to Λ and other additions linear in height at fixed boundary lengths.
The support of a finite cutoff can delay the visible change in the sum.

One-step magnitude ratios against a refined approximation to the area integral follow.

| Mean size / onset | l₁ = 0.8 l₂, published | l₁ = 0.8 l₂, height | l₁ = 0, published | l₁ = 0, height |
| ---: | ---: | ---: | ---: | ---: |
| 0.60 | 3.99 | 2.85 | 1.44 | 2.02 |
| 0.97 | 29.6 | 10.8 | 8.31 | 11.5 |
| 1.03 | 1.001 | 1.001 | 1.000 | 1.000 |
| 2.00 | 0.999 | 0.999 | 1.000 | 1.000 |

These are for ε = 10⁻⁵. The ledger also has 10⁻⁴ and 10⁻³, with the same onset
and ratios within 2.3% of one above it. Longer integration windows change the
sums by less than 10⁻⁹. The integral is a sum with four times finer areas.
Doubling that changes it by at most 1.6%, in the worst case. The reference has its
own false solution below 0.254 of the onset, so we make no statement about smaller sizes.

## Near zero size

**One-loop amplitude.** For 64 equal steps and the Van Vleck measure,
the product of the magnitude from l to 0.6 and √v(l) varies by less than 1%
from l = 0.5 to 0.001. Direct evaluation at l = 0 gives 0.830, 0.814,
0.812, 0.817 and 0.820 at 16, 32, 64, 128 and 256 steps. At each resolution
starting at 10⁻⁵ instead changes this by less than 0.005%. The prefactor
omits a slice-independent normalization at each resolution. This test does
not establish a continuum limit or a probability for a singular slice.

**Two windows of a two-step integral.** For s = 0.5 the integrand is
$x^p Z(s,x)^2$, with middle length x. Reversing the step preserves the action.
The two amplitudes are integrated with separate smooth windows. They omit the
diagonal and part of the large-x region. Neither selects an individual path.

- The endpoint window is flat to 0.4s and falls to zero at 0.8s.
- The recollapse window is centred on the solved two-step peak x* = 1.20642.
  On each side it is flat to 50% and vanishes at 80% of the distance to
  s on the left or 2 − s on the right. The latter boundary has infinite
  stationary height. A monotone trajectory fails the recollapse check.

The table gives the ratio of the magnitudes of these two integrals with the
published shell measure.

| ε | p = 0 | p = 1 | p = 2 |
| ---: | ---: | ---: | ---: |
| 3 | 7.121 × 10⁻³ | 6.445 × 10⁻⁵ | 4.259 × 10⁻⁵ |
| 1 | 4.464 × 10⁻³ | 2.186 × 10⁻⁵ | 2.601 × 10⁻⁷ |
| 0.3 | 2.376 × 10⁻³ | 3.378 × 10⁻⁶ | 9.589 × 10⁻⁹ |
| 0.15 | 1.667 × 10⁻³ | 1.182 × 10⁻⁶ | 1.676 × 10⁻⁹ |

For isolated ordinary height saddles the reduced phase has nonzero slope at
zero and a quadratic stationary point at the peak. Their leading ratio
scales as ε^(p+1/2). The slopes from 0.15 to 0.3 are 0.511, 1.514 and
2.517. At ε = 0.15 both measures agree with the predicted leading coefficients
within 0.13%. This asymptotic argument concerns those contributions only.

The ledger independently increases the quadrature order and area cutoff by
50%, refines the spacing by four, and shortens the two plateaus to 0.2 and
0.35 respectively. At ε = 0.15 all five changes are below 0.13% for either
measure. At ε = 3, p = 2, the shorter endpoint plateau lowers the published
ratio by 74%. The finite-ε values depend on how the windows are defined.

## Limits

- One homogeneous triangulation at a time, fixed as the universe shrinks.
  [Refining it](ADAPTIVE_COSMOLOGY.md) improves the expansion speed down to
  the smallest sampled radius, 3% of the GR maximum. Its effect on the false solutions depends on how the area
  step scales.
- Only timelike trapezoids are included. Configurations with v² > 8 have
  irregular light cones and could matter near zero size.
- The dust calculation tests one step and two separated windows at two steps.
  Longer discrete dust chains remain open.
- Dust is classical, with a fixed mass. A scalar field, whose energy also
  depends on its own momentum, was not studied.

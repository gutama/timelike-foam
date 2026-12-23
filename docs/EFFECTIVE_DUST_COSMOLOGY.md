# Dust in the effective spin foam cosmology

The [closed universe with Λ](EFFECTIVE_COSMOLOGY.md) has no singularity. Here Λ
is replaced by dust, which gives general relativity a big bang and a big crunch.
Dust is the simplest matter that does this, because its only parameter is its
total mass. We ask whether the effective spin foam removes the singularity.

**We found no evidence that it does.**

- **Classically the singularity stays.** The universe reaches zero size in a
  finite time and its density diverges. The expansion speed stays below a
  light-like limit, but that is a property of the fixed spatial lattice.
- **The one-loop amplitude does not suppress zero size.** It approaches a
  nonzero constant there.
- **A path that bounces through zero size has a small weight set by the
  measure.** It falls as a power of ℓ_P²/l_max², and the power depends on how
  the measure weights a slice of zero size, which the model does not fix.
- **Discrete areas add false solutions in small universes.** They appear when
  the mean size of a step is below 2.0% of the largest size, whatever the value
  of ℓ_P. They change the one-step amplitude by factors between 1.4 and 30.

![Expansion speed near the big bang, ratio of the discrete sum to the integral, and weight of the path through zero size](effective_dust_cosmology.svg)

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
A short arXiv search found no effective spin foam sum with matter. We add the
discrete sum, its false solutions, the one-loop amplitude near zero size and
the two-step path through zero size.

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

## False solutions from discrete areas

Integer areas see each deficit only modulo 2π. A sum over areas therefore also
has stationary points where δ is replaced by δ + 2π. With dust they exist when

$$
\frac{l_1+l_2}{2} < \frac{\delta_0}{\delta_0+2\pi}\,l_{\max} = 0.0200\,l_{\max}.
$$

The onset is 0.178 l_max on the 16-cell and 0.292 l_max on the 5-cell. It does not
contain ℓ_P, and it assumes that the total timelike area changes in steps of
ℓ_P². More false solutions, with further multiples of 2π, appear at smaller sizes.

**The onset is a speed.** The false solution appears when the true one expands
at v = 2.489 (600-cell). The same holds with Λ in place of dust, and for any
matter whose energy depends on l alone.

One step of the discrete sum, divided by the integral over continuous areas:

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

**One-loop amplitude.** With equal heights and the Van Vleck measure, the
magnitude of the amplitude from a slice of size l to l = 0.6 follows |Z| ∝ v(l)^(−1/2)
within 1% from l = 0.5 to 0.001. Since v tends to √8, |Z| tends to a nonzero
constant. The same scaling with the general-relativistic speed would give
|Z| ∝ l^(1/4), which vanishes. So even this answer depends on the lattice.

**A path through zero size.** Take two steps from l = 0.5 back to 0.5 and split
the integral over the middle slice into a part that reaches l = 0 and a part
around the classical recollapse. The ratio of their magnitudes, for the
published measure and an extra weight l^p on the middle slice, is:

| ε | p = 0 | p = 1 | p = 2 |
| ---: | ---: | ---: | ---: |
| 3 | 7.3 × 10⁻³ | 6.6 × 10⁻⁵ | 4.4 × 10⁻⁵ |
| 1 | 4.5 × 10⁻³ | 2.2 × 10⁻⁵ | 2.6 × 10⁻⁷ |
| 0.3 | 2.4 × 10⁻³ | 3.4 × 10⁻⁶ | 9.6 × 10⁻⁹ |

This is what the end point of an integral gives, with the ratio falling roughly
as ε^(p+1/2) at small ε. There is no stationary point behind it. The numbers
therefore reflect the assumed measure and do not predict a bounce. The height
measure gives similar values, and so do continuous areas.

## Limits

- One homogeneous triangulation at a time, fixed as the universe shrinks.
  [Refining it](ADAPTIVE_COSMOLOGY.md) restores agreement with general relativity
  near zero size. Its effect on the false solutions depends on how the area
  step scales.
- Only timelike trapezoids are included. Configurations with v² > 8 have
  irregular light cones and could matter near zero size.
- The discrete sum was tested for one step, and the path through zero size for
  two. Long chains of discrete steps were not tested.
- Dust is classical, with a fixed mass. A scalar field, whose energy also
  depends on its own momentum, was not studied.

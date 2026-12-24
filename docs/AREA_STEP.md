# How the area step scales under refinement

[Refinement](ADAPTIVE_COSMOLOGY.md) avoids the false solutions if the total
timelike area keeps its step ℓ_P², and makes them worse if the mean face area
keeps its step ℓ_P²/720. Which rule does the effective spin foam imply?

- **The total keeps its step ℓ_P² at every level.** This follows from the
  model's own assumption that every face has an independent area quantum.
  The fixed mean step contradicts that assumption.
- **One condition is extra.** Single faces must spread by about 0.7 to 0.9
  steps around their common value. Below that the sum over the total area
  is not uniform and false solutions return. The homogeneous model does not
  contain this spread, so it has to be assumed or computed separately.
- **False solutions on a coarse lattice stay.** Beyond the onset on the
  600-cell the sum is still 10.7 times the integral, whatever the spread.

![Discrete sum over integral as a function of the spread of single face areas, and the spread needed at each level](area_step.svg)

This is a Tier B calculation in a symmetry-reduced model. The code is
[`area_step.py`](../src/timelike_foam/area_step.py). The ledger comes from
[the benchmark](../examples/area_step_benchmark.py), which `--verify` recomputes.

## What the published model says

[Asante, Dittrich and Haggard](https://arxiv.org/abs/2004.07013) take the area
eigenvalues to be independent, so the value on one triangle does not depend on
the state elsewhere. The [Lorentzian model](https://arxiv.org/abs/2104.00485)
gives timelike triangles the areas n ℓ_P², on any triangulation.

The [cosmological model](https://arxiv.org/abs/2306.06012) (Section II F) divides
the step of one trapezoid by the number of trapezoids, so that the total moves
by ℓ_P². The authors argue that nearly homogeneous configurations, in
which only some faces have moved, fill in the values between. They
call the argument heuristic and ask for a derivation. They use one
lattice and do not discuss refinement. We make the argument quantitative.

## Derivation

Let M faces carry labels n_i, and let N = Σ n_i be the total in units of ℓ_P².

**The set of totals.** A sum of independent integers takes every integer value,
for any M. It also adds up correctly when a face is cut: two pieces with step
ℓ_P² make a face with step ℓ_P². The fixed mean step gives the total a step of
7.83, 62.3 and 498 ℓ_P² on levels 1 to 3. The first two are not
multiples of ℓ_P², so no assignment of quanta to faces produces them. The third
needs the 358,560 faces to move in 720 locked groups of 498, a memory of the
600-cell that the refined lattice does not have.

**The weight of each total.** Suppose, as the published argument does, that the
action depends only on the total, and that single labels spread by s steps
around the mean N/M with a Gaussian weight. Each total then has the weight

$$
C(N)=\sum_{\sum n_i=N}\exp\Big[-\sum_i\frac{(n_i-N/M)^2}{2s^2}\Big].
$$

Poisson summation over the single labels gives every face its own winding
number k_i. C(N) becomes a sum of waves exp(2πi m N/M) with m = Σ k_i and weights

$$
c_m=\sum_{\sum k_i=m}\exp\Big[-2\pi^2 s^2\Big(\sum_i k_i^2-\frac{m^2}{M}\Big)\Big].
$$

A wave m shifts the mean deficit by 2πm/M. Three cases follow.

| Spread | Weights | Step of the total |
| --- | --- | --- |
| s = 0, faces locked | all c_m equal | M ℓ_P² |
| s large | c_m vanishes unless m is a multiple of M | ℓ_P² |
| in between, M large | c_m/c_0 ≈ I_m(z)/I_0(z), z = 2M exp(−2π²s²) | ℓ_P² with uneven weights |

The winding k_i = 1 on all faces costs nothing at any spread. That is the false
solution of the fixed total step, and it is the only shift that survives.

## The spread that is needed

C(N) varies by less than a fraction t when s² > ln(2M/t)/(2π²). The required
spread grows only with the logarithm of the number of faces.

| Level | Faces | Spread for 10% | c₁/c₀ at s = 0.6 | at s = 0.8 | at s = 1 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 720 | 0.70 | 0.51 | 0.0024 | 2.0 × 10⁻⁶ |
| 1 | 5,640 | 0.77 | 0.95 | 0.018 | 1.5 × 10⁻⁵ |
| 2 | 44,880 | 0.83 | 0.99 | 0.14 | 1.2 × 10⁻⁴ |
| 3 | 358,560 | 0.89 | 1.00 | 0.75 | 9.6 × 10⁻⁴ |

## Test on the dust universe

We sum one expanding step (radius up by 25%) over every total N with the weight C(N),
normalized to mean one. Each mesh is used at a size where the refinement rule
selects it. The table gives the magnitude over that of the integral.

| Spread | Level 0, size 0.7 | Level 1, size 0.4 | Level 2, size 0.2 |
| ---: | ---: | ---: | ---: |
| 0 | 10.0 | 22.2 | 31.5 |
| 0.5 | 4.24 | 3.68 | 12.0 |
| 0.7 | 0.917 | 1.65 | 5.73 |
| 0.8 | 0.995 | 1.034 | 1.31 |
| 0.9 | 0.9996 | 1.0011 | 1.010 |
| 1 | 0.9997 | 1.0000 | 1.0002 |
| uniform step ℓ_P² | 0.9998 | 0.9999 | 0.9999 |

The mean label per face is 10, 10 and 3. On the 600-cell just beyond the
onset of the false solution (mean size 0.97 of the onset) the ratio is 11.1 at
s = 0.7 and 10.7 at s = 1, equal to the 10.7 of the uniform step. Just before it
(1.03) the ratio is 1.09 and 0.999.

Changing the cutoff from 8 to 12 times the true area on level 1 moves the ratio
by 0.02% or less at s = 0.5, 0.7 and 0.8. A finer reference moves it by less than
10⁻⁶. The count C(N) agrees with direct enumeration for four faces, and its
waves with the winding sum for three.

## Where the spread could come from

In the full model the gluing term lets areas depart from a common geometry. Our
[refinement study](EFFECTIVE_REFINEMENT.md) measured the window exp(−σ αγ a ε²)
of a hinge of area a (in ℓ_P²) with σ between 0.0086 and 0.0457 for one hinge
shape. That corresponds to a spread s² = 2σαγa. At αγ = 0.1 the condition would hold
for faces larger than roughly 50 to 280 ℓ_P² on the 600-cell and 90 to 460 ℓ_P² on level 3.

This is an estimate taken from three glued simplices, not from this
lattice. If it carries over, refinement must stop while faces are still much
larger than ℓ_P². The published matched example on level 3 at ε = 0.001 has
0.036 quanta per face, so independent quanta cannot describe it for either step.

## What stays open

- **The spread itself.** It needs the gluing term on a triangulated version of these slices.
- **Unequal faces.** On refined lattices the faces grow at different rates,
  and the calculation above treats only their mean. If uniform scaling were the
  only allowed change of shape, a common winding would itself cost
  exp(−2π²s² × 90) on level 1 at slow expansion and more on finer levels. The
  fixed total step would then overstate the false solutions. Other changes
  of edge lengths may remove this cost.
- **Uneven false solutions.** A winding on a few faces only could have its own
  solution with a strongly curved cell. A homogeneous model cannot see it.
- **The Gaussian spread is assumed** to be equal and independent on all faces. We tested one step, with the
  height measure, on levels 0 to 2. Level 3 uses only the exact weights.

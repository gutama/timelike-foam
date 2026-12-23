# Refining the lattice while the universe evolves

The [Λ](EFFECTIVE_COSMOLOGY.md) and [dust](EFFECTIVE_DUST_COSMOLOGY.md)
cosmologies keep one 600-cell at every size. Here the spatial triangulation is
refined whenever its cells grow too fast to follow the curvature of spacetime.
We ask which earlier results change.

- **Agreement with general relativity is restored at both ends.** At 3% of the
  largest size of a dust universe the 600-cell expands at 62% of the correct
  speed, and the refined lattice at 98%. With Λ the same happens at late times:
  at √Λ a = 10 the figures are again 62% and 98%.
- **The singularity stays.** The bounded expansion speed near the big bang was
  a property of the fixed lattice. Refinement brings the general-relativistic
  growth of the speed back, as far as we can refine.
- **The fate of the false solutions depends on how the area step scales.** If
  the *total* timelike area keeps its step ℓ_P², refinement removes them. If
  *each trapezoid* keeps its step, refinement makes them worse. The model does
  not say which is right.

![Speed relative to general relativity with and without refinement, and the size below which slow false solutions exist](adaptive_cosmology.svg)

This is a Tier B calculation in a symmetry-reduced model. The code is
[`adaptive_cosmology.py`](../src/timelike_foam/adaptive_cosmology.py). The ledger
comes from [the benchmark](../examples/adaptive_cosmology_benchmark.py), which
`--verify` recomputes.

## What was known and what is new

[Liu and Williams](https://arxiv.org/abs/1501.07614) evolved closed Λ universes
on regular and on subdivided triangulations, each kept fixed during the
evolution. [Tsuda and Fujiwara](https://arxiv.org/abs/1612.06536) used geodesic
domes in three spacetime dimensions. A short arXiv search found no cosmology
that changes the lattice as it evolves, and no study of how refinement affects
discrete areas in these models.

## The refined lattices

Level 0 is the 600-cell. Each further level splits every tetrahedron into eight
and moves the new vertices onto the round sphere.

| Level | Tetrahedra | Edges | Mean edge / a | Error of largest dust radius |
| ---: | ---: | ---: | ---: | ---: |
| 0 | 600 | 720 | 0.654 | 1.98% |
| 1 | 4,800 | 5,640 | 0.341 | 0.54% |
| 2 | 38,400 | 44,880 | 0.172 | 0.14% |
| 3 | 307,200 | 358,560 | 0.086 | 0.03% |

A slice is one of these triangulations scaled by a, the radius of the round
sphere of equal volume. Between slices all vertices move along struts of equal
Lorentzian length. Every block is then flat and neighbours agree on their shared
faces, so the Regge action of a step can be summed exactly. Level 0
reproduces the earlier shell model. Dust is spread by volume over the blocks.

From level 1 on the edges are not all equal, and uniform scaling is an
assumption. We vary only a and the length of the step, so this is a reduced
action and not a solution of every Regge equation.

## The refinement rule

The error of a lattice is controlled by the speed of its mean edge length,
dl/dτ. At a fast expansion the energy differs from general relativity by about
0.2 (dl/dτ)², with nearly the same coefficient at levels 2 and 3. We use the coarsest level with
dl/dτ ≤ 0.5. A cell then stays below half a Hubble length.

The rule refines towards the big bang, where the expansion speeds up, and also at
late times with Λ, where cells are stretched. A contracting universe goes
through the same levels in reverse.

| Dust, size / largest | Level | Speed / GR, refined | Speed / GR, 600-cell |
| ---: | ---: | ---: | ---: |
| 0.5 | 1 | 0.982 | 0.955 |
| 0.3 | 2 | 0.992 | 0.933 |
| 0.1 | 3 | 0.993 | 0.827 |
| 0.03 | 3 | 0.977 | 0.622 |

The time to grow from 0.03 to 0.5 is 9.3% too long on the 600-cell and 1.8% too
long with refinement. The remaining error near the largest size, about 6% at
0.8, comes from the 600-cell turning around too early. A rule based on speed does not
catch this.

**At a switch** the dust mass and the three-volume stay the same. The speed jumps
by 2 to 3% and the momentum by less than 1%. With a looser limit of 1 these grow
to 8% and 3%. The size at which we switch is part of the rule. It is not
summed over, and we did not compute quantum reflection at a switch.

## Near the singularity

If the pattern of levels 2 and 3 continues, the speed error stays below about 3% at any size, and the
universe still reaches zero size in a finite time with diverging density.

The one-loop prefactor of the fixed 600-cell scales as one over the square root
of the speed and stays finite at zero size. With refinement the speed follows
general relativity, so the same scaling would make the prefactor fall as
a^(1/4). This is an inference from the scaling. We did not evaluate a prefactor
over refined histories, and it is not a probability for a singular slice.

Refinement cannot continue forever if edges may not be shorter than ℓ_P. Near the big bang
the rule needs l ≤ 0.5 a/(da/dτ), and l reaches ℓ_P when 8πGρ ≈ 0.75/ℓ_P². This
density does not depend on the mass. The model says nothing beyond that point.

## False solutions

Discrete areas see deficits only modulo a shift, which creates false solutions.
On the 600-cell the total timelike area changes in steps of ℓ_P². There are two
ways to extend this to finer lattices:

- **Fixed total step.** The total still changes by ℓ_P². The shift is 2π.
- **Fixed trapezoid step.** Each trapezoid still changes by ℓ_P²/720, so the
  total changes in larger steps. The shift is 2π · 720/n_e.

Slow false solutions, the kind found before, exist below these fractions of the
largest dust size:

| Level | Fixed total step | Fixed trapezoid step |
| ---: | ---: | ---: |
| 0 | 0.0196 | 0.0196 |
| 1 | 0.0049 | 0.037 |
| 2 | 0.0012 | 0.071 |
| 3 | 0.0003 | 0.132 |

(The 600-cell value is 0.0200 in units of its own largest size.)

**Fixed total step.** The onset is always at dl/dτ > 2.1. The refinement rule
stops at 0.5, so a refined universe never gets there.

**Fixed trapezoid step.** From level 1 on there are also *fast* false solutions.
We found them at every size tested, 0.1, 0.3 and 0.8 of the largest. At level 3 the first
one has dl/dτ between 0.23 and 0.34, within the range the rule allows.

One discrete step divided by the integral over continuous areas confirms both.
The step grows by 25% in size, and the sums use the height measure.

| Level, step | Mean size / onset | Ratio | Ratio without fast steps |
| --- | ---: | ---: | ---: |
| 1, total | 0.97 | 13.5 | 13.5 |
| 1, total | 1.03 | 0.998 | 1.000 |
| 2, total | 0.97 | 13.2 | 13.2 |
| 2, total | 1.03 | 1.002 | 1.000 |
| 1, trapezoid | 0.97 | 7.23 | 7.21 |
| 1, trapezoid | 1.03 | 1.24 | 1.000 |
| 2, trapezoid | 0.97 | 5.39 | 5.22 |
| 2, trapezoid | 1.03 | 1.93 | 1.001 |

The last column switches off steps faster than a speed between the true and the
first fast false solution. The ratio above onset then returns to one, so the
excess comes from the fast steps. Longer windows and finer references change these
ratios by less than 0.02%.

## Limits

- Three refinements were computed, which reach 2.8% of the largest dust size
  and √Λ a = 10. Smaller and larger sizes are extrapolated.
- The classical results use the limit of short time steps. Discrete sums were
  tested for one step, on levels 1 and 2.
- The whole slice is refined at once. Local refinement, and its effect on
  inhomogeneities, was not studied.
- The gluing term plays no role, because uniform scaling fixes all shapes. On
  refined lattices this is an assumption.

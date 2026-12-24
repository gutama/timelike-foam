# Refining the lattice while the universe evolves

The [Λ](EFFECTIVE_COSMOLOGY.md) and [dust](EFFECTIVE_DUST_COSMOLOGY.md)
cosmologies keep one 600-cell at every size. Here the spatial triangulation is
refined whenever its cells grow too fast to follow the curvature of spacetime.
We ask which earlier results change.

- **Refinement improves the classical speed.** At 3% of the GR maximum dust
  radius the speed rises from 62.2% to 97.7% of the GR value. The vacuum
  example at √Λ a = 10 is the same point of the reduced constraint.
- **The zero-radius limit remains open.** The rule reaches about 2.8% of the
  GR maximum dust radius with these four meshes. Continuing to zero would
  require further refinements.
- **The extra saddles depend on the total area spacing.** With a fixed
  total step the sampled adaptive range avoids onset. Scaling the step
  with the number of edges admits additional slow and fast saddles.
  [Independent face quanta](AREA_STEP.md) imply the fixed total step, provided
  single faces spread by about one step.

The [paper and reproduction checks](../paper/discrete_area_cosmology/README.md)
compare the two spectra at matched physical boundaries on level 3.

![Speed relative to general relativity with and without refinement, and the size below which slow false solutions exist](adaptive_cosmology.svg)

This is a Tier B calculation in a symmetry-reduced model. The code is
[`adaptive_cosmology.py`](../src/timelike_foam/adaptive_cosmology.py). The ledger
comes from [the benchmark](../examples/adaptive_cosmology_benchmark.py), which
`--verify` recomputes.

## What was known and what is new

[Liu and Williams](https://arxiv.org/abs/1501.07614) evolved closed Λ universes
on regular and on subdivided triangulations, each kept fixed during the
evolution. [Tsuda and Fujiwara](https://arxiv.org/abs/1612.06536) used geodesic
domes in three spacetime dimensions and [later studied a tessellated
600-cell](https://arxiv.org/abs/2011.04120) with averaged angles. We keep
the distinct tetrahedron shapes and select a level at each size. There is
no action for a transition between levels in this calculation.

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
dl/dτ ≤ 0.5. The bound applies to the mean edge speed. Individual edges
can grow faster. This is a mesh selection rule, independent of any
additional speed window used in a quantum amplitude.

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
catch this. For the classical comparison we use dust radii from 0.03
to 0.8 in units of the GR maximum. A radius beyond a given mesh's
turning point has no expanding branch on that mesh, and the rule never
selects that mesh there. At 0.99, for example, level 0 has already turned
around and the rule selects level 1.

The clock integral is split at the switches, because the speed jumps there.
It gives 1.01828 times the GR duration for the 0.5 rule.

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
- **Fixed mean area step.** The total step is n_e ℓ_P²/720. The shift is
  2π · 720/n_e. The label `trapezoid` in the code denotes this collective
  rule. The mean changes by ℓ_P²/720, while individual areas
  vary at different rates on a refined mesh.

Slow false solutions, the kind found before, exist below these fractions of the
largest dust size:

| Level | Fixed total step | Fixed mean area step |
| ---: | ---: | ---: |
| 0 | 0.0196 | 0.0196 |
| 1 | 0.0049 | 0.037 |
| 2 | 0.0012 | 0.071 |
| 3 | 0.0003 | 0.132 |

(The 600-cell value is 0.0200 in units of its own largest size.)

**Fixed total step.** The onset is always at dl/dτ > 2.1. The refinement rule
stops at 0.5, so the four meshes avoid this onset on the selected branch.

**Fixed mean area step.** From level 1 on there are also *fast* false solutions.
We found them at every size tested, 0.1, 0.3 and 0.8 of the largest. At level 3 the first
one has dl/dτ between 0.23 and 0.34, within the range the rule allows.

The following one-step sums hold the mesh fixed near its own slow-sector
threshold. These points can fall outside the adaptive range. Each row
compares a discrete magnitude with a finer-grid estimate of the integral.
The radius grows by 25% and the sums use the height measure.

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

## One step on the selected mesh

For dust at a mean radius of 0.08 times the GR maximum, the initial,
mean and final radii all select level 3. At ε = 0.001, in GR radius
units, the discrete-to-integral magnitude ratios are 1.00015 for the
fixed total step and 5.64070 for the fixed mean step. Both calculations
use the same boundaries, height measure and physical cutoff. Tapering
the mean edge speed from 0.45 to 0.5 gives 1.00000 and 2.73861.

The scaled grid admits 497 positive winding sectors before a speed taper.
The first three roots found have mean edge speeds 0.364, 0.424 and 0.476.
Their existence alone cannot predict the amplitude. At ε = 0.00002 the
scaled-grid ratio changes from 2.437 to 0.226 with the same speed taper.
See Sections 10 and 11 of the paper for the derivation and controls.

## Limits

- Three refinements were computed, which reach 2.8% of the largest dust size
  and √Λ a = 10. Smaller and larger sizes are extrapolated.
- The classical results use the limit of short time steps. Discrete sums were
  tested for one step on levels 1 and 2, with a matched comparison on level 3.
- The one-step sums on level 2 use edges shorter than ℓ_P, down to 0.44 ℓ_P
  at the threshold. They test the arithmetic of the area steps, not a
  physical regime. The level 1 sums start above ℓ_P at the threshold.
- The whole slice is refined at once. Local refinement, and its effect on
  inhomogeneities, was not studied.
- The gluing term plays no role, because uniform scaling fixes all shapes. On
  refined lattices this is an assumption.

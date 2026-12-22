# A simple cosmology from the effective spin foam

**The model gives a sensible expanding universe while it is small, and a wrong
one when it is large.** We put a closed universe with a cosmological constant
Λ on a fixed triangulated sphere (the 600-cell) and evolve it in up to 32 time
steps.

- **The classical bounce is kept.** The universe contracts to a² = 3.06/Λ
  (general relativity: 3/Λ) and expands again. We find no additional quantum
  bounce. This model has no singularity to resolve, so it does not test
  singularity resolution.
- **One boundary observable survives refinement in time.** The mean
  four-volume between two fixed slices converges, including its first quantum
  correction, if all time steps are given equal height. If every step is summed
  independently, as the plain spin foam sum does, the correction grows with
  the number of steps.
- **Discrete areas fail for large universes.** Once the universe is about 7.1
  times its size at the bounce, the sum over discrete areas is up to 13 times
  the Regge integral. The threshold does not contain ℓ_P, so it is not a
  Planck-scale effect and does not go away in the classical limit.

![Ratio of the discrete sum to the Regge integral, and the quantum correction to the four-volume](effective_cosmology.svg)

This is a Tier B calculation in a symmetry-reduced model. The code is
[`effective_cosmology.py`](../src/timelike_foam/effective_cosmology.py). The
ledger comes from [the benchmark](../examples/effective_cosmology_benchmark.py),
which `--verify` recomputes.

## What was known and what is new

The one-step model is the shell model of
[Dittrich, Gielen and Schander](https://arxiv.org/abs/2109.00875), summed over
discrete areas by
[Dittrich and Padua-Argüelles](https://arxiv.org/abs/2306.06012). They found that
sum and integral agree well when a Lorentzian solution exists, and that the
differences grow with the size of the final slice and are largest at
Λℓ_P² = 100. They noted a "pseudo saddle" there and left several time steps for
future work. We add the exact condition for that extra saddle, the chain of
many steps, and the four-volume as an observable. We searched arXiv for later
multi-step work with this model on 2026-12-22 and found none, but that search
was short.

## The model

Each slice is a 600-cell with edge length l. Each step is 600 equal frusta of
height h. With ℓ_P² = 8πGħ, the action of a step is

$$
8\pi G\,S = n_e\,b\,\delta - 2 n_t (A_2-A_1)\,\beta - \Lambda V,
$$

- b is the area of one of the n_e = 720 timelike trapezoids and
  δ = 2π − 5 arccos[(8h² + d²)/(24h² − d²)] its deficit, with d = l₂ − l₁,
- A is the area of one of the n_t = 1200 triangles in a slice and
  β = arsinh[d/(24h² − d²)^½],
- V is the four-volume.

We keep only timelike trapezoids, d² < 8h². Beyond that the light cones are
irregular.

**The gluing term plays no role here.** By symmetry every configuration has
matching shapes, so the constant α drops out. γ enters only through the
spacing of slice areas, and we integrate over interior slices continuously.
This cosmology therefore does not test the part of the model that failed in
[EFFECTIVE_REFINEMENT.md](EFFECTIVE_REFINEMENT.md).

**The area spacing is an assumption.** Following the published model, the total
timelike area n_e b changes in steps of ℓ_P², so one trapezoid changes by
ℓ_P²/n_e. Lengths are in units of Λ^(−1/2), and the only quantum parameter is
Λℓ_P².

## Checks (Tier A)

- Areas, dihedral angles and boosts agree with explicit Minkowski coordinates of a
  frustum to 1e-11.
- The derivatives, which assume the Schläfli identity, agree with finite
  differences of the action.
- The size at the bounce agrees with the published table for the 5-, 16- and
  600-cell.

## Refining the time steps

The first pair of slices has triangle areas 1/Λ and 1.6/Λ. "Direct" expands from
one to the other. "Bounce" first contracts through the neck. V is in units of
Λ⁻². The last two columns are c in ⟨V⟩ = V + i c Λℓ_P².

| Path | steps | V | c, equal steps | c, independent steps |
| --- | ---: | ---: | ---: | ---: |
| direct | 1 | 204.43 | −0.789 | −0.789 |
| direct | 2 | 205.30 | −0.871 | −1.342 |
| direct | 4 | 205.54 | −0.898 | −2.307 |
| direct | 8 | 205.60 | −0.906 | −4.189 |
| direct | 32 | 205.62 | −0.910 | −15.43 |
| bounce | 2 | 707.12 | −1.110 | −1.825 |
| bounce | 8 | 621.11 | −0.812 | −5.226 |
| bounce | 32 | 616.73 | −0.884 | −20.82 |

(V is for independent steps. Equal steps give the same limit.)

- **V converges as 1/steps².** One step is already within 0.6% for the direct
  path. The bounce needs about eight steps for 1%.
- **The limit is not general relativity.** It is 5.3% above the de Sitter value
  195.23 for the direct path and 3.0% above 598.58 for the bounce. That is the error
  of a fixed 600-cell, which finer time steps cannot reduce.
- **Why V behaves well.** V is −∂S/∂Λ of the action between fixed slices, so its
  leading value is fixed by the boundary data and inherits the convergence of the
  classical solution. The Δ₃ deficit spread had no such protection.
- **Why independent steps drift.** Moving an interior slice along the solution
  is almost a symmetry. Its action cost falls as 1/steps³: 1.2, 0.15, 0.019 and
  0.0003 at 2, 4, 8 and 32 steps. Each new slice adds one more nearly flat
  direction, and its weight depends on Λ.
- **Measure.** The correction uses |∂²S/∂l₁∂l₂|^½ per step. This is our
  choice, and c depends on it.

Two checks go beyond the quadratic expansion. For two equal steps, direct
integration gives c = −0.869 (direct) and −1.109 (bounce) at Λℓ_P² = 0.02,
against −0.871 and −1.110 in the table. For independent steps at Λℓ_P² = 2, chained
sums over the discrete areas give a real part within 0.5% of the classical value for one to
five steps, while |Im⟨V⟩| grows from 2.4 to 10.4. These chains use a smooth cutoff
on the interior slices. A sharper edge changes the real part by 1.5% at four steps and by
9% at five, so we quote no longer chains.

## Why large universes go wrong

Write a = n ℓ_P² for the total timelike area. By Poisson summation,

$$
\sum_n f(n) = \sum_k \int f(n)\, e^{-2\pi i k n}\, dn .
$$

The extra phase only replaces δ by δ − 2πk. **An integer timelike area spectrum
therefore knows deficits only modulo 2π.** For k = −1 the shifted action has its
own classical solution as soon as

$$
\Lambda l^2 > \Lambda l_{\rm neck}^2\left(1 + \frac{2\pi}{\delta_0}\right),
\qquad \delta_0 = 2\pi - 5\arccos\tfrac13 = 0.128 .
$$

For the 600-cell this is Λl² = 65.3, or Λa² = 153. No ℓ_P appears. Above it the
sum adds a second universe, with its own turning point at 7.1 times the size of
the true one, to the one we want.

Ratio of the discrete sum to the Regge integral for one step that grows l² by 15%:

| Λl² at the first slice | Λℓ_P² = 0.2 | 2 | 20 |
| ---: | ---: | ---: | ---: |
| 5 | 0.998 | 0.997 | 1.020 |
| 50 | 1.000 | 0.995 | 0.981 |
| 60 | 1.003 | 0.997 | 0.975 |
| 62 | 13.0 | 11.9 | 12.4 |
| 70 | 6.1 | 4.3 | 4.2 |
| 100 | 2.5 | 3.0 | 2.0 |
| 150 | 6.0 | 6.3 | 5.4 |

- The jump lies between 60 and 62 because the step itself reaches past 65.3.
  The rise at 150 comes after the k = −2 threshold at Λl² = 129.
- Below the threshold the two differ by 0.2 to 0.3%, 0.6 to 0.8% and 2 to 2.6% at
  Λℓ_P² = 0.2, 2 and 20, roughly as the square root of Λℓ_P².
- Extending the cutoff on n by half changes the sums by less than 4e-5.
- Finer time steps do not remove the second solution. For Λl² from 70 to 80 its
  volume goes from 24186 at one step to 24882 at 32, against 10451 for the true one.

**How it can be avoided.** The threshold is set by Λl², the size of one building block, so more
building blocks push it to larger universes.

| Sphere | Λa² at the bounce | Λa² at the threshold | with half the area step | with ℓ_P² per single trapezoid |
| --- | ---: | ---: | ---: | ---: |
| 5-cell | 4.23 | 14.5 | 24.8 | 5.26 |
| 16-cell | 3.62 | 20.3 | 37.0 | 4.31 |
| 600-cell | 3.06 | 153 | 303 | 3.27 |

The last column shows why the published model divides the spacing by n_e:
without that, the failure starts just above the bounce. The 600-cell itself is
also poor by then. Its expansion rate is 8% too low at twice the
bounce size, 16% at three times and 46% at the threshold. An expanding universe
needs a triangulation that refines as it grows, and that is also what would keep
the discrete sum on the right solution.

## What this means for the project

- **Criterion (d), one observable.** The four-volume between fixed slices is the
  first quantity here that survives refinement, in time only and only with
  equal steps. It is a candidate, not yet a prediction.
- **Equal steps and discrete areas do not fit together.** Steps of equal height
  between different slices have different areas, which cannot all lie on the
  spectrum. The correction for equal steps was therefore computed with
  continuous areas.
- **Large hinges are a problem for a second time.** In
  [EFFECTIVE_SPIN_FOAMS.md](EFFECTIVE_SPIN_FOAMS.md) large curved hinges are
  suppressed at fixed γ. Here large building blocks pick up a false solution.

## Limits

- One edge length per slice: no gravitational waves, no matter, no gluing term.
- Space is never refined. All refinement here is in time.
- Trapezoids that are not timelike are left out.
- The four-volume correction is first order in Λℓ_P².
- Boundary slices smaller than the neck, where the published model finds the
  largest effects, are not studied.

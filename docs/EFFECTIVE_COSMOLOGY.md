# A simple cosmology from the effective spin foam

A closed universe with a positive cosmological constant Λ evolves on a fixed
triangulated three-sphere (the 600-cell). Three calculations probe different
aspects of the model.

- **Classical evolution.** As time steps get shorter, the contracting solution
  turns around at a² ≈ 3.06/Λ, close to the general-relativistic value 3/Λ.
  This classical system is nonsingular. The calculation leaves the existence
  of additional quantum bounces open. [Dust](EFFECTIVE_DUST_COSMOLOGY.md) gives the
  model a singularity.
- **Continuous one-loop volume.** With equal heights, the mean four-volume
  between two fixed slices and its first correction stabilize through 32
  steps. With independent heights the magnitude of the correction grows.
  This comparison uses a Van Vleck measure.
- **Discrete timelike areas.** A second stationary point appears above a
  threshold independent of ℓ_P. Its contribution depends strongly on the
  measure. At the first sampled point above onset and Λℓ_P² = 20, the ratio
  of the discrete amplitude magnitude to the corresponding integral is
  **114.20** with the published area measure and **12.38** with a height measure.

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
future work. We study the finite-step condition for that saddle, chains of
discrete sums and the four-volume as a boundary observable.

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

## Measures and numerical checks

For a single trapezoid set $b=n\varepsilon/n_e$ in dimensionless units, with
$\varepsilon=\Lambda\ell_P^2$. A refinement factor $R$ replaces $n$ by $n/R$
and gives $\Delta b=\varepsilon/(R n_e)$. Both the sum and its refined
reference use the same density, including the factor $\Delta b$.

- **Published area measure** (the default for `step_sum` and `compose_steps`).
  We use [Eq. (10) and the shell substitution in §2.7](https://doi.org/10.3390/universe10070296).
  The boundary variable is the squared area of a triangle, so
  $\overline{\mathbb A}=(A_1^2+A_2^2)/2=3(l_1^4+l_2^4)/32$. The timelike density is

$$
\mu_{\rm pub}(b)\,db =
\frac{e^{-i\pi/4}}{\sqrt{\varepsilon}}\,
\frac{4\,2^{1/4} b\,db}{(\overline{\mathbb A}/3+2 b^2)^{3/4}}.
$$

- **Height measure** (`measure="height"`). This alternative uses
  $\sqrt{(l_1+l_2)/h}\,dh$, with
  $h^2=4 b^2/(l_1+l_2)^2+(l_2-l_1)^2/8$.
  The two densities weight small areas differently.
- **Van Vleck measure.** The continuous one-loop and two-step quadrature
  calculations use $|\partial^2 S/\partial l_1\partial l_2|^{1/2}$ per step
  with $dh$ and $dl$ for internal variables. Their corrections depend on this choice.

The geometry tests compare frustum areas, angles and boost magnitudes with
Minkowski coordinates to 1e−11, check the Schläfli derivatives by finite
differences, and reproduce the published neck sizes for the 5-, 16- and 600-cell.
The solver also checks positive edge lengths, timelike trapezoids and the
requested expanding or single-bounce branch. A small residual alone cannot
distinguish these solutions. On coarse grids the solver can fail to resolve a
physical branch. For several steps it requires endpoints admitting a
continuous-time seed. The one-step solution uses the exact finite-step equation.

## Refining the time steps

The reference pair of slices has triangle areas 1/Λ and 1.6/Λ. "Direct" expands from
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
- **The fixed spatial grid leaves a residual error.** The limiting volume is 5.3% above the de Sitter value
  195.23 for the direct path and 3.0% above 598.58 for the bounce. That is the error
  of a fixed 600-cell, which finer time steps cannot reduce.
- **Why V behaves well.** V is −∂(8πG S)/∂Λ for the action between fixed slices, so its
  leading value is fixed by the boundary data and inherits the convergence of the
  classical solution. The Δ₃ deficit spread had no such protection.
- **Why independent steps drift.** Moving an interior slice along the solution
  is almost a symmetry. Its action cost falls as 1/steps³, taking values of 1.2, 0.15, 0.019 and
  0.0003 at 2, 4, 8 and 32 steps. Each new slice adds one more nearly flat
  direction, and its weight depends on Λ.

For two equal steps, direct integration near the stationary point gives
c = −0.869 (expanding) and −1.109 (bounce) at Λℓ_P² = 0.02, compared with
−0.871 and −1.110 in the table. Each branch is evaluated separately.

### Discrete chains depend on the interior window

At Λℓ_P² = 2 we integrate intermediate lengths on a 300-point grid from
1.22 to 2.4. The table gives Re⟨V⟩ for two taper widths at the ends of that
interval. The classical comparison uses the same grid-adjusted endpoints.

| Steps | Classical | Published, 0.22 | Published, 0.12 | Height, 0.22 | Height, 0.12 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 204.45 | 204.49 | 204.49 | 204.55 | 204.55 |
| 2 | 205.32 | 205.12 | 205.66 | 204.99 | 205.12 |
| 3 | 205.50 | 205.28 | 199.24 | 205.18 | 205.17 |
| 4 | 205.56 | 232.43 | 596.58 | 205.36 | 202.33 |
| 5 | 205.59 | 397.96 | 444.72 | 206.05 | 187.48 |

With the published measure the four-step value changes from 232 to 597
when the taper narrows. Even with the wider taper, the five-step value is 94%
above the classical comparison. Refining the area spacing by four at that
width gives 397.91. These windowed chains provide no evidence for convergence
of the full discrete observable. The 32-step calculations concern stationary
paths and the continuous one-loop expansion.

## When the second stationary point appears

Write $n=n_e b/\varepsilon$. Poisson summation introduces the phases

$$
\sum_n f(n) = \sum_k \int f(n)\,e^{-2\pi i k n}\,dn .
$$

This shifts the deficit to $\delta-2\pi k$. For a finite expanding step set
$v=(l_2-l_1)/h$ and let $n_\tau=600$ count tetrahedra. The height equation is

$$
\Lambda\frac{l_1^2+l_2^2}{2} =
\frac{12 n_e}{\sqrt{2}\,n_\tau}
\frac{\delta(v)-2\pi k}{\sqrt{1-v^2/8}}.
$$

The right side increases with $v$ for $k\le 0$ on $0<v<\sqrt{8}$. For $k=-1$
its infimum occurs at $v=0$. Hence a second finite stationary point exists when

$$
\Lambda\frac{l_1^2+l_2^2}{2}>
\Lambda l_{\rm neck}^2\left(1+\frac{2\pi}{\delta_0}\right)
=65.2848065\ldots,\qquad \delta_0=2\pi-5\arccos(1/3).
$$

At equality the required height diverges for unequal endpoints. In the
short-step limit the threshold corresponds to Λa² ≈ 153, or 7.07 times the
neck radius. With $l_2^2=1.15\,l_1^2$ it corresponds to **Λl₁² = 60.73005**.
At Λl₁² = 62 the second saddle has height 1.3106975853 in units of $\Lambda^{-1/2}$.
The threshold is independent of ℓ_P. The size of the amplitude change depends
on both ε and the measure.

The table compares $|Z_{\rm sum}|/|Z_{\rm integral}|$ for the same boundary
data and the same measure within each ratio. The columns give ε.

| Λl₁² | Published, 0.2 | Published, 2 | Published, 20 | Height, 0.2 | Height, 2 | Height, 20 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 0.999 | 0.999 | 1.005 | 0.998 | 0.997 | 1.019 |
| 50 | 1.000 | 0.996 | 0.985 | 1.000 | 0.995 | 0.981 |
| 60 | 1.002 | 0.997 | 0.980 | 1.003 | 0.997 | 0.975 |
| 62 | 114.83 | 113.78 | 114.20 | 13.02 | 11.93 | 12.38 |
| 64 | 45.74 | 46.14 | 47.68 | 7.23 | 7.65 | 9.17 |
| 70 | 17.28 | 15.49 | 15.37 | 6.05 | 4.29 | 4.16 |
| 100 | 4.16 | 4.65 | 3.76 | 2.48 | 2.98 | 2.05 |
| 150 | 13.31 | 14.47 | 12.77 | 5.96 | 6.30 | 5.36 |

- Below onset, the largest relative complex-amplitude differences on the
  sampled grid are 2.14% or less for the published measure and 2.63% or less
  for the height measure. The increase at 150 follows the k = −2 threshold.
- For the one-step scan the cutoff is the larger of 16,000 and 30 times the
  classical area count. Increasing it by half changes the discrete amplitudes
  by less than 4 × 10⁻⁸ in relative terms. Changing the integral approximation
  from R = 4 to R = 8 changes its amplitude by less than 0.025%.
  Independent Gauss–Legendre quadrature at Λl₁² = 62 and ε = 20 gives
  ratios of 114.197 and 12.382 with the two measures.
- For Λl² from 70 to 80, the k = −1 stationary volume increases from 24,186
  at one step to 24,882 at 32 steps, compared with 10,451 on the k = 0
  branch. This tests persistence of the stationary path. Its relative
  weight in the 32-step sum remains unknown.

**Dependence on the spatial lattice.** A smaller building block at fixed
radius can delay onset. The table gives short-step thresholds.

| Sphere | Λa² at the bounce | Λa² at the threshold | with half the area step | with ℓ_P² per single trapezoid |
| --- | ---: | ---: | ---: | ---: |
| 5-cell | 4.23 | 14.5 | 24.8 | 5.26 |
| 16-cell | 3.62 | 20.3 | 37.0 | 4.31 |
| 600-cell | 3.06 | 153 | 303 | 3.27 |

With one full area quantum per trapezoid, the 600-cell threshold falls
close to the bounce. For the reduced spacing the fixed 600-cell also has
a large classical error by the time it reaches onset. Its expansion rate is
8% too low at twice the bounce size, 16% at three times and 46% at the
short-step threshold. Testing spatial refinement requires additional models.

## What this means for the project

- **Criterion (d), one observable.** The continuous equal-height four-volume
  is a candidate within this choice of measure and time discretization.
  A corresponding converged discrete observable remains open.
- **Equal steps and discrete areas.** A common height generally gives different
  areas on successive steps. Imposing one spectrum on all of them adds
  constraints absent from the continuous calculation.
- **Large hinges are a problem for a second time.** In
  [EFFECTIVE_SPIN_FOAMS.md](EFFECTIVE_SPIN_FOAMS.md) large curved hinges are
  suppressed at fixed γ. Here large building blocks pick up a false solution.

## Limits

- One edge length per slice excludes gravitational waves. Matter and the gluing term are absent.
- Space is never refined. All refinement here is in time.
- Trapezoids that are not timelike are left out.
- The four-volume correction is first order in Λℓ_P².
- Boundary slices smaller than the neck, where the published model finds the
  largest effects, are not studied.

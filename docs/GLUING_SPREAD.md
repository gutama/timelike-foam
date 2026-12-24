# Does the gluing term spread the face areas enough?

[The area step](AREA_STEP.md) of the total stays at ℓ_P² only if single faces
spread by about 0.7 to 0.9 steps around their common value. The homogeneous
model cannot supply that spread. Here we compute it from the gluing term, on one
step of the 600-cell cut into 2,400 four-simplices.

- **Yes, for large faces.** With α the width constant of the gluing term, a step
  that grows the edges by 25% needs αγ a ≳ 83 to 152, where a is the area
  of a timelike triangle in ℓ_P². At αγ = 0.1 that is about 830 to 1,520 ℓ_P².
  The earlier estimate of 50 to 280 was too low.
- **The false solution is itself suppressed.** On the triangulated lattice
  its deficits, shifted by 2π, cost exp(−D αγ a) with D = 9 to 15. The
  true solution at the same growth has D below 0.03.
- **Shorter time steps need larger faces.** At 5% growth the condition is
  αγ a ≳ 311 to 411, while the faces themselves shrink with the step.

This is a Tier B calculation at quadratic order on one lattice. The code is
[`gluing_spread.py`](../src/timelike_foam/gluing_spread.py). The ledger comes from
[the benchmark](../examples/gluing_spread_benchmark.py), which `--verify` recomputes.

## Setup

A global order of the 120 vertices cuts each of the 600 frusta into four
4-simplices. Every timelike trapezoid becomes two timelike triangles, each with
its own quantum. One step has 1,440 of them, 2,400 further interior triangles, and 840
interior edges (120 struts and 720 diagonals). Both slices are held fixed. The gluing term is that of
[EFFECTIVE_SPIN_FOAMS.md](EFFECTIVE_SPIN_FOAMS.md).

The dust sits on the vertices instead of the cell centres. The homogeneous step then
solves the Regge equation of every strut and diagonal (residual below 10⁻¹²), not only
their symmetric sum.

## Spread of one face

The gluing term gives a face area the variance s² = c αγ a in units of one step.
"Free" lets all other areas and edges adjust. "Held" fixes all other areas.
The last two columns give the αγ a at which windings on single faces
add up to 10%. They include the phase from the deficit already present.

| Growth | Speed dl/dh | c free, median | c held, median | αγ a needed, free | held |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 0.408 | 0.0018 | 0.0014 | 311 | 411 |
| 10% | 0.408 | 0.0037 | 0.0029 | 170 | 229 |
| 25% | 0.408 | 0.0094 | 0.0074 | 83 | 152 |
| 50% | 0.408 | 0.0184 | 0.0077 | 67 | 109 |
| 25% | 0.2 | 0.0137 | 0.0053 | 57 | 183 |
| 25% | 0.6 | 0.0080 | 0.0063 | 97 | 148 |
| 25% | 0.9 | 0.0094 | 0.0065 | 75 | 133 |

Two random vertex orders change the 25% row to 84 to 85 (free) and 144 (held).

The held value is the safer one. If it holds, each label sum can be replaced by
an integral on its own, whatever the other faces do. The free value assumes that the edges
respond linearly to a winding of 2π. The response is several times the strut
square itself, so linear order is not reliable there.

At αγ = 0.1 the held condition needs first-slice edges above about 67 ℓ_P for
25% growth and 257 ℓ_P for 5%. At fixed αγ there is a shortest time step
below which the discrete sum no longer follows the integral.

## The false solution

The slow false solution has every timelike deficit shifted by 2π. In the
homogeneous model the gluing term cannot see it, because one shared frustum shape always fits.
Once the frusta are cut into simplices, the shifted deficits push the areas
off the length geometries. We evaluate the cost at the false solution
itself, with the speed it has on the 600-cell at each mean size.

| Size / onset | Speed dl/dh | D | D, two random orders |
| ---: | ---: | ---: | ---: |
| 0.97 | 0.53 | 11.4 | 10.8, 10.8 |
| 0.90 | 0.96 | 9.3 | |
| 0.80 | 1.36 | 12.2 | |
| 0.75 | 1.53 | 14.9 | |

The enhancement of 10.7 found in the homogeneous sum at 0.97 is outweighed once αγ a
exceeds about 0.2. In the range where the face sums are smooth, the
false solution is suppressed by more than exp(−700).

Between αγ a of about 1 and 100 this false solution is gone but single
faces are still nearly locked to the lattice of labels. There neither the integral nor a
uniform step of the total area describes the sum.

## Checks

- Areas, deficits, the Regge and gluing Hessians and the free spread agree
  with the general code of [EFFECTIVE_REFINEMENT.md](EFFECTIVE_REFINEMENT.md)
  on the same step of the 5-cell.
- The dust part of the Hessian agrees with finite differences of strut lengths
  rebuilt from areas.
- **Direct sums.** On the 5-cell we summed the exact amplitude over one label
  with the others held. The largest relative difference from the integral is 0.4105, 0.1685 and
  0.0284 at a = 600, 1,200 and 2,400 ℓ_P² with αγ = 0.1. The held spread
  predicts 0.4105, 0.1685 and 0.0284.

## Limits

- One step, on the 600-cell only. Refined slices were not computed. More faces raise the
  requirement logarithmically, and other shapes may change c.
- The diagonals are a choice. The false solution pays only because the frusta are cut, so D
  depends on how. Three vertex orders agree within 6%.
- Dust on vertices needs timelike struts. The true solution at the onset of
  the false one has spacelike struts, so its own damping there is not computed.
  The false solution is covered from 0.75 of the onset size upwards.
- No amplitude was summed over all faces at once. The conditions concern
  single windings and the uniform one. Other combined windings were
  not searched systematically.
- α is an input of order one, and only αγ enters.

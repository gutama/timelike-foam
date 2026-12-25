# How dust couples to the 4-simplices

[The gluing term](GLUING_SPREAD.md) can damp the slow false solution of the discrete
area sum. How much depended on an arbitrary rule for reading strut lengths off
the simplices. Here the dust moves through the simplices as free
particles, which removes that rule.

- **No averaging weights remain.** A particle inside a cell crosses four simplices one
  after another, and each piece of its path is measured by one simplex. The only
  input left is where in the cell the dust sits.
- **The false solution is damped more than the ordinary one.** At leading order in αγ this
  holds in every case below. The leading order fails in a narrow band near half the onset size.
- **The suppression is not universal.** It is strong for long steps near the onset
  size. The cost falls as the fourth power of the growth per step, so short steps lose
  it. Far below the onset both solutions cost nearly the same.

This is a Tier B calculation at quadratic order for one step on the 600-cell. The
code is in [`gluing_spread.py`](../src/timelike_foam/gluing_spread.py). The ledger comes
from [the benchmark](../examples/dust_coupling_benchmark.py), which `--verify`
recomputes in about a minute.

## The coupling

A particle keeps its barycentric position in the cell from one slice to the next. Between
the slices it takes the path of stationary proper time through the four simplices
of its frustum. When areas are free, two simplices may disagree on the shape of
their common tetrahedron. We identify a crossing point by its
barycentric coordinates on both sides, and make the total proper time stationary in it.

Since the path is stationary, moving a crossing point does not change the action at first
order. The dust force on the areas is then the sum over four straight pieces, with
∂τ/∂s_ij = −δ_i δ_j / 2τ for a piece of proper time τ, barycentric displacement δ
and edge squares s_ij.

The ambiguity was special to dust exactly on the struts, where 20 simplices meet. Dust
placed evenly just beside the vertices reproduces the earlier rule of equal weights,
D = 11.34 against 11.37 in the first row of the next table. Weights that reached
D = 0.02 do not come from such particles.

If the dust respects the symmetries of the tetrahedron, the homogeneous step solves the
equation of every strut and diagonal, wherever the dust sits. This was
thought to need dust on the vertices.

## Where the dust sits

D is the constant in the damping exp(−D αγ a) of the false solution, with a the mean area of a
trapezoid's triangles in ℓ_P². Speeds dl/dh are fixed here.

| Growth | Speed dl/dh | Cell centre | Spread evenly | Next to vertices | Smallest found |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | 0.53 | 2.45 | 3.53 | 11.34 | 2.45 |
| 25% | 0.96 | 1.10 | 1.80 | 9.24 | 1.10 |
| 25% | 1.36 | 0.99 | 1.68 | 12.15 | 0.99 |
| 5% | 0.53 | 0.0156 | 0.0261 | 0.108 | 0.0156 |

The last column is a minimum over symmetric distributions on a grid of
points, with positive density. In these four cases dust at the centres gives the smallest value.

Dust at the centres is the model of
[EFFECTIVE_DUST_COSMOLOGY.md](EFFECTIVE_DUST_COSMOLOGY.md), so speeds, sizes and
damping now belong to the same matter. That closes the mismatch noted in the gluing
study. Evenly spread dust behaves the same way for the false solution, but it has no
ordinary solution below 5.7 times the onset size, because particles near
the vertices would need to move faster than light. The comparison below therefore
uses the centres.

## Against the ordinary solution

Both solutions join the same two slices and carry the same dust mass. The cost C is
defined by the damping exp(−C αγ l₁²), with l₁ the edge of the first slice in ℓ_P.

| Growth | Size / onset | C, false | C, ordinary | Ratio |
| ---: | ---: | ---: | ---: | ---: |
| 25% | 0.97 | 0.643 | 0.0174 | 37 |
| 25% | 0.90 | 0.151 | 0.0198 | 7.7 |
| 25% | 0.80 | 0.0890 | 0.0243 | 3.7 |
| 25% | 0.60 | 0.0766 | 0.0406 | 1.9 |
| 25% | 0.49 | 0.0898 | 0.0589 | 1.5 |
| 25% | 0.40 | 0.115 | 0.0861 | 1.3 |
| 25% | 0.25 | 0.240 | 0.212 | 1.1 |
| 50% | 0.97 | 34.2 | 0.237 | 144 |
| 10% | 0.97 | 0.0121 | 0.000501 | 24 |
| 5% | 0.97 | 0.000744 | 0.0000327 | 23 |
| 2% | 0.97 | 0.0000193 | 0.00000086 | 22 |
| 10% | 0.90 | 0.00397 | 0.000570 | 7.0 |
| 5% | 0.90 | 0.000255 | 0.0000373 | 6.9 |

Two random vertex orders change the first row by about 5%.

**Soft modes.** At some speeds an inhomogeneous change of the edges costs almost no action, and
the expansion in αγ is poor. Adding the second derivatives of the action at αγ = 0.1 lowers
the false cost at 0.49 of the onset from 0.0898 to 0.0347, below the 0.0575 of the ordinary
solution. The same test changes all other rows by less than 10%. It is only an estimate, because the change of
the gluing term with the areas enters at the same order and is not included.

**What this means at αγ = 0.1.** The table asks when the false solution is damped by
e⁻³ relative to the ordinary one. It also gives the edge above which single faces of the
ordinary solution spread enough for smooth label sums ("held" condition), and the relative damping at
that edge.

| Growth | Size / onset | l₁ for e⁻³ | l₁ for enough spread | Relative damping there |
| ---: | ---: | ---: | ---: | ---: |
| 25% | 0.97 | 7 ℓ_P | 34 ℓ_P | 6 × 10⁻³² |
| 25% | 0.90 | 15 ℓ_P | 32 ℓ_P | 1 × 10⁻⁶ |
| 25% | 0.80 | 22 ℓ_P | 30 ℓ_P | 0.003 |
| 25% | 0.60 | 29 ℓ_P | 25 ℓ_P | 0.11 |
| 25% | 0.25 | 33 ℓ_P | 13 ℓ_P | 0.62 |
| 10% | 0.97 | 51 ℓ_P | 80 ℓ_P | 0.0006 |
| 5% | 0.97 | 205 ℓ_P | 159 ℓ_P | 0.16 |
| 2% | 0.97 | 1,276 ℓ_P | 397 ℓ_P | 0.75 |

For a fixed step, a large enough universe suppresses the false solution. For a
fixed universe, short enough steps do not. If the costs of successive steps simply add up,
the total over a given growth falls as the third power of the step. The
gluing term therefore does not remove the false solution in the limit of continuous time.

## Checks

- The path derivatives agree with paths found numerically through four mismatched simplices.
- On the 5-cell, the gradient and Hessian of the dust action agree with finite differences of such
  paths through simplices rebuilt from free areas.
- All edge equations hold for both solutions, and the area Hessian is
  symmetric to rounding.

## Limits

- One step, on the 600-cell, between fixed homogeneous slices. A chain of steps with
  free slices was not computed.
- Only the gluing factor is compared. One-loop determinants and the
  measure are left out, and they matter when the damping is weak.
- The expansion is in small αγ. Besides the band near half the onset size, D is not
  reliable for tall steps very near the onset (25% growth at speeds of 0.1 and below).
- The matching of crossing points by barycentric coordinates is the natural choice for flat simplices glued
  along tetrahedra. The first-order force does not depend on it, while the Hessian and
  so the spread of the faces may.
- The ordinary solution has spacelike struts here. Its dust paths and trapezoids are
  timelike.
- Asymmetric dust was not studied. It would not leave the step homogeneous.

# Does the gluing term spread the face areas enough?

[The area step](AREA_STEP.md) of the total stays at ℓ_P² only if single faces
spread by about 0.7 to 0.9 steps around their common value. The homogeneous
model cannot supply that spread. Here we compute it from the gluing term, on one
step of the 600-cell cut into 2,400 four-simplices.

- **Yes, for large faces.** Let α be the width constant of the gluing term and a
  the mean area of a trapezoid's triangles in units of ℓ_P². A step that grows
  the edges by 25% needs αγ a ≳ 83 to 146. At αγ = 0.1 that is a ≈ 830 to 1,460.
- **Shorter time steps need larger faces.** At 5% growth the condition is
  αγ a ≳ 310 to 387, while the faces themselves shrink with the step.
- **Dust on the vertices leaves the damping of the false solution open.** The amount
  is set by how the strut lengths are read off the 4-simplices. [Free dust inside the
  cells](DUST_COUPLING.md) removes that choice and gives a definite answer.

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
their symmetric sum. [Free dust at the centres](DUST_COUPLING.md) does so too. It
changes the held conditions below by about 1% and the free ones by up to 5% at speed 0.408.

The slanted triangles over spatial edges are spacelike for short steps and timelike
for tall ones. They turn null near dl/dh = 0.25 at 25% growth. Where they are
timelike they carry the same quantum, and we count windings on them too.

## Spread of one face

The gluing term gives a face area the variance s² = c αγ a in units of one step.
"Free" lets all other areas and edges adjust. "Held" fixes all other areas.
The last two columns give the αγ a at which windings ±1 on single timelike faces
add up to 10%. They include the phase per step that is already present, from the
deficit and the dust.

| Growth | Speed dl/dh | Timelike faces | c free, median | c held, median | αγ a needed, free | held |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5% | 0.408 | 1,440 | 0.0018 | 0.0014 | 310 | 387 |
| 10% | 0.408 | 1,440 | 0.0037 | 0.0029 | 169 | 216 |
| 25% | 0.408 | 1,440 | 0.0094 | 0.0074 | 83 | 146 |
| 50% | 0.408 | 3,840 | 0.0431 | 0.0178 | 67 | 103 |
| 25% | 0.2 | 3,840 | 0.0215 | 0.0082 | 57 | 175 |
| 25% | 0.6 | 1,440 | 0.0080 | 0.0063 | 95 | 137 |
| 25% | 0.9 | 1,440 | 0.0094 | 0.0065 | 73 | 118 |

Two random vertex orders change the 25% row to 84 (free) and 137 to 138 (held).

The held value is the safer one. If it holds, each label sum can be replaced by
an integral on its own, whatever the other faces do. The free value assumes that the edges
respond linearly to a winding of 2π. The response is several times the strut
square itself, so linear order is not reliable there. It also depends
slightly on how the winding is split between length changes and the rest. We use the
weights 1/a² of the refinement study.

At αγ = 0.1 the held condition needs first-slice edges above about 65 ℓ_P for
25% growth and 250 ℓ_P for 5%. At fixed αγ there is a shortest time step
below which the discrete sum no longer follows the integral.

## The false solution

The slow false solution has every trapezoid deficit shifted by 2π. We write its gluing
cost as exp(−D αγ a) and evaluate it at the false solution itself.

**The shifted deficits cost nothing.** They are equal on all trapezoid triangles, and
such a vector lies exactly along the length geometries, where the gluing term vanishes. The
whole of D comes from the dust.

**The dust part is a choice.** Twenty simplices share each strut. Off the length
geometries each gives it a different length, and the dust action must combine them. All
combinations with weights adding to one give the same Regge equations but different D.

| Speed dl/dh | Vertex order | D, equal weights | Smallest D, any real weights |
| ---: | --- | ---: | ---: |
| 0.53 | 24-cells | 11.4 | 0.02 |
| 0.53 | random, two seeds | 10.8, 10.8 | 1.2, 1.1 |
| 0.96 | 24-cells | 9.3 | 1.3 |
| 1.36 | 24-cells | 12.2 | 2.1 |
| 1.53 | 24-cells | 14.9 | 2.6 |

Giving each strut to a single simplex raises the first row to 869. A dust action that
depends on the trapezoid areas, with the same force on the struts, would give D = 0.
The gluing term alone therefore does not remove the false solution. At equal
weights it would be negligible for faces large enough to meet the condition above. Free dust
placed evenly next to the vertices gives equal weights, see [DUST_COUPLING.md](DUST_COUPLING.md).

**The speeds come from a different dust model.** We took them from dust at the cell
centres, where they belong to 0.97, 0.90, 0.80 and 0.75 of the onset size. Here the dust sits
on the vertices, and its mass is set anew in each row to solve the step. With vertex
dust of fixed mass the false solution lies above the onset instead, at 1.02, 1.11, 1.46 and 2.11
times its size for these speeds, and at those sizes there is no true solution with timelike struts.
The table is thus a cost at given geometries, not a prediction for the
cell-centre dust universe. [DUST_COUPLING.md](DUST_COUPLING.md) does the calculation for
cell-centre dust.

## Checks

- Areas, deficits, the Regge and gluing Hessians and the free spread agree
  with the general code of [EFFECTIVE_REFINEMENT.md](EFFECTIVE_REFINEMENT.md)
  on the same step of the 5-cell.
- The dust part of the Hessian agrees with finite differences of strut lengths
  rebuilt from areas.
- **Direct sums.** On the 5-cell we summed the exact amplitude over one label
  with the others held, at αγ = 0.1. The table gives the largest relative
  difference from the integral. With dust the phase per step exceeds π there, so a
  winding dominates and the difference grows. On the 600-cell the
  phase stays below 0.3.

| a | No dust, sum | predicted | With dust, sum | predicted |
| ---: | ---: | ---: | ---: | ---: |
| 600 | 0.4105 | 0.4105 | 1.1507 | 1.1506 |
| 1,200 | 0.1685 | 0.1685 | 1.3242 | 1.3238 |
| 2,400 | 0.0284 | 0.0284 | 1.7539 | 1.7524 |

## Limits

- One step, on the 600-cell only. Refined slices were not computed. More faces raise the
  requirement logarithmically, and other shapes may change c.
- The diagonals and the dust action off the length geometries are choices. The first moves
  the held condition by about 6%. The second decides the size of D.
- Dust on vertices needs timelike struts, dl/dh below 1.63.
- Windings on spacelike triangles are not counted. Their steps are γ/2, so a
  winding costs 4/γ² times more at equal spread.
- No amplitude was summed over all faces at once. The conditions concern
  single windings. Combined windings were not searched systematically.
- α is an input of order one, and only αγ enters.

# Does the deficit spread survive refinement?

**No.** On Δ₃ the effective spin foam gives Δε = 0.370 √(αγℓ_P²/a) for a
timelike hinge with ε_c = −0.6. That coefficient does not hold once the
complex is refined and all bulk areas are integrated together, and no value
of αγ restores it on any of the 72 refined complexes tested. The spread
gains a part that does not depend on γ:

$$
a\,\langle(\varepsilon-\langle\varepsilon\rangle)^2\rangle
 = \mathrm i\,f + O(\alpha\gamma)\,\ell_P^2 ,
$$

with |f| between 0.16 and 2.4. At αγ = 0.1 the spread is 4.4 to 11.6 times
the Δ₃ value on that shape, and 2.4 to 42 times over all six shapes. The
1/√a scaling survives. The √γ scaling and the number 0.37 are specific to
Δ₃, which has no interior edge.

Two results do hold. The real mean deficit stays within 0.06% of the
classical Regge value, and the curvature window exp(−s αγ a ε²) keeps its
form, although its constant s changes and does not settle.

This is a Tier B quadratic calculation on finite complexes, checked against
a direct sum over five areas. The code is in
[`effective_refinement.py`](../src/timelike_foam/effective_refinement.py) and the
ledger comes from
[the benchmark](../examples/effective_refinement_benchmark.py), which `--verify`
recomputes. The model is the one in
[EFFECTIVE_SPIN_FOAMS.md](EFFECTIVE_SPIN_FOAMS.md).

## Why

Expand log 𝒜 about a solution of the length-Regge equations in curved
coordinates along the metric surface, a = a(s_c + Δs) + Nη, where s_e are the
interior edge squares, B = ∂a/∂s spans the tangent space of the metric surface
(the kernel of the gluing Hessian K ∝ 1/(αγ)), and N spans the non-metric
directions. By the Schläfli identity S = S_c + ε_c·δ + δ·R·δ/2 with
δ = a − a_c and R = ∂ε/∂a. Expanding δ = BΔs + Nη + ½(∂²a/∂s∂s)ΔsΔs, the
linear source iε_c vanishes on B (the length-Regge equations) and adds
E = Σ_t ε_t ∂²a_t/∂s∂s to BᵀRB, giving the full length-Regge Hessian
H = BᵀRB + E. In y = (Δs, η) the amplitude is a complex Gaussian with matrix M
whose metric block is −iH, non-metric block is Nᵀ(K − iR)N, and mixed block is
−iBᵀRN. Pushing M⁻¹ to area space gives the propagator P = V M⁻¹ Vᵀ (with
V = [B, N]), so for any observable O(a) with gradient v = ∂O/∂a,

- cov(O) = vᵀ P v,
- ⟨O⟩ = O_c + ivᵀ P ε_c,
- damping = exp(−½ Re ε_c·P·ε_c).

On Δ₃ the only bulk area is a non-metric direction. K controls it, and the
spread goes as √(αγ). A refined complex has interior edges. Moving an
interior edge length changes the areas consistently, so the gluing term
does not see it. K vanishes there and M is −i times the length-Regge
Hessian H, which contains no γ. Those directions contribute if to the
variance. They are the ordinary quantum fluctuations of length Regge
calculus at scale ℓ_P.

Interior edges that only move a new vertex within a flat region are gauge.
They drop out of all three results whatever gauge is chosen. Each interior
vertex contributes exactly four such modes in every complex here.

**The Hessian on a curved background.** Metric configurations form a curved
surface in area space. The source ε_c then adds Σ_t ε_t ∂²a_t/∂s∂s to
BᵀRB, where B = ∂a/∂s. This term is of the same order in 1/a and changes f
by up to 30% for a hinge cut in two. It vanishes on flat backgrounds and
for the 1-to-5 ladder below. A test checks the sum against finite
differences of the length-Regge equations.

## Refinements

All keep the Δ₃ boundary geometry and the six shapes used before.

- **1-to-5 moves** in one, two and three of the simplices, with the new
  vertex at the barycentre. The hinge itself is untouched: same area, same
  classical deficit.
- **Cutting the hinge** into 2, 3 or 4 triangles from one corner, for each
  of the three corners. Cut boundary edges are divided too. The curved Δ₃
  geometry no longer solves the Regge equations once the hinge has an
  interior edge, so the edges are relaxed to a solution first. ε is then the
  dynamical area-weighted mean deficit (Σ_h a_h ε_h)/(Σ_h a_h) of the pieces
  (differentiated with respect to both a_h and ε_h so that a ε = Σ_h a_h ε_h
  holds off-shell as well), and a is their total area.

## Results at αγ = 0.1

Timelike hinge, ε_c = −0.6. "Coefficient" is Δε√(a/αγ). s is the window
constant. "Lowest" is the smallest a|⟨(ε − ⟨ε⟩)²⟩| found for αγ from 10⁻⁴ to
10²; holding the Δ₃ spread needs 0.0137.

| Complex | bulk areas | ε classical | f | coefficient | lowest | s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Δ₃ | 1 | −0.600 | 0 | 0.370 | – | 0.0086 |
| 1-to-5, one simplex | 11 | −0.600 | −0.673 | 2.60 | 0.673 | 0.0088 |
| 1-to-5, two simplices | 21 | −0.600 | −1.185 | 3.44 | 1.185 | 0.0125 |
| 1-to-5, all three | 31 | −0.600 | −1.829 | 4.28 | 1.829 | 0.0146 |
| edge 01 cut, 2 / 3 / 4 pieces | 5 / 9 / 13 | −0.500 / −0.483 / −0.485 | 0.284 / 0.352 / 0.358 | 1.69 / 1.88 / 1.90 | 0.284 / 0.352 / 0.358 | 0.0101 / 0.0129 / 0.0165 |
| edge 02 cut, 2 / 3 / 4 pieces | 5 / 9 / 13 | −0.501 / −0.485 / −0.491 | −0.260 / −0.323 / −0.315 | 1.61 / 1.80 / 1.78 | 0.260 / 0.323 / 0.315 | 0.0181 / 0.0283 / 0.0457 |
| edge 12 cut, 2 / 3 / 4 pieces | 5 / 9 / 13 | −0.681 / −0.702 / −0.700 | 1.112 / 1.454 / 1.456 | 3.33 / 3.81 / 3.82 | 1.112 / 1.454 / 1.456 | 0.0066 / 0.0074 / 0.0111 |

The other shapes behave the same way:

| Shape | Δ₃ coefficient | refined coefficient | smallest spread reachable by αγ, relative to Δ₃ at 0.1 |
| --- | ---: | ---: | ---: |
| timelike −0.6 | 0.370 | 1.61–4.28 | 4.4 |
| timelike −0.25 | 0.569 | 1.34–4.09 | 2.3 |
| spacelike 0.2 | 0.498 | 1.30–4.73 | 2.6 |
| spacelike −0.2 | 0.495 | 1.27–4.94 | 2.5 |
| Euclidean 0.2 | 0.120 | 1.46–2.73 | 12 |
| Euclidean −0.4 | 0.075 | 1.63–3.13 | 22 |

1. **f is not universal.** Its size and sign depend on where the cut or
   vertex goes. Moving one 1-to-5 vertex at random (20 placements) changes
   |f| from 0.11 to 18 on the ε_c = −0.6 shape. The large values come from
   thin simplices. No new universal number replaces 0.37.
2. **Cutting further changes f little.** From 3 to 4 pieces |f| moves by at
   most 11.1%, but the three corners do not agree with each other.
3. **The variance is almost purely imaginary.** ⟨(ε − ⟨ε⟩)²⟩ is taken with
   complex weights, so Δε here measures oscillation of the path integral,
   not a probability distribution.

## Can γ and α run?

At quadratic order only the product αγ appears, so there is one parameter
to tune. γ also sets the spacing of spacelike labels separately, but that
matters only when the gluing width is below about one step.

- **Spread: cannot be held.** |if + O(αγ)| never falls to the Δ₃ value for
  αγ between 10⁻⁴ and 10². Lowering αγ only exposes f. (The upper end of
  that scan extrapolates the quadratic expansion beyond its small-αγ regime;
  the six edge-02 cuts on the two spacelike shapes dip 8–49% below |f|. The
  two- and three-piece cuts reach their minimum around αγ = 25–63, and the
  four-piece cuts are still falling at the end of the scan. All six stay more
  than 30 times above the Δ₃ target.)
- **Curvature window: can be held, by construction.** Taking
  αγ → αγ·s(Δ₃)/s keeps the damping fixed. The required factor lies between
  0.19 and 1.30 for the ε_c = −0.6 shape and between 0.17 and 3.9 over all
  shapes. s still changes by up to 61% between 3 and 4 pieces, so no
  converged flow is visible at this size.
- **The hinge left after integrating the rest.** On the 1-to-5 ladder the
  boundary pins the metric value of the hinge area, so integrating
  everything else leaves an effective one-hinge model with new constants
  (s, k). For ε_c = −0.6, (0.00855, 2.83) becomes (0.00879, 2.84),
  (0.0125, 3.00) and (0.0146, 3.41). Running αγ absorbs the change in s but
  not the 21% drift of k. For the Euclidean 0.2 shape k changes sign.

## Direct sum over five areas

Cutting edge 01 in two leaves five bulk areas, all timelike on these two
shapes. The benchmark sums the exact amplitude over every label within 4.5
standard deviations of the tangent damping ellipsoid (checked to enclose
the curved metric surface over the active regulator range). Metric
directions are not damped by the gluing, so a factor
exp(−Σ_t (a_t/a_ct − 1)²/2w²) is needed, and the quadratic result is
computed with the same factor. That factor adds the real parts below.

| ε_c on Δ₃ | a | γ | w | labels | direct a⟨(ε−⟨ε⟩)²⟩ | quadratic | difference | Δ₃ value |
| ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| −0.6 | 10000 | 0.01 | 0.016 | 332,879 | 0.0991 + 0.2481i | 0.0987 + 0.2483i | 0.15% | 0.0014 |
| −0.6 | 3000 | 0.03 | 0.03 | 151,395 | 0.1034 + 0.2514i | 0.1024 + 0.2518i | 0.42% | 0.0041 |
| −0.6 | 1000 | 0.1 | 0.05 | 103,698 | 0.1371 + 0.2469i | 0.1339 + 0.2485i | 1.28% | 0.0137 |
| −0.6 | 1000 | 0.2 | 0.05 | 413,720 | 0.1765 + 0.2495i | 0.1708 + 0.2510i | 1.95% | 0.0273 |
| −0.25 | 3000 | 0.05 | 0.03 | 173,095 | 0.1184 + 0.2190i | 0.1170 + 0.2201i | 0.70% | 0.0162 |

No label is excluded. The imaginary part stays near 0.25 while the Δ₃ value
falls by a factor of 20. (The small imaginary shift of ⟨ε⟩ carries a visible
O(1/a) one-loop contribution at small γ alongside the O(αγ) tree term,
while the real mean matches within 0.08%.)

## What this means for the model

- Criterion (c) of the project plan, refinement, **fails for the spread** and
  is only partly met for the window.
- Criterion (d) holds on Δ₃ only. The spread of a hinge deficit is not a
  refinement-independent observable of this model. Candidates that might be
  are the mean deficit, which did hold here, and quantities fixed by
  boundary data alone.
- The γ-independent part is length-Regge gravity itself, so this result is
  not evidence against the gluing mechanism. Continuum studies of area Regge
  calculus do find graviton dynamics at leading order
  ([Dittrich and Kogios 2022](https://arxiv.org/abs/2203.02409)), and removing
  the dependence on the triangulation is the subject of consistent boundary
  renormalisation
  ([Asante, Dittrich and Steinhaus 2022](https://arxiv.org/abs/2211.09578)).

## Limits

- Quadratic order, at most 31 bulk areas, 15 simplices and one level of
  subdivision. There is no continuum limit here.
- Some refined complexes sit near area–length folds (the ledger logs
  `worst_condition` of ∂Q/∂s, median 681, up to 4.9×10⁵ on four-piece
  Euclidean cuts). Exact inverse Jacobians keep the local quadratic expansion
  accurate there, but finite-area sums on those shapes would face narrow
  admissible domains.
- f changes sign between triangulations, so some untested one may have
  f ≈ 0. Tuning the triangulation would not be a prediction.
- The direct sum covers one kind of refinement and timelike areas only.
- Trivial measure and fixed boundary data. Causally irregular
  configurations are left out, as before.

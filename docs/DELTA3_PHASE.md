# Does a glued EPRL critical phase reproduce the Regge action?

**Yes for the selected Euclidean gravitational branch at fixed internal spin.**
Changing one boundary edge while keeping every spin fixed gives a phase
difference of **0.1000624734 rad**. The Regge calculation gives the same
difference including its boundary term. The internal-spin test gives a
second result. Neither curved geometry is stationary under the allowed
spin step. Identifying a critical phase alone leaves a dynamical question open.

This is a Tier B fixed-complex, leading-phase benchmark in response to the
[theory review](../paper/theory_review/README.md). It evaluates the
exponent at real critical points. A separate local quadratic estimate
illustrates interference. A [follow-up calculation](DELTA3_INTEGRALS.md) integrates
and sums the Euclidean amplitude at finite spin. Resolving individual
saddles in that sum, Lorentzian timelike gluing, matter and refinement
remain open.

## The three four-simplices

Use oriented cells 01234, 01245 and 01253. Their internal tetrahedra
0124, 0125 and 0123 glue consecutive cells around 012. The link of
012 is the cycle 34, 45, 53. The [incidence code](../src/timelike_foam/simplicial_complex.py)
finds one internal and 18 boundary triangles, three internal and nine
boundary tetrahedra, and **zero internal edges**. Every edge belongs to
the boundary. Fixing the boundary leaves no free bulk edge equation here. Varying the internal area independently probes
an extra spin-foam condition.

The following diagram shows the dual edges. The cycle bounds the single
closed dual face.

```mermaid
flowchart LR
  A["01234"] ---|"0124"| B["01245"]
  B ---|"0125"| C["01253"]
  C ---|"0123"| A
```

## Two distinct shapes with the same spins

Take positive Euclidean squared lengths 1 on all edges except the rim
$(d_{34},d_{45},d_{53})$. Each rim square lies in $(0,8/3)$. The central
triangle has area $A_0=\sqrt{3}/4$. Every triangle containing a rim edge has
area ratio $q(d)=\sqrt{d(4-d)/3}$ to $A_0$. All other ratios are 1.
Let $L=12/7$ and $U=16/7$. Both give $q=8/7$. Changing $d_{34}$ from
$L$ to $U$ at fixed other edges changes the coherent normals but preserves
all 19 area labels. This distinguishes shape information from spin data.

Use Euclidean Spin(4) EPRL, $\gamma=1/2$, $\tau_k=-i\sigma_k/2$,
$j_f=J A_f/A_0$ and $j_f^\pm=(1\pm\gamma)j_f/2$. Here $J$ is the
central spin. At $J=28$ all spins are 28 or 32 and their chiral pairs
are (21,7) or (24,8). The four incident spins satisfy the polygon and
parity conditions in both sectors. The shapes give length ratios. The
physical scale is fixed by the large-spin peak
$A_f^{\rm phys}=8\pi\hbar G\gamma j_f$. The finite-spin area eigenvalue
with $\sqrt{j(j+1)}$ would define a different comparison.

| Observable | A, rim (L,L,U) | B, rim (U,L,U) | B minus A |
| --- | ---: | ---: | ---: |
| Deficit in radians | 0.1956899704 | −0.3101612816 | −0.5058512520 |
| Internal phase | 2.7396595861 | −4.3422579425 | −7.0819175287 |
| Boundary phase | 355.3844096172 | 362.5663896192 | +7.1819800020 |
| Total critical phase | 358.1240692033 | 358.2241316767 | +0.1000624734 |
| Regge action divided by ℏ | 358.1240692033 | 358.2241316767 | +0.1000624734 |
| Phase advance for one internal spin step | 0.3913799409 | −0.6203225632 | |

The two large contributions nearly cancel. Dropping the boundary term
would even reverse the sign of the inferred response. In the JSON,
`phase`, `bulk_phase`, `boundary_phase` and `regge` are **per unit J**.
The deltas above and the JSON delta fields include the factor 28.

## Two independent computations

### From tetrahedra to the critical phase

The [benchmark](../examples/delta3_stationary_phase.py) reconstructs each
tetrahedron in three dimensions by Cholesky factorization. It extracts
outward unit normals $n_{ab}$ and areas. Here $a$ indexes the omitted vertex
and $b$ the second omitted vertex. Opposite induced orientations give
dual spinors on shared tetrahedra.

Gauge-fix $R_0=I$ and solve $R_a n_{ab}=-R_b n_{ba}$. For each of the
six remaining pairs the two dot products with the already matched
directions and unit norm give two candidates. Enumerate the 64 sign
assignments. Require a proper rotation fitting all four normals at each
node. Each geometric cell has two solutions. No four-dimensional
dihedral angle enters this construction.

Let $[x,y]=x_0y_1-x_1y_0$ and let $\xi_{ab}$ be a normalized positive
eigenspinor of $n_{ab}\cdot\sigma$. For each solution lift the rotations
to $X_a\in SU(2)$ and compute

$$
z_{ab}=\frac{[X_a\xi_{ab},X_b\xi_{ba}]}{[\xi_{ab},g_{ab}\xi_{ba}]}.
$$

The intrinsic $g_{ab}$ matches two labelled tangents on the common
triangle and sends the other outward normal to the inward normal.
The denominator fixes the coherent Regge phase convention. Ordering
the two solutions by the sign of the imaginary part of $z_{01}^2$
selects one consistent mixed-chirality branch. Swapping them conjugates
the result. Equal-chirality branches are outside this comparison.

Use $\arg(z^2)/2$ for each half angle, weighted by $2j^\pm$. For a face
with $m_f$ wedges add $\pi\gamma j_f(c_f-m_f)$ where $c_f=2$ inside
and 1 on the boundary. This explicit corner convention converts a sum
of exterior angles to an unwrapped turning angle. Its exponential is
unity for the multiples of four used here. Thus the absolute unwrapping
is a choice. A second check compares the actual complex product of integer
powers with the exponentiated Regge action **without** adding corners.
For A and B both errors are below $10^{-12}$ on the reference run.

The [tests](../tests/test_delta3_stationary_phase.py) also replay that
product using common spinors on shared tetrahedra and their antiunitary
duals on the other side. They rephase all internal rays, apply the
intrinsic reference only to open faces and leave the closed face untouched.
Both orientation signs pass.

### From edge lengths to the Regge action

A separate [four-dimensional reconstruction](../src/timelike_foam/spacetime_four_simplex.py)
uses the same edge map with the repository's negative Euclidean metric
at $\kappa=+1$. It computes areas and interior dihedral angles $\theta$
directly. The unsubtracted Regge–Hartle–Sorkin action is

$$
S_R/\hbar=\gamma\sum_f j_f\left(c_f\pi-\sum_{v\supset f}\theta_{vf}\right).
$$

The central deficit also follows independently from
$2\pi-\sum_{d}\arccos(1-3d/4)$ by projecting the rim vertices onto
the plane normal to 012. A single global flat coordinate embedding would
preclude the curved test.

With only $d_{34}$ varying, the Schläfli identity predicts
$\partial_{d_{34}}(S_R/\hbar J)=\gamma q'(d_{34})\sum_{i=0}^2\psi_{i34}$,
where $\psi$ denotes boundary turning. At A this gives 0.2102671676.
The spinor central difference gives 0.2102671716 at step 0.00025.
Reducing the step by four reduces the discrepancy by about sixteen.
This derivative uses continuous weights between lattice points.
The finite A-to-B comparison uses admissible labels at both ends.

**Negative control.** Replace one boundary tetrahedron in a cell of
type L by its equal-area partner of type U. The weighted closure residual
is below $10^{-14}$. The 64 candidates yield zero matched solutions.
Closure and area agreement alone do not fix a Regge shape.

## Where stationarity stops

Each internal tetrahedron carries four shared two-sphere rays. The
opposite side uses $\mathcal J(z_0,z_1)=(-\bar z_1,\bar z_0)$.
Concretely, sandwich the tensor product of
$(2j+1)\int d\Omega\,|j,n\rangle\langle j,n|/(4\pi)=I_j$ between
the SU(2) invariant projectors. The two projectors reduce to one by
idempotence. This uses unit edge weight in an orthonormal SU(2)
intertwiner basis. The group averages absorb the projectors by diagonal
SU(2) equivariance. Use one ray per leg before quotienting common frame
rotations. No closure constraint is imposed on perturbed rays. Boundary
phases stay fixed during the variation.

There are 72 real group coordinates after fixing one Spin(4) element per
cell, plus 24 ray coordinates. Differentiate the sum of log brackets
divided by $J$ using right exponentials and normalized spinors
$\xi+(u+iv)\mathcal J\xi$. All 96 derivatives vanish within $10^{-12}$.
Nine real null directions correspond to shared frame rotations. The
remaining 87-dimensional complex Hessian is nonsingular with negative
definite real part in the tested cases. The test suite independently
checks directional derivatives, the Hessian and the spin coupling by
finite displacement of the nonlinear brackets.

**Internal spin.** With the other three legs of each shared tetrahedron
fixed at $J\in4\mathbb Z$, the chiral spins of the fourth leg must both
be integral. Thus $j_{012}=0,4,\ldots,3J$. The step is specific to these
labels and $\gamma$. At the geometric saddle the product of the three
raw closed-face overlaps raised to powers 6 and 2 directly measures
the phase ratio for a step of four. It agrees with
$\exp(i4\gamma\epsilon)$ to $10^{-12}$. Neither A nor B gives unity.
This is a local lattice stationarity test with the continuous variables
at their critical values. It does not imply a vanishing finite amplitude.

The flat control $(2,2,2)$ gives unity, but $q=2/\sqrt{3}$ is irrational.
It is a continuous control only. A quantized sequence takes
$d=2-1/n$ on all three rims, $J=4n$ and $4n^2-3p^2=1$, so $q=p/n$.
For $n=13,181,2521$ the spin-step defects decrease from 0.3901 to
0.02867 to 0.002061. The geometries change along this sequence.

### Local quadratic estimate

Take unit face weight and retain one orientation. Let $H$ denote the projected log Hessian per $J$ and $b$ the mixed
derivative with respect to $j_{012}/J$. Completing the Gaussian square
gives $K=-b^T H^{-1}b$ with a bilinear transpose. The mixed derivative
annihilates the nine discarded directions. For A the result is
$K=-1.88961-0.63384i$. With $\alpha$ the measured phase step, calculate

$$
C_J=\frac{|\sum_m \exp(i m\alpha+K(4m)^2/(2J))|}
{\sum_m |\exp(K(4m)^2/(2J))|},\qquad 0\le J+4m\le3J.
$$

For fixed shape A the quadratic estimate falls from 0.914 at spin 28
to 0.0165 at spin 1792. This is the coherence of a local expansion with
frozen measure, face weight and determinant. Extrapolating a quadratic
jet across a spin sum can miss higher-order phases and other saddles.
No decay rate or suppression of the full amplitude follows from this table.

The [direct comparison](DELTA3_INTEGRALS.md) evaluates neighboring
internal-spin integrals with the same boundary states and compares their
complex ratios with this local estimate. Recovering a length equation also
requires a complex with a free internal edge.

## Reproduce

From the repository root with the package dependencies installed, run

```bash
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python examples/delta3_stationary_phase.py --verify
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python -m unittest discover -s tests -p test_delta3_stationary_phase.py -v
```

Omit `--verify` to print the [numerical ledger](../examples/delta3_stationary_phase.json).
Verification checks keys and discrete results exactly, with relative
tolerance $10^{-7}$ and absolute tolerance $10^{-9}$ on floats.
Residuals, and values that are zero up to round-off on the reference run,
must instead stay below 100 times their reference value or $10^{-13}$,
whichever is larger. The tests also check independent physical invariants.
The reference run used Python 3.12.16, NumPy 2.3.5 and SciPy 1.17.0.

## Primary references

- [Barrett et al., Asymptotic analysis of the EPRL four-simplex amplitude](https://arxiv.org/abs/0902.1170) develops the coherent Regge phase convention and the Euclidean critical branches.
- [Oliveira, EPRL/FK asymptotics and the flatness problem](https://arxiv.org/abs/1704.04817) studies the same complex of three four-simplices around one triangle.
- [Engle, Kamiński and Oliveira, Addendum](https://arxiv.org/abs/2012.14822) distinguishes the single-spin saddle from the summed amplitude. Its integral parametrization and spin lattice differ from the explicit coherent resolution and parity sector used here.

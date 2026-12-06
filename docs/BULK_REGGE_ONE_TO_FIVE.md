# Fixed-boundary bulk dynamics: the 1-to-5 four-simplex benchmark

This is the next research step after the [hinge-star boundary response](HINGE_STAR_BACKREACTION.md).
The earlier rim variables were boundary edges; this subdivision has genuinely
interior variables. The first milestone deliberately treats the nonsingular
Euclidean branch, with ordinary complex Clifford spin matrices.

## Incidence and variational problem

The five outer vertices are fixed, and the interior vertex has label 5.
Child simplex i consists of vertex 5 and all outer vertices except i.
There are five interior edges (5,i), ten interior hinges (5,i,j), ten
shared interior tetrahedra, and five outer tetrahedra. Each internal
hinge is incident on three children. A single dual K5 graph has a link
for every shared tetrahedron; its triangular cycles encircle the ten
interior hinges. Its links are shared, not ten independent hinge rings.

Use the package's negative-definite Euclidean convention g=-I, hence
the five independent radial signed squares are s_i<0. The outer ten
edge squares stay fixed. For each child, choose its four boundary vertices
in the given Euclidean frame and project the interior vertex onto their
affine hyperplane by subtracting the radial distance equations. Its height
is the positive square root of its remaining squared distance, toward the
omitted outer vertex. A nonpositive or numerically unresolved height is
rejected. Shared faces match by construction.

With interior angles theta_{sigma,h}, eps_h=2pi-sum theta for interior
hinges and psi_b=pi-sum theta for boundary triangles, use

```
S_G = -(sum_int A_h eps_h + sum_bdy A_b psi_b)/(8 pi G).
dS_G/ds_i = -sum_{h contains (5,i)} eps_h dA_h/ds_i/(8 pi G).
dA_(5,i,j)/ds_i = (s_ij + s_j - s_i)/(16 A_(5,i,j)).
```

The Euclidean Schlaefli identity cancels all angle variations; the fixed
outer triangle areas have no area derivative. Unlike a boundary-reference
subtraction, this action makes flatness stationary through the interior
deficits themselves. Finite differences of the full action validate the
gradient at nonflat configurations.

For an interior flat point x, s_i=-|x-v_i|^2 and J_i=2(v_i-x).
Different x in the strictly interior barycentric simplex generate a
four-dimensional vacuum family at unchanged outer boundary. The vacuum
Hessian annihilates J. At the regular centered fixture its spectrum has
four null directions and one *negative* eigenvalue with the chosen Euclidean
action sign. Thus the flat geometry is stationary, not a positive-Hessian
minimum. We do not project away arbitrary off-flat directions as exact
gauge transformations.

## One spin connection for all hinges

Orthonormalize common tetrahedral tangent frames in matching vertex order
and complete them with the oriented fourth unit vector. The proper affine
map from child j to i is R_ij=Q_i Q_j^T, b_ij=x_i-R_ij x_j. Opposite
apex sides, matching residuals, the inverse links, and the near-flat
condition ||R-I||_2<1 are checked. The spin lift uses the principal real
skew logarithm Omega=log R in this patch and Hermitian Cl(4,0) matrices:

```
U_ij = exp(sum_ab Omega_ab gamma_a gamma_b / 4).
```

This convention gives U gamma(v) U^dagger = gamma(R v). Every triangle
of K5 independently checks the composed affine map fixes all three
vertices of its hinge, tr R_loop = 2+2 cos eps_h, and
tr U_loop = 4 cos(eps_h/2). These are consistency tests on a shared
connection, not a fit of individual holonomies. The near-flat patch does
not settle global spin-lift signs on arbitrary curved complexes.

## Effective matter experiment (model)

Use a single four-component complex fiber on each of the five dual sites.
For the block Hermitian adjacency A_U assembled from the ten spin links
and their adjoints, define

```
D = i (m I + w A_U)
F = (m^2+4) I - A_U - lambda diag(k_i I_4)
k_i = sum_{h incident on child i} A_h eps_h / 3
S_eff = S_G + alpha (-log |det D| + log det F).
```

This permutation-equivariant symmetric graph hopping differs from the
centered-difference Dirac ring; it is a new explicit model choice, not a
deduction of the continuum Dirac operator. m>4w keeps the fermionic
determinant nonzero, and F>0 is a separate domain requirement. The uniform
charge division assigns each interior hinge once. Under local unitary
spin-frame changes both D and F transform by similarity.

Use G=.005, m=3, w=.25, lambda=.5, alpha=.01 on the regular unit-edge
boundary. The symmetric scalar root is bracketed locally, but certification
evaluates **all five** interior gradient components independently. We do
not infer a minimum, generic uniqueness, or a continuum limit. The default
fixture gives s_i approximately -.39994012, all ten eps_h approximately
-.00259591, and a focusing eigenvalue greater than 9. Matter produces
nonzero interior curvature at fixed outer boundary. Negative deficit here
is a response of the defined action and its negative vacuum stiffness,
not a universal prediction of the matter coupling.

Run:

```sh
python -m unittest discover -s tests -p test_bulk_regge.py -v
python examples/bulk_regge_one_to_five.py
```

## Research gates beyond this milestone

The general-complex engine in
[BULK_GRAVITATIONAL_DYNAMICS.md](BULK_GRAVITATIONAL_DYNAMICS.md) reproduces
this benchmark on the regular `1-to-5` (ledger section 1) and takes up the
open gates below. Numbers are in `examples/bulk_dynamics_ledger.json`.

- **A / exact finite geometry:** incidence, signed areas, Schlaefli gradient,
  flat displacement family, common spin connection and covariance.
- **C / specified effective model:** symmetric matter hopping, curvature source,
  near-flat symmetric stationary root. Numerically finite-differenced matter
  gradients and vacuum Hessians; no global existence/stability theorem.
- **Closed (Tier C):** nonsymmetric coupled configurations with all interior
  equations. The asymmetric `1-to-5` root certifies every interior equation,
  and its lifted displacement spectrum and displacement/bulk mixing are
  reported; off-flat displacement is not treated as gauge. The boundary
  response (variation with the outer data) is still open.
- **Closed at finite level (Tier C), with a caveat:** mixed Lorentzian child
  signatures with one shared connection and transported positive `H(N)`
  observer metrics. Both causal hinge types occur on the mixed-causal `1-to-5`,
  whose bulk equation certifies with the interior vertex pinned; the
  free-vertex problem has no certified stationary point (open).
- **Closed at finite level (Tier A identity, Tier C model evidence):** intrinsic
  rank-three Carroll limit. The Carroll Schlaefli gradient has an exact
  radial primitive, and the full `2-to-4` branch and restricted `1-to-5`
  family contract at `O(c^-2)` from both signs. The unrestricted finite-kappa
  `1-to-5` branch remains open. Naive and controlled scaling are compared
  under matched initialization and iteration budgets; failure to converge
  is not a proof of instability.
- **Closed (Tier C):** comparison of two graph fermion discretizations and a
  fixed-boundary refinement ladder (`1-to-5`, `1-to-9`, `1-to-13`) with exact
  mode counts. Free-vertex stationary points on the nested levels remain open.
- **Open:** derive spin-foam measures or physical evolution only as separate
  tasks.

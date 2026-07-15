# Orientation-paper continuation

## New finite-cutoff proposition

For two vertices sharing a timelike tetrahedron `tau`, let `B_v,sigma` be the
covariant coefficients of the branch-resolved shared-boundary state and let
`G_tau` be the timelike-intertwiner Gram matrix. The four branch amplitudes are

\[
 A_{\sigma_1\sigma_2}^{(N)}
 =B_{v_1,\sigma_1}^{\dagger}G_\tau^{-1}B_{v_2,\sigma_2},
 \qquad \sigma_1,\sigma_2\in\{+1,-1\}.
\]

This expression is exactly invariant under an invertible change of intertwiner
basis at each finite cutoff.

## Three inequivalent maps in the implementation

1. **Coordinate inversion:** `g -> g^-1` is evaluated on an inversion-closed
   Cartan/Haar quadrature. The integral is unchanged.
2. **Boundary antipode:** an antiunitary map exchanges `D_k^+ <-> D_k^-`, reverses
   all face coorientations and tetrahedral handedness, conjugates the reduced
   branch phase through `S_alpha -> -S_alpha`, and changes the branch gluing
   matrix.
3. **Branch selection:** `sigma=+1,-1` multiplies channel `alpha` by
   `exp(i sigma S_alpha)`. The channel actions are external geometric inputs in
   the reduced backend; they are not claimed as full CH stationary actions.

## Reference result at cutoff 16

With `k=3/2`, `gamma=1.2`, the declared coherent packets, and branch order
`(+1,-1)`, the renormalized matrix is

\[
\begin{pmatrix}
0.827976-0.046643i & -0.110201-0.758869i\\
-0.096933+0.758627i & 0.821845+0.032365i
\end{pmatrix}.
\]

The boundary antipode changes an entry by as much as `1.206`, whereas the
integrated-coordinate inversion null difference is `5.2e-18`. Dense and
factorized coefficient paths agree to `1.39e-17`.

## Admissible paper claim

The implementation establishes a finite-cutoff, basis-independent mechanism for
transporting typed orientation data through a shared timelike tetrahedron. It
separates a physical antiunitary boundary antipode from a null integration
coordinate inversion and exposes all four simplex-branch combinations.

## Claim that remains open

The numerical matrix is produced by a reduced coherent CH boundary source. It is
not the full Conrady--Hnybida four-simplex amplitude. A physical branch-selection
claim requires independently computed CH coefficients and the internal
face/intertwiner sums of the two-vertex foam. Version 0.3 supplies continuous CH
finite sections, Plancherel quadrature, and complete finite K5 tensor contraction,
but it does not derive the physical mixed-sector node tensors from the regulated
CH group integral.

## New supporting stack through version 0.4

- `lorentz.py` and `reconstruction.py` can reconstruct and invariant-check the
  shared Lorentzian geometry. The signed-length path now reconstructs generic,
  non-null four-simplices on both sides, imposes all four shared-triangle
  metrics, and Poincare-aligns the accepted pair with opposite apex sides.
- `eprl.py` and `sl2cfoam.py` supply complete gauge-fixed four-booster tensors
  for the spacelike EPRL sector, cross-validated against a pinned production
  `sl2cfoam-next` build after exact recoupling-tree translation.
- `ch.py` accepts full K5 CH channel tensors or versioned external coefficients.
- `matter_graph.py`, `curvature.py`, and `backreaction.py` provide the determinant
  and hinge controls needed to test whether an orientation observable survives
  matter and curvature insertions.

This closes the classical Regge length-geometry gate. It does not yet derive
those edge lengths from mixed-sector CH stationary boundary data, so it does not
close the full dynamical branch-selection gate stated above.

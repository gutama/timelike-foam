# Orientation-paper continuation

## Prepared manuscript

The continuation is now drafted as
[`paper/orientation_transport_two_vertex.tex`](paper/orientation_transport_two_vertex.tex),
with its generated numerical ledger in
[`paper/data/continuation_results.json`](paper/data/continuation_results.json).
The typeset manuscript is generated, not committed: `python paper/build_papers.py`
writes it to `output/pdf/orientation_transport_two_vertex.pdf`.

| Evidence level | Current paper claim |
| --- | --- |
| Exact at finite cutoff | Complete inverse-Gram intertwiner gluing is basis independent; Haar-coordinate inversion is null under the stated inversion-invariant hypotheses. |
| Controlled numerical evidence | Generic Lorentzian reconstruction and four shared-triangle shape constraints close; reduced EPRL/paired-CH calculations expose a nontrivial orientation-branch matrix and pass their stated implementation controls. |
| Open | No available scan jointly establishes generic mixed-causal CH coefficients and removal of the representation and finite-section regulators, so a physical branch-selection claim is not made. |

Reproduce the paper data and build the PDF from the repository root with

```bash
PYTHONPATH=src python paper/generate_continuation_data.py
python paper/build_papers.py --only orientation_transport_two_vertex
```

The reproducibility baseline is remote `main` commit
`e8d14221b1ce471401966082b8e06245e829b88e`.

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
claim requires independently computed CH coefficient vectors and a jointly
converged internal face/intertwiner sum. The package supplies continuous CH
finite sections, Plancherel quadrature, and complete finite K5 tensor contraction,
but it does not derive the physical mixed-sector node tensors from the regulated
CH group integral.

## Supporting stack through version 0.4 and the current unreleased work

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
- `internal_sum.py` now performs the finite two-vertex sum over representation
  sectors and the complete inverse-Gram shared-intertwiner resolution in one
  calculation. The EPRL control has four independently varied spins; the
  timelike CH adapter currently covers the equal-`k` paired-discrete slice.

## Internal-sum diagnostic result

The finite summation mechanics and basis invariance are now implemented, so
that item is no longer an architectural blocker. The numerical convergence
gate remains open:

- with the standard reference face power `p=1`, the paired-CH shells through
  `k=3` still contribute about `0.568` of both the complex partial amplitude
  and cumulative L1 norm at section cutoff `N=8`;
- setting `p=0` makes the one-dimensional equal-`k` shell diagnostic pass at
  `k=12`, but the complete amplitude changes by `0.346` from section cutoff
  `N=8` to `N=10`;
- the low-spin EPRL quadrature and principal-spin section stabilize at fixed
  radial cutoff, while the radial scan and the next four-spin shell do not.

Thus no reference result passes both the representation-shell and backend
regulator tests.

Update: [`docs/BRANCH_REGULATOR_SCAN.md`](docs/BRANCH_REGULATOR_SCAN.md) removes
the finite-section and equal-`k` shell regulators for the scale-free branch
ratios of the reduced source. Most of the `N=8 -> 10` change above is the
missing distributional `N^2` factor. The ratios converge, select no global
orientation, and select branch consistency only for area-scaled channel
actions. The open physical claim is unchanged; proposed manuscript wording is
in [`paper/notes/branch_regulator_removal.md`](paper/notes/branch_regulator_removal.md). Moreover, the diagonal equal-`k` CH slice does not replace the
generic four-label mixed-causal sum required by the paper.

This closes the classical Regge length-geometry gate. It does not yet derive
those edge lengths from mixed-sector CH stationary boundary data, so it does not
close the full dynamical branch-selection gate stated above. See
[`docs/INTERNAL_SUMS.md`](docs/INTERNAL_SUMS.md) for the exact amplitude,
conventions, scans, and remaining transfer boundary.

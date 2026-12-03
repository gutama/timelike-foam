# Evidence ledger

| Claim | Formulation | Tier | Decisive validation |
| --- | --- | --- | --- |
| `SL(2,C)` transport is Lorentzian | exact group representation | A | metric, determinant, time orientation, matrix-versor agreement |
| Tetrad areas are simple blades | classical discrete geometry | A | grade-four part of `B^2` vanishes |
| Timelike gluing is basis independent | finite boundary Hilbert-space algebra | A | arbitrary invertible channel change |
| SU(2) recoupling is correct | EPRL boundary kinematics | A | admissibility and fast/brute 15j equality |
| Principal-series generator section is valid internally | Lorentzian EPRL | B | Lorentz algebra and two Casimirs away from cutoff |
| EPRL vertex uses four boosters | gauge-fixed fixed-complex amplitude | B | one fixed node, four boosted nodes, six free bulk faces |
| Low-spin EPRL boosters and vertices match `sl2cfoam-next` | Lorentzian EPRL fixed-complex numerics | B | pinned `RHO_GJ` build, unitary tree map, full 32/243-component archives, live CI |
| Generic two-simplex signed-length reconstruction and full shared shape matching | classical Lorentzian Regge geometry | A | Gram inertia `(1,3,0)`, volume identity, ten edge residuals per simplex, four triangle metrics, six unique edges, Lorentz/bivector transport residuals, opposite-side test |
| Continuous CH sector is represented | SU(1,1) finite section | B | algebra/Casimir interior and Plancherel quadrature metadata |
| Supplied CH tensors define a vertex coefficient | finite tensor network | B | K5 contraction and independent einsum equality |
| Shared timelike-node intertwiner channels are derived, not supplied | regulated SU(1,1) stabilizer integral inside SL(2,C) | B | joint-kernel SVD and Cesaro group average agree with the paired construction to 1e-12; covariant-source gluing equality; Cartan sinh shell average measured non-convergent |
| Regulated mixed-causal CH coherent coefficients are internally reproducible | gauge-fixed fixed-boundary CH vertex | B | nondegenerate quantized geometry, weighted closure, source normalization, six-channel QMC/product agreement with errors, digest-protected run |
| Internal representations and shared intertwiners are summed together | fixed two-vertex EPRL / paired-CH complex | B | four-grid shell completeness, arbitrary invertible basis change, direct inverse-Gram CH equality, complete EPRL shared channels, L1 and regulator ledgers |
| Physical mixed-causal two-vertex sum is regulator independent | generic CH two-complex | open | four independent face labels, normalized full-vertex channel tensors, stable representation and noncompact regulator removal |
| Mixed-causal CH coefficient tail and external implementation agree | noncompact CH dynamics | open | stable rapidity removal, gauge-fixing independence, and convention-exact third-party full coefficients |
| Parachronal CH coefficients are numerically controlled | continuous SU(1,1) boundary sector | open | distributional state normalization, branch prescription, and converged full vertex |
| Graph determinant is gauge invariant | finite Grassmann model | A | block-similarity covariance |
| Matter induces a field equation | matter-first proposal | C | determinant derivative/current equality and numerical residual |
| Curvature opens a hinge-link spectral gap | finite hinge model | C | holonomy obstruction and singular-value scan |
| Shared hinges interact through matter | finite graph model | C | connected determinant nonzero; disconnected control zero |
| Boson focusing operator is `SL(2,C)`-covariant including boosts | complex bosons with fiber metric `H_v` on the matter graph | A | congruence of `Delta`; invariant inertia and `det Phi`; a fixed `K=kI` control breaks it |
| Focusing reading is the complex Gaussian moment `det(Phi)^{-1}` | finite Gaussian | A | Cholesky ratio, crossing product `prod(1-kappa mu)`, Morse count = crossings, realification, seeded Monte Carlo |
| Triangle charges set the focusing source | supplied-deficit vertex map | C | `sum_v k_v = kappa sum_t q_t`; deficits are inputs, not derived |
| Null hinges escape spectral detection | finite spin holonomy | A | `det(I-U)=0` and fermion ring/graph determinants equal flat values for every null strength; `H`-metric defect and directed two-site determinant are nonzero and jointly invariant |
| Boson hinge ring pairs with the fermion ring | finite hinge model | C | elliptic closed form and `det(I-U)^2` massless limit; parabolic zero mode and observer rescaling |
| A closed timelike hinge has a derived deficit equal to its holonomy angle | hinge star of `n` reconstructed simplices | A | deficit from edge data to `1e-11`; Poincare holonomy fixes the hinge and rotates by `-epsilon`; continuous spin lift, obstruction `16 sin^4(epsilon/4)` |
| Dual-ring focusing on a closed hinge loses admissibility at a derived deficit | dual-ring matter with source `kappa A epsilon / n` | C | four-fold twisted-ring closed form; Morse index 0/nullity 4/index 4 at 0.97, 1.00, 1.03 of the critical deficit; window with re-admission |
| Graded Clifford-Weyl algebra `CW(E,B)` and three-geometries `Cl_kappa` identities hold | PBW superalgebra evaluated on finite polynomials with floating-point coefficients; Bargmann/Krein matrices | A | Bergman diamond associativity checks, recursive vs permutation super-symmetrization, `osp(N|2m)` rank, scale-aware Gaussian positivity boundary and violations, `C_kappa^2+kappa S_kappa^2=1`, Wick duality, `dirac_fiber_metric` null limit `f^dagger f = J f` |
| Spacetime tetrahedron unifies spacelike, null, and timelike geometries in `Cl(1,3)` and `CW(E,B)` | three-geometries 3-simplex (`kappa > 0, = 0, < 0`) | A | exact closure `sum B_f = 0`, independent ambient check of face law `-B_f^2 = Q_kappa(F_0, |F_perp|)`, all-three-inertia length reconstruction, simplex-facet extraction including null, `O(c^-2)` contraction, `g_kappa` and 4-face closure algebra in `CW`, exponentiated CW action vs ambient rotor, geometric `D+/D-` hints from outward face normals |
| Reflection positivity on tetrahedral 4-cycle with specified hopping and density interaction | finite Fock-space Gram matrix (square subgraph, not all of `K_4`) | A (finite calculation) | `pi`-flux and zero-flux sign controls at positive beta; beta=0 control is flux-independent; not a proof for arbitrary coupling/temperature |
| Tetrahedral `K_4` matter probe distinguishes elliptic, hyperbolic, and parabolic stabilizers | `K_4` Dirac fermions and `H(N)`-metric bosons with stabilizer link | C | exact Dirac spin lift vs `Cl(1,3)` rotor; elliptic/hyperbolic obstructions vs null spectral invisibility and `theta^2/2` metric defect; Gaussian positivity of a covariance built from `F` (positive iff `F > 0` by construction, a consistency demo) |
| Four-face closure invariants form one family across spacelike, null, and timelike geometries | Schrödinger representation of `TetrahedronFourFaceCW` on harmonic face polynomials | A | rank-checked compact transport for nonzero `kappa`; analytic chiral carriers vs independent CW action; exact rational null chiral kernel, verified equal-spin dimensions `6l` for `l=1..7` (not a general theorem); associated-graded limit contained in `Inv_0`; normalizable invariant states only for `kappa > 0` in the ambient Lebesgue Hilbert space |
| Orientation preference is physical | covariant spin foam | open | survives antipode, branch sum, Haar null, and external CH coefficients |
| Continuum GR emerges | refinement limit | open | controlled refinement/coarse graining and observables |

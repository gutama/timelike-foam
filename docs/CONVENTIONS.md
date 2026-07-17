# Conventions

- Units: `c=1`, `hbar G = l_P^2`; dimensions are restored by callers.
- Spacetime signature: `(+---)` unless an API explicitly requests Euclidean
  signature for a controlled hinge check.
- Clifford action: `X' = R X reverse(R)` with `R reverse(R)=1`.
- Curvature: `R = exp(-Omega/2)` and `Omega = -2 Log(R)`.
- `SL(2,C)` vectors: `X=x^mu sigma_mu`, `X'=A X A^dagger`.
- EPRL labels: `(rho,k)=(gamma*j,j)`.
- EPRL boosters use `sinh(r)^2 dr/(4*pi)` and the Speziale phase. For the
  native matrix-exponential basis the bridge is
  `(-i)^sum_a(l_a-j_a)`. Each `l_a-j_a` is a nonnegative integer.
- `sl2cfoam-next` comparisons pin commit
  `052e4346028870bd76f69a3034e6cae8defb8f7f` and require a build with
  `-DRHO_GJ`; the production default `rho=gamma*(j+1)` is not compared.
- SU(2) generators: `tau_i=-i sigma_i/2`; spin labels are nonnegative
  half-integers.
- EPRL simplicity is weak on the `Y_gamma` image. No code path treats
  `K_i-gamma L_i` as a strong operator identity.
- CH spacelike faces use discrete `D+`/`D-` sectors. Timelike faces use principal
  continuous `C_s^epsilon`, `epsilon in {0,1/2}`.
- CH continuous area normalization: `A=gamma sqrt(s^2+1/4)` unless supplied.
- Continuous Plancherel density: `s tanh(pi s)` for parity 0 and
  `s coth(pi s)` for parity 1/2, up to the stated overall convention.
- The mixed-causal CH coherent benchmark follows the homogeneous-function
  doubled labels `(n,rho)=(2j,2*gamma*j)`, equivalent to package labels
  `(rho,k)=(gamma*j,j)`, and action `D(g)F(z)=F(g^T z)`. It uses normalized
  `CP1` measure `omega/pi` and source-normalized factors
  `sqrt(2j+1)` for SU(2) and `sqrt(2j-1)` for discrete SU(1,1).
- CH benchmark faces use canonical K5 order `(a,b)` with `a<b` and kernel
  `conjugate(Psi_a) Psi_b`. A comparison using the reverse convention must
  conjugate its coefficient before applying the numerical ledger.
- Two-vertex internal gluing uses
  `sum_lambda w(lambda) c_L^dagger G_lambda^-1 c_R`. The bundled EPRL face
  weight is `product_f(2j_f+1)^p`; the paired-CH weight is
  `product_f(2k_f-1)^p`; the shared-edge weight is `1`. The exponent `p` is
  always reported and is part of the amplitude definition.
- EPRL internal shells vary all four shared spins independently by integer
  increments, preserving each half-integer parity class. The timelike CH shell
  currently varies only `(k,k,k,k)` in sheet order `D+,D-,D+,D-`; it is not a
  generic four-label CH sum.
- Its `SL(2,C)` convention is minimal KAK sampling with normalized SU(2),
  normalized left `U(1)` quotient, `g=u diag(exp(r/2),exp(-r/2))v`, and radial
  measure `sinh(r)^2 dr` through an explicit cutoff. The geometric reference
  fixes timelike node `0` and has four heterochronal spins `j=1` plus achronal
  spins `j=2,3`.
- `pole_epsilon` is a disclosed floating-point floor, not a new physical CH
  prescription. It is applied only if a same-sheet discrete-state denominator
  falls below the floor.
- Four-dimensional Regge curvature lives on triangle hinges.
- Regge action: `S=sum_h A_h epsilon_h/(8 pi G)`.
- Graph Dirac hopping: `D_ab=U_ab/2`, `D_ba=-U_ab^-1/2`, `D_aa=iM`.
- Lorentzian length reconstruction uses signed edge squares
  `s_ab=(x_b-x_a)^2` and accepts a four-simplex only when its edge Gram matrix
  has inertia `(1,3,0)` in signature `(+---)`.
- The default simplicial orientations are `+1` for `(0,1,2,3,4)` and `-1` for
  `(1,2,3,4,5)`. Frame alignment places the two apexes on opposite sides of
  the shared timelike tetrahedron and reports, rather than hides, whether the
  alignment is proper and orthochronous.
- Shared-tetrahedron shape matching means equality of the induced metric on
  each of its four labelled triangles: twelve displayed edge-square conditions
  with six independent shared-edge conditions. Failure is a hard error in the
  reconstructed two-vertex geometry.

Do not compare numerical amplitudes until face/edge weights, boundary
orientations, gauge-fixed node, representation normalization, radial measure,
and all cutoffs match.

See [the production cross-validation ledger](SL2CFOAM_CROSS_VALIDATION.md) for
the exact K5 spin order and the five node-dependent recoupling maps.
See [the mixed-causal CH ledger](CH_MIXED_CAUSAL_BENCHMARK.md) before comparing
CH coherent coefficients or interpreting a zero/nonzero result.
See [the internal-sum ledger](INTERNAL_SUMS.md) before interpreting a partial
two-vertex sum or a `converged` diagnostic.

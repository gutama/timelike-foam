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
- Four-dimensional Regge curvature lives on triangle hinges.
- Regge action: `S=sum_h A_h epsilon_h/(8 pi G)`.
- Graph Dirac hopping: `D_ab=U_ab/2`, `D_ba=-U_ab^-1/2`, `D_aa=iM`.

Do not compare numerical amplitudes until face/edge weights, boundary
orientations, gauge-fixed node, representation normalization, radial measure,
and all cutoffs match.

See [the production cross-validation ledger](SL2CFOAM_CROSS_VALIDATION.md) for
the exact K5 spin order and the five node-dependent recoupling maps.

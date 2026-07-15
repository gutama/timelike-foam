# Mixed-causal Conrady-Hnybida coefficient benchmark

## Result and evidence status

The package now evaluates a complete **fixed-boundary coherent CH vertex** for
one nondegenerate Lorentzian four-simplex and compares two independently sampled
numerical paths. All four gauge-unfixed `SL(2,C)` variables and all ten `CP1`
face spinors are included. This is Tier B evidence: the group rapidity is cut
off, numerical uncertainty is material, and no external production code that
computes the same mixed-causal coefficient was found.

The six sheet channels pass the internal consistency test. Their differences
between estimators have `z=0.55...1.19`, below the preregistered threshold of
four. None of the six coefficients is resolved as nonzero: every signal-to-noise
ratio is below `1.5`. The benchmark therefore establishes an independently
checked implementation and an uncertainty-bearing baseline, not a precision
physical amplitude or an orientation signal.

## Formulation and boundary object

The object is the gauge-fixed Lorentzian EPRL-CH coherent vertex on the K5 graph,

```text
A_R = integral prod_(a != 0) dg_a
            prod_(a<b) integral_CP1 dmu(z_ab)
            conjugate(Psi_ab(g_a^T z_ab)) Psi_ba(g_b^T z_ab),
```

with `g_0=I`. No face or edge amplitude is multiplied into this vertex
coefficient. The coherent functions follow the homogeneous-spinor convention

```text
Psi_SU2(z)  = sqrt(2j+1) <z,z>_1^[j(i gamma-1)-1] <z,xi>_1^(2j),
Psi_SU11(z) = sqrt(2j-1) Theta(tau <z,z>_3)
              [tau <z,z>_3]^[j(i gamma+1)-1]
              [tau <xi,z>_3]^(-2j).
```

Thus `(n,rho)=(2j,2 gamma j)` in the source paper's doubled
principal-series labels, equivalent to this package's `(rho,k)=(gamma*j,j)`.
The group action is `D(g)F(z)=F(g^T z)`. The implementation uses `gamma=1.2`,
signature `(+---)`, normalized `CP1` measure `omega/pi`, and integer powers for
all half-integer labels. K5 faces are ordered `(a,b)` with `a<b`, and their
kernel is `conjugate(Psi_a) Psi_b`; reversing every face convention complex
conjugates the reported vertex.

The geometric fixture has:

- one timelike and four spacelike tetrahedra;
- ten spacelike triangles: four heterochronal and six achronal interfaces;
- no orthochronal or parachronal interface;
- triangle spins `j in {1,2,3}` with exact geometric area ratios `1:2:3`;
- four-volume `0.9888264649460883`;
- weighted SU(2)/SU(1,1) closure, area quantization, subgroup metric, determinant,
  spinor normalization, and causal-classification residuals below `1.5e-15`.

The six channels are the six choices of two future sheets among the four
heterochronal faces. They are obtained by relabeling the same embedded simplex,
not by replacing geometric normals with freely selected coherent data.

## Regulated Haar convention

Each free group is sampled in KAK form

```text
g = u diag(exp(r/2), exp(-r/2)) v,
u in SU(2), [v] in U(1)\SU(2), 0 <= r <= R,
dg = du d[v] sinh(r)^2 dr.
```

The SU(2) factor and the left `U(1)` quotient of the second SU(2) factor have
normalized invariant measures; quotienting removes the KAK stabilizer rather
than sampling a redundant coordinate. The reported value includes
`[(sinh(2R)-2R)/4]^4`, so it is an integral in this stated absolute
normalization, not an average. The reference run fixes the timelike node `0`,
uses `R=1`, and retains `pole_epsilon=1e-12` only as a floating-point denominator
floor. The result was unchanged bit-for-bit when that floor was varied from
`1e-6` through `1e-15` in the tested channel-0 run.

## Independent numerical paths

1. `nested-independent-scrambled-sobol` uses a 24-dimensional scrambled Sobol
   rule for the four minimally parameterized group variables and an independently
   scrambled two-dimensional Sobol rule for every face. Separate scrambles
   supply replica uncertainties.
2. `fubini-pseudorandom-groups-legendre-cp1` uses NumPy pseudorandom group
   samples and a Gauss-Legendre by periodic-azimuth product rule on each `CP1`.
   Its error combines replica variation with the observed fine-versus-half-order
   quadrature change.

The paths share the audited pointwise coherent-state formulas, but not group
sequences, CP1 sequences, or CP1 integration rules. A third
`joint-44d-importance-scrambled-sobol` path evaluates one joint spinor sample
per face and group sample. It is retained as a variance stress control; its
heavy tails make it unsuitable for claiming greater precision.

## Six-channel reference run

Settings: `512` group points, `128` QMC points per face, `12 x 24` product CP1
rule, `8` independent replicas, `R=1`, `g_0=I`. Errors are complex standard
errors based on replica spread, with the product-rule refinement term included.

| Channel | Nested QMC coefficient | QMC error | Product coefficient | Product error | z |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | `3.38e-13 - 1.43e-10 i` | `1.19e-10` | `1.03e-10 - 1.20e-10 i` | `1.28e-10` | 0.600 |
| 1 | `3.36e-11 - 2.12e-10 i` | `1.39e-10` | `-1.59e-10 + 2.99e-11 i` | `2.20e-10` | 1.186 |
| 2 | `6.57e-11 + 9.87e-11 i` | `1.46e-10` | `-8.56e-11 + 3.90e-11 i` | `2.41e-10` | 0.578 |
| 3 | `-1.83e-10 + 7.46e-12 i` | `1.58e-10` | `9.55e-12 + 8.45e-12 i` | `2.30e-10` | 0.691 |
| 4 | `1.17e-10 - 1.79e-11 i` | `1.56e-10` | `5.70e-11 - 1.92e-10 i` | `2.96e-10` | 0.549 |
| 5 | `-5.34e-12 - 5.69e-11 i` | `7.70e-11` | `-2.50e-10 - 1.50e-10 i` | `4.01e-10` | 0.642 |

The raw vector difference divided by the QMC-vector norm is `1.44`. Because the
individual values are unresolved and the two vector norms are themselves
noise-dominated, this number is recorded but is not interpreted as a failed
shape comparison. Per-channel uncertainty compatibility is the controlled test.

The immutable run is shipped as
`src/timelike_foam/data/ch_mixed_causal_reference.json` and checked by SHA-256
when loaded with `load_bundled_ch_reference()`.

## Regulator and convergence ledger

The product path gives the following channel-0 rapidity scan at the same
`512`, `12 x 24`, and eight-replica settings:

| R | Coefficient | Standard error |
| ---: | ---: | ---: |
| 0.50 | `5.39e-13 - 2.10e-13 i` | `6.74e-13` |
| 0.75 | `2.87e-11 - 1.11e-11 i` | `3.01e-11` |
| 1.00 | `1.03e-10 - 1.20e-10 i` | `1.28e-10` |
| 1.25 | `3.52e-10 - 3.09e-10 i` | `4.45e-10` |

The uncertainty grows faster than a stable tail can be resolved. Consequently,
the reference is a coefficient at explicit `R=1`; it is not evidence that the
`R -> infinity` value has been obtained. Gauge-fixed-node stability must be
repeated together with this tail analysis because a compact KAK cutoff breaks
the exact change-of-gauge argument at finite `R`.

## Reproduction

```bash
timelike-foam-ch-benchmark \
  --channels 0 1 2 3 4 5 \
  --gauge-fixed-node 0 \
  --rapidity-cutoff 1 \
  --group-points 512 \
  --cp1-points 128 \
  --polar-points 12 \
  --azimuth-points 24 \
  --replicas 8 \
  --output ch-mixed-causal.json
```

For a deliberately high-variance control, add a power-of-two
`--joint-stress-points` value.

## External audit boundary

The coherent functions, interface classification, and gauge-fixed vertex form
are pinned to Simão and Steinhaus, arXiv:2106.15635v4. Finiteness of the relevant
class of gauge-fixed vertices is a formal source result, not a claim that this
finite-cutoff numerical scan has reached the tail. The public Mathematica code
associated with mixed-causal critical-point work is pinned at commit
`23c164390abface10394cca5a8eb9b6f3a1f3056`; it computes critical points and
actions, not full nonperturbative coefficient values. It is retained as a
pinned geometry/action convention reference and cannot serve as a numerical
coefficient oracle.

Primary sources:

- [Conrady-Hnybida general Lorentzian model](https://arxiv.org/abs/1002.1959)
- [Spin foams with timelike surfaces](https://arxiv.org/abs/1003.5652)
- [Exact coherent-state and interface formulas](https://arxiv.org/abs/2106.15635v4)
- [Finiteness of Lorentzian spin-foam amplitudes](https://arxiv.org/abs/2110.01091)
- [Mixed-causal critical-point implementation paper](https://arxiv.org/abs/2404.10563)
- [Pinned public critical-point/action code](https://github.com/dqu2017/Real-and-Complex-Critical-Points/tree/23c164390abface10394cca5a8eb9b6f3a1f3056)

## Remaining gates

- resolve the rapidity tail with importance sampling or another controlled
  noncompact integration method;
- compare against a genuinely independent full-coefficient implementation;
- add two-timelike-tetrahedron orthochronal faces and distributional continuous
  parachronal states;
- translate coherent coefficients into complete normalized intertwiner-basis
  node tensors before using them as two-vertex gluing inputs;
- only test an orientation claim after the above errors are smaller than the
  proposed orientation-odd signal.

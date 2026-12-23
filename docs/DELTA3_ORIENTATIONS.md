# Does each orientation on Δ₃ follow its stationary-phase prediction?

**Yes, increasingly well with J, for all 64 orientation triples.** Each
cell of the [Δ₃ complex](DELTA3_PHASE.md) has four Euclidean EPRL
orientations. Read with its own boundary packet, every one of the
4³ = 64 triples has an internal-spin phase step that approaches the
stationary-phase value. Every triple has nearly the same magnitude, and
that magnitude falls as a power of J. The power agrees with a count of
integration variables. The lower-versus-upper neighbor imbalance left open
by the [packet experiment](DELTA3_PACKET.md) is an O(1/J) tilt. The tilt is
nearly the same for all orientations and shapes. A
[one-loop derivation](DELTA3_TILT.md) now gives its value. The quadratic part of the magnitudes
converges to the frozen Gaussian.

This is a finite Euclidean Spin(4) EPRL test on one complex (Tier B)
at J = 28, 56, ..., 196, with γ = 1/2, the four shapes A, B, LLL and UUU, and the internal spins
s = J − 4, J, J + 4. It does not sum the full internal-spin lattice. The
orientations are defined by frequency, not certified as isolated
critical points. The tilt coefficient is measured here and derived in a
[follow-up](DELTA3_TILT.md).

## Orientations and their predictions

Label a cell's orientation by the signs (a, b) of its self-dual and
anti-self-dual phases, in the order (+−), (−+), (++), (−−). The first two
are the gravitational pair. The last two carry the equal-chirality phase.
The chiral spins of a face with spin j are (3j/4, j/4). In the boundary
packet each offset step n moves them by ±(3/2, 1/2) on the three rim
triangles, with signs (+, +, −), for a net (3/2, 1/2).
At the internal triangle a step of s by 4 moves them by (3, 1). With ψ the
rim turning angle and φ_v the exterior dihedral angle of cell v at the
hinge 012, the stationary phases are therefore

| Orientation | Boundary slope per n | Hinge phase per step 4 |
| --- | ---: | ---: |
| (+−) | +ψ | +2φ_v |
| (−+) | −ψ | −2φ_v |
| (++) | +2ψ | +4φ_v |
| (−−) | −2ψ | −4φ_v |

The two columns are (3a + b)ψ/2 and (3a + b)φ_v. The
predicted ratio phase of a triple is the sum of its three hinge terms,
modulo 2π. The corner terms of the unwrapped turning angle drop out
because every coefficient is even. For (+−)³ the sum is
2(φ₁ + φ₂ + φ₃) ≡ 2ε = 4γε, the Regge deficit step of the
[stationary-phase benchmark](DELTA3_PHASE.md). Mixed triples
such as (+−)(−+)(+−) give 2(φ₁ − φ₂ + φ₃), which involves no deficit.

## Separating the orientations

The [code](../examples/delta3_orientations.py) reuses the open chiral
matrices of the [packet experiment](DELTA3_PACKET.md) at each rim offset n,
with the same spinor gauge compensation. Before the two chiralities are
fused into a glued-node transfer matrix, each is split into positive and
negative frequency in n, sharing the zero mode equally. The split uses an
FFT with threefold zero padding. Fusing the four sign pairs bilinearly
gives four transfer matrices that sum exactly to the original.

The packet experiment instead projected the fused matrix onto bands
around ±ψ, ±2ψ. On an L cell, 2ψ = 3.364 rad and −2ψ lie only 0.44 rad
apart on the circle, so (++) and (−−) mix there. Splitting each chirality
first separates them by at least 1.24 rad, since the self-dual slope is
±1.5ψ and the anti-self-dual slope is ±0.5ψ.

Two readings are recorded.

- **Shared packet.** Contract the 64 triples against the gravitational
  packet of PR #28. They add up to that amplitude exactly. The tests check
  the sum against the packet ledger.
- **Matched packet.** Read each cell's orientation with a packet twisted
  by that orientation's boundary slope. The Gaussian width √J/2.5 and the
  offset range are unchanged. This gives each triple the boundary state
  peaked on its own extrinsic data. All results below use this reading.

Reversing every sign maps a triple to its mirror. The rim reflection
of the [integral benchmark](DELTA3_INTEGRALS.md) makes the mirror's ratios
the exact complex conjugates, with equal magnitudes. The tests check this
to 10⁻¹¹. Thus there are 32 independent pairs per shape.

## Results

Ratios are R₋ = Z_{J−4}/Z_J and R₊ = Z_{J+4}/Z_J for each matched triple.
Phase errors are the wrapped differences from the predicted steps, taken
over both neighbors. The relative magnitude is ln |Z_J| for a triple
minus that of (+−)³. The local exponent is the slope of ln |Z_J| for
(+−)³ against ln J, averaged over shapes. The tilt is J ln(|R₊|/|R₋|)
over all triples and shapes, given as median ± standard deviation. The
last column is the largest gap, over shapes, between J(ln|R₋| + ln|R₊|)/2
for (+−)³ and the same quantity for the frozen single-branch Gaussian of
PR #28.

| J | (+−)³ phase error | median, all 64 | max, all 64 | max relative log magnitude | local exponent | tilt J ln(R+/R−) | quadratic gap to Gaussian |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 28 | 0.8345 | 0.2151 | 0.8416 | 0.0333 |  | −36.6 ± 5.2 | 13.37 |
| 56 | 0.3260 | 0.0884 | 0.4040 | 0.0303 | −29.62 | −37.6 ± 4.8 | 6.71 |
| 84 | 0.0929 | 0.0330 | 0.2737 | 0.0211 | −29.80 | −33.6 ± 2.4 | 1.34 |
| 112 | 0.0646 | 0.0213 | 0.2053 | 0.0211 | −29.85 | −29.9 ± 0.6 | 0.39 |
| 140 | 0.0514 | 0.0174 | 0.1639 | 0.0219 | −29.87 | −27.8 ± 1.2 | 0.71 |
| 168 | 0.0424 | 0.0164 | 0.1367 | 0.0238 | −29.89 | −26.7 ± 1.8 | 0.57 |
| 196 | 0.0360 | 0.0151 | 0.1168 | 0.0252 | −29.91 | −26.1 ± 2.1 | 0.36 |

### Phase

The gravitational triple's largest phase error falls from 0.83 rad at
J = 28 to 0.036 rad at J = 196. The median over all 64 triples and
four shapes falls from 0.22 to 0.015 rad. From J = 56 on, the worst triple is
(++)³ or its mirror (−−)³ on UUU. Its error also falls, from 0.40 at
J = 56 to 0.12 rad. From J = 84 on, both the
gravitational error and the median fall roughly like 1/J, as expected for
the first correction to stationary phase. The mixed triples therefore follow the same
orientation-by-orientation stationary phase as the gravitational ones,
not a deficit law.

### Magnitude and power law

All 64 matched triples have the same |Z_J| within 0.034 in natural log
at every scale. Mirror pairs are equal by symmetry. The other equalities
are not. Parity relates the two critical points of each chiral SU(2)
amplitude, which suggests equal magnitudes at leading order. That step is
not derived here.

The magnitudes fall as J^{−p}. Between successive scales the local
exponent p is 29.62, 29.80, 29.85, 29.87, 29.89 and 29.91. The shortfall from 30
shrinks roughly like 17/J. A stationary-phase count predicts p = 30.

- Each of the 12 legs of the three internal tetrahedra carries one
  coherent resolution of the identity with weight 2j + 1. This gives J¹².
- There are 72 group and 24 ray coordinates. Nine shared frame rotations
  are exact symmetries. The remaining 87-dimensional Hessian scales with J,
  giving J^{−87/2}.
- Each of the three offset sums runs over a Gaussian of width ∝ √J. This
  gives J^{3/2}.

The sum of exponents is 12 − 87/2 + 3/2 = −30. The ledger shows the
approach. The tests require every local exponent from J = 56 on to lie
within 0.5 of −30.

### The neighbor imbalance

The packet experiment found |R₋| > |R₊| at J = 112, which a centered
quadratic model cannot produce. Split J ln|R| into a symmetric part,
J(ln|R₋| + ln|R₊|)/2, and the tilt J ln(|R₊|/|R₋|).

The symmetric part converges to the frozen Gaussian built from the Regge
Hessian. The gap falls from 13.4 at J = 28 to between 0.36 and 0.71 from
J = 112 on. The Gaussian values range from −12.6 to −18.0 across shapes,
so the remaining difference is about 6% or less.

The tilt is not zero, but it stays finite. Its median over all 256
triple-shape pairs moves from −33.6 at J = 84 to −26.1 at J = 196. The
spread across orientations and shapes is about 8% of the median. A
finite tilt means |Z_{J+4}/Z_{J−4}| = 1 − c/J, an O(1/J) correction
that vanishes in the limit. A fit of c₀ + b/J to J ≥ 84 gives
c₀ ≈ −20, but five points do not fix the limit. If Z_s varied as
s^{−q} near s = J, then c = 8q. The measured range corresponds to
q ≈ 2.5–4.2.

The [one-loop derivation](DELTA3_TILT.md) gives limits between −22.2 and
−29.2, depending on shape and orientation. The fitted −20 is too small in
size because the shapes with L cells carry an extra, faster-decaying
finite-J term. An s-dependent normalization alone cannot explain the
tilt. The only one present contributes +24.

## What this does not show

- Only s = J − 4, J and J + 4 are evaluated. The
  [full spin sum](DELTA3_SPIN_SUM.md) and the flatness question are treated
  in a follow-up.
- The orientation split is a finite Fourier diagnostic. At J = 28 the
  bands still overlap appreciably. Several saddles could share a band.
- The packet width and offset direction are those of PR #28. Changing
  them changes the boundary state, and therefore the magnitudes.
- The calculation is Euclidean. Lorentzian timelike gluing, matter and
  refinement remain separate tests.

## Reproduce

From the repository root, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
python -m unittest tests.test_delta3_orientations -v
python examples/delta3_orientations.py --spin 28 --verify
python examples/delta3_orientations.py --summary
TIMELIKE_FOAM_SLOW=1 python -m unittest tests.test_delta3_orientations -v
python examples/delta3_orientations.py --spin 140 --jobs 4
```

The CI tests recompute J = 28 in about six seconds and check the
large-J statements above against the committed
[ledger](../examples/delta3_orientations.json). The slow tests recompute
J = 56 and 84. Without `--verify` the script merges the requested scales
into the ledger. The `--summary` table is the one above. The open chiral
matrices are accumulated one offset at a time, which keeps memory below
a few GiB per worker. With four workers J = 112, 140 and 168 took
about 2, 3 and 6.5 minutes. At J = 196 three workers exceeded 15 GiB, so
it was run with `--jobs 1` in 40 minutes.
Verification uses relative tolerance 10⁻⁷ and absolute tolerance 10⁻⁹.

## References

- [Barrett et al., Asymptotic analysis of the EPRL four-simplex amplitude](https://arxiv.org/abs/0902.1170) give the four Euclidean critical points per vertex.
- [Bianchi, Magliaro and Perini](https://arxiv.org/abs/1004.4550) motivate selecting an orientation with extrinsic-curvature packets.
- [Engle, Kamiński and Oliveira](https://arxiv.org/abs/2012.14822) study the same complex and its summed amplitude.

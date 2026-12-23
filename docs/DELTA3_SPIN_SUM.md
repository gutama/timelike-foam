# Does curvature survive the full internal-spin sum on Δ₃?

**Only up to a finite scale. At fixed deficit ε the summed amplitude falls
exponentially with J.** We sum the Euclidean EPRL amplitude of the
[Δ₃ complex](DELTA3_PHASE.md) over its internal spin and compare it with a
prediction that has no fitted input. The two agree in size and phase, with
a relative error that falls roughly like 1/J. For small deficits the decay
rate is about 0.06 ε² per unit of J. The gravitational term therefore loses
a factor e once |ε| exceeds about 4/√J.

This is the flatness problem in quantitative form, for one complex and one
boundary state. It is a Tier B result for Euclidean Spin(4) EPRL at γ = 1/2.

![Size of the spin sum relative to the central term, exact and predicted](delta3_spin_sum.svg)

## What is summed

The boundary state is the extrinsic-curvature packet of the
[packet experiment](DELTA3_PACKET.md), with width √J/2.5 and unit face
weight. The internal spins are s = 0, 4, ..., 3J. We report

$$
\mathcal R_J=\frac{\sum_s Z_s}{Z_{s=J}} .
$$

For J = 28, 52, 56, 84 and 112 every admissible spin is evaluated. At
J = 104, 140 and 156 only |s − J| ≲ √(45 J) is. Wherever the
whole lattice was computed above J = 28, the omitted part would have been
below 10⁻¹¹ of the central term.

Eight shapes are used. The four "wide" ones are those of the earlier
experiments, with rim squares 2 ± 2/7. Four "narrow" ones have rim squares
2 ± 1/13, which gives rim spin 15J/13, deficits down to 0.063 rad, and J in
multiples of 52.

## Prediction

The integrand is exactly linear in s, as in the
[tilt derivation](DELTA3_TILT.md). Poisson resummation turns the sum over s
into an integral, with σ = (s − J)/J as one more variable. Stationarity in
σ asks for a vanishing hinge phase α per spin step. For the gravitational
orientation α = 4γε modulo 2π, so curved data have no real critical point.

There is a complex one. The code continues the group elements to SL(2,ℂ)
and each ray and its dual to two independent spinors, then follows the
critical point by Newton steps from α = 0 to its actual value. This gives

$$
\mathcal R_J\simeq\sqrt{J}\;P\;e^{J\Phi_*},\qquad
\mathrm{Re}\,\Phi_*=-c<0,
$$

where P is the one-loop prefactor, including the determinant and the
(2s+1)³ measure. For small α the rate reduces to the quadratic estimate
c ≈ −Re(α²/(32 V)), with V the complex hinge variance.

| Shape | deficit | hinge phase per step | decay rate c | quadratic c | c/ε² |
| --- | ---: | ---: | ---: | ---: | ---: |
| A, wide | +0.1957 | +0.3914 | 0.002377 | 0.002411 | 0.0621 |
| B, wide | -0.3102 | -0.6203 | 0.005563 | 0.005443 | 0.0578 |
| LLL, wide | +0.7015 | +1.4031 | 0.033164 | 0.034952 | 0.0674 |
| UUU, wide | -0.8160 | -1.6320 | 0.036067 | 0.034198 | 0.0542 |
| A, narrow | +0.0629 | +0.1257 | 0.000246 | 0.000247 | 0.0622 |
| B, narrow | -0.0706 | -0.1412 | 0.000304 | 0.000303 | 0.0611 |
| LLL, narrow | +0.1963 | +0.3926 | 0.002444 | 0.002479 | 0.0634 |
| UUU, narrow | -0.2040 | -0.4080 | 0.002500 | 0.002464 | 0.0601 |

The rates belong to this packet, but only weakly. Changing the inverse
width λ from 0.5 to 10 moves c by 7% on A and 11% on UUU.

### All orientations count

The packet favors the gravitational orientation, but it does not remove the
other 63 triples. Each of them pays for its mismatch with the packet and
for its own hinge phase. We add all 64 complex critical points with their
relative phases, in the numerator and in Z_J.

This matters on curved shapes. On LLL two (+−) cells and one (−−) cell have
hinge phase 2φ + 2φ − 4φ = 0 identically, so the spin sum does not suppress
that triple at all. Its packet mismatch costs 0.03422 per unit of J, almost
the same as the 0.03316 that curvature costs the gravitational triple.
There are three such triples and each has a larger prefactor. By these
one-loop formulas they outweigh the gravitational one until J ≈ 1400. On
UUU the corresponding crossover is at J ≈ 98.

## Results

Every entry of the prediction is computed from the critical points. The
size ratio is |exact/predicted| and the phase gap its argument.

| Shape | J | spins | exact sum / Z_J | predicted | size ratio | phase gap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| A, wide | 28 | 22 | 2.7611+0.5240i | 2.5030+0.6546i | 1.086 | -0.068 |
| A, wide | 56 | 43 | 2.5681+0.0259i | 2.4247+0.1027i | 1.058 | -0.032 |
| A, wide | 84 | 64 | 3.0499-0.6186i | 2.9742-0.5418i | 1.029 | -0.020 |
| A, wide | 112 | 85 | 3.4445-0.7198i | 3.3824-0.6489i | 1.022 | -0.016 |
| A, wide | 140 | 41 | 3.5722-0.7284i | 3.5194-0.6720i | 1.018 | -0.012 |
| B, wide | 28 | 22 | 2.6997+1.5562i | 2.3566+1.7831i | 1.054 | -0.125 |
| B, wide | 56 | 43 | 2.2118+0.7250i | 2.0544+0.7132i | 1.070 | -0.017 |
| B, wide | 84 | 64 | 2.7406+0.6937i | 2.6323+0.7053i | 1.037 | -0.014 |
| B, wide | 112 | 85 | 2.6754+0.8378i | 2.5874+0.8428i | 1.030 | -0.011 |
| B, wide | 140 | 41 | 2.5286+0.8571i | 2.4621+0.8578i | 1.024 | -0.008 |
| LLL, wide | 28 | 22 | 2.5828+0.0684i | 2.2559+0.1407i | 1.143 | -0.036 |
| LLL, wide | 56 | 43 | 1.4627-0.4403i | 1.3760-0.3852i | 1.069 | -0.019 |
| LLL, wide | 84 | 64 | 0.6711-0.4767i | 0.6470-0.4461i | 1.047 | -0.014 |
| LLL, wide | 112 | 85 | 0.2197-0.2500i | 0.2142-0.2387i | 1.038 | -0.010 |
| LLL, wide | 140 | 41 | 0.0521-0.1108i | 0.0513-0.1070i | 1.032 | -0.007 |
| UUU, wide | 28 | 22 | 1.0565+3.4544i | 0.4222+3.4185i | 1.049 | -0.174 |
| UUU, wide | 56 | 43 | 0.2456-0.2398i | 0.2986-0.2484i | 0.884 | -0.080 |
| UUU, wide | 84 | 64 | 0.3226+0.3864i | 0.3103+0.3725i | 1.038 | -0.001 |
| UUU, wide | 112 | 85 | -0.0774+0.1309i | -0.0751+0.1204i | 1.072 | -0.023 |
| UUU, wide | 140 | 41 | 0.0126+0.0190i | 0.0137+0.0177i | 1.019 | +0.071 |
| A, narrow | 52 | 40 | 2.6484-0.6170i | 2.5422-0.5288i | 1.047 | -0.024 |
| A, narrow | 104 | 37 | 4.4396-0.9416i | 4.3402-0.8573i | 1.026 | -0.014 |
| A, narrow | 156 | 43 | 5.3147-1.0949i | 5.2336-1.0286i | 1.017 | -0.009 |
| B, narrow | 52 | 40 | 2.9182-0.3067i | 2.7788-0.2230i | 1.053 | -0.025 |
| B, narrow | 104 | 37 | 4.6228-0.4201i | 4.5058-0.3457i | 1.027 | -0.014 |
| B, narrow | 156 | 43 | 5.5363-0.4876i | 5.4414-0.4288i | 1.018 | -0.009 |
| LLL, narrow | 52 | 40 | 2.1807-0.5095i | 2.1002-0.4462i | 1.043 | -0.020 |
| LLL, narrow | 104 | 37 | 3.3682-0.8902i | 3.2977-0.8229i | 1.025 | -0.014 |
| LLL, narrow | 156 | 43 | 3.6509-0.7312i | 3.5967-0.6871i | 1.017 | -0.009 |
| UUU, narrow | 52 | 40 | 2.7821+0.2106i | 2.6235+0.2611i | 1.058 | -0.024 |
| UUU, narrow | 104 | 37 | 3.7851+0.3304i | 3.6727+0.3723i | 1.029 | -0.014 |
| UUU, narrow | 156 | 43 | 4.0434+0.5093i | 3.9610+0.5359i | 1.020 | -0.009 |

The error times J stays near 3 on the shapes with small deficits. It is 3.06
on A narrow at both J = 104 and 156. LLL and UUU cancel almost completely,
to coherences |ΣZ|/Σ|Z| of 0.020 and 0.0045 at J = 140, and are still
predicted within 3.3% and 7.4%. At that scale the gravitational triple
alone would give 0.041 on LLL, a third of the exact 0.123. The irregular
fall on UUU is interference between triples and is also reproduced.

## Reading single orientations after the sum

The [orientation experiment](DELTA3_ORIENTATIONS.md) separates triples by
the sign of their offset frequency. At s near J that works well. After the
sum it is reliable only when no other orientation leaks into the band.
On UUU the 64 matched triples follow their own predictions, with a median
relative error of 3.5% at J = 112. On shapes with L cells the self-dual
frequencies lie close to the cut at π, and a small leak from a less
suppressed triple can exceed the suppressed signal. At J = 112 the
gravitational entry on LLL is 2.1 times its prediction for that reason. The
full amplitude needs no split, so the comparison above is unaffected.

## What this does and does not show

- At fixed boundary deficit and J → ∞ the curved amplitude is exponentially
  small relative to its central term. Flat data have c = 0, and the ratio
  grows like √J. This is consistent with the published analyses of the
  flatness problem.
- At finite J, curvature with |ε| ≲ 4/√J is not suppressed. Larger complexes
  or a different scaling of γ could change the conclusion for the continuum
  limit. Neither is tested here.
- The condition is α = 0 modulo 2π. At γ = 1/2 a deficit of ±π would also
  escape. No shape here tests that accidental case.
- The normalization is the central term of the same boundary state. Two
  boundary states are not compared in absolute size.
- A face weight s^p changes the prefactor, not the rate.
- Other values of γ are treated in a [follow-up](DELTA3_GAMMA.md).
  Lorentzian signature, matter and refinement remain separate tests. The 1/J remainder is measured, not derived.

## Reproduce

From the repository root, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
python -m unittest tests.test_delta3_spin_sum -v
python examples/delta3_spin_sum.py --summary
python examples/delta3_spin_sum.py --family wide --spin 28 --verify --jobs 4
python examples/delta3_spin_sum.py --family wide --spin 140 --verify --jobs 4 --batch 24
python examples/plot_delta3_spin_sum.py
```

The tests take about ten seconds. They compare the J = 28 series with the
[packet](DELTA3_PACKET.md) and [orientation](DELTA3_ORIENTATIONS.md)
ledgers, check the derivatives at a complex point, and test the statements
above against the committed [ledger](../examples/delta3_spin_sum.json).
`TIMELIKE_FOAM_SLOW=1` also recomputes J = 52 and 56. J = 112 takes about
five minutes on four cores. Larger scales need `--batch` to stay within
16 GB.

## References

- [Hellmann and Kamiński, Asymptotic geometry of the partition function](https://arxiv.org/abs/1307.1679)
- [Engle, Kamiński and Oliveira, Addendum on the flatness problem](https://arxiv.org/abs/2012.14822)
- [Donà, Gozzini and Sarno, Numerical analysis of spin foam dynamics and the flatness problem](https://arxiv.org/abs/2004.12911) study a three-vertex amplitude with one bulk face.
- [Han, Huang, Liu and Qu, Complex critical points and curved geometries](https://arxiv.org/abs/2110.10670) introduce complex critical points for curved Lorentzian data.

# Where does the 1/J tilt on Δ₃ come from?

**It is the next order of stationary phase, and its coefficient can be
computed with no fitted input.** Define the tilt T_J = J ln|Z_{J+4}/Z_{J−4}|
for one orientation triple of the [Δ₃ amplitude](DELTA3_ORIENTATIONS.md).
The derived limits lie between −22.2 and −29.2, depending on shape and
orientation. At J = 196 all 256 measured values lie between 0.76 and 1.03
below their own limits, and the correlation between the two sets is 0.9999.

This is a Tier B result for the Euclidean Spin(4) EPRL amplitude at
γ = 1/2 on one complex. The limit is derived. The remaining O(1/J) gap,
about −200/J where it can be read cleanly, is measured only.

## Derivation

Write the amplitude as an integral over the group elements and shared rays
x of the [stationary-phase calculation](DELTA3_PHASE.md). Every wedge enters
as a spinor bracket raised to twice a chiral spin. The logarithm of the
integrand is therefore exactly linear in the internal spin s and in the
three boundary offsets n:

$$
Z_s=(2s+1)^3(2J+1)^9\int d\mu(x)\sum_n
\exp\left[J S(x)+(s-J)G(x)+n\cdot B(x)-\frac{\lambda^2 n^2}{2J}\right].
$$

- G is the sum of the hinge wedges, weighted by 1 ± γ. B is the same for the
  rim offsets, with the packet twist absorbed. Both real parts vanish at the
  critical point x₀, and so does B itself.
- The factor (2s+1)³ comes from the coherent resolution of the identity on
  the hinge leg of the three internal tetrahedra. No other normalization
  depends on s. The Haar measures and the edge weights do not, and the
  boundary rays are not renormalized.

Set n = Jν and z = (x, ν). The exponent becomes JΦ(z) + (s − J)G(x). The sum
over n is treated as an integral. Expanding in s − J = ±4, the even orders
cancel in the tilt and the cubic order is O(1/J²) in the logarithm. This leaves

$$
T_\infty=8\,(3+\mathrm{Re}\,g),\qquad
g=\lim_{J\to\infty}J\,\langle G-G(x_0)\rangle .
$$

The one-loop mean follows from C = (−Φ'')⁻¹:

$$
g=\tfrac12 C_{ij}G_{ij}+\tfrac12 G_i C_{ij}\Phi_{jkl}C_{kl}.
$$

The first term is the curvature of the hinge action. The second is the
drift of the mean caused by the cubic part of Φ. Together they are
−½ d ln det(−Φ'')/ds along the complex critical point, times J.

Two points need care.

- **Gauge.** Nine shared frame rotations are exact symmetries. Projecting
  them out of the Hessian is enough at leading order but would miss a
  Jacobian here. The code instead fixes the self-dual group element at local
  node 3 of each cell, which is exact. Two other gauge choices give the same
  g to relative accuracy 10⁻⁹.
- **Measure.** In exponential coordinates at x₀ and tangent coordinates on
  each sphere, the logarithm of dμ has no linear term, so it adds nothing at
  this order.

The [code](../examples/delta3_tilt.py) differentiates the brackets
analytically to third order. No finite-spin amplitude enters.

## What contributes

The two contributions have opposite signs. The measure gives +24 for every
triple. The fluctuation term 8 Re g overcomes it. For (+−)³:

| Shape | measure | 8 Re g | derived T |
| --- | ---: | ---: | ---: |
| LLL | +24 | −46.24 | −22.24 |
| A | +24 | −48.12 | −24.12 |
| B | +24 | −49.96 | −25.96 |
| UUU | +24 | −51.78 | −27.78 |

The orientation experiment guessed that the tilt reflects an s-dependent
normalization. That is wrong, because the only one present has the opposite
sign. The tilt is a fluctuation effect. It varies by about 5 between
shapes and by at most 1.8 between orientations of one shape, which is why
it looked nearly universal.

The value belongs to unit face weight, as in the measurements. A face
weight growing like s^p adds 8p, so the SU(2) dimension adds 8 and the
Spin(4) dimension adds 16.

## Comparison with the measured tilt

The measured columns are medians over the 64 triples, recomputed from the
existing [ledger](../examples/delta3_orientations.json) with λ = 2.5.

| Shape | derived limit, median (range) | J = 84 | 112 | 140 | 168 | 196 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LLL | −22.25 (−22.70 to −22.19) | −36.83 | −30.39 | −26.31 | −24.14 | −23.06 |
| A | −23.98 (−24.99 to −23.83) | −34.48 | −29.92 | −27.17 | −25.62 | −24.84 |
| B | −25.74 (−27.11 to −25.48) | −32.54 | −29.74 | −28.13 | −27.12 | −26.70 |
| UUU | −27.60 (−29.17 to −27.38) | −30.25 | −29.32 | −29.07 | −28.67 | −28.59 |

**UUU converges as expected.** The median of J(T_J − T_∞) is −221, −192,
−205, −179 and −193 for the five scales, so the gap falls like 1/J. A line in
1/J with a free intercept gives a limit within 0.37 of the derived value for
each of the 64 triples.

**Shapes with L cells start further away and close faster than 1/J.** For
LLL the same quantity is −1222, −900, −553, −308 and −155. At J = 196 the gaps
of all four shapes have nearly merged, with medians from −0.79 to −0.99. This
extra term explains why the earlier common fit gave about −20. A straight
line in 1/J through the L shapes overshoots.

### The extra term on L cells

The likely cause is the orientation split rather than the expansion.
The split separates the two critical points of each chirality by the sign
of their frequency in n. On an L cell the self-dual frequencies are
±2.523 rad, which leaves only 0.618 rad to the cut at π. A single-cell
spectrum measures the overlap there, relative to the peak. The Gaussian
estimate 2 exp[−J (gap)² Re(1/κ)/2] uses the same Hessian, with κ the
curvature in n:

| J | self-dual L, measured | model | self-dual U, measured | model |
| ---: | ---: | ---: | ---: | ---: |
| 56 | 0.839 | 0.836 | 0.098 | 0.157 |
| 84 | 0.552 | 0.540 | 0.004 | 0.044 |
| 112 | 0.354 | 0.349 | 0.014 | 0.012 |

The factor 2 assumes that both critical points add in phase, so the
estimate can exceed the measurement. At J = 112 every other overlap in the
[ledger](../examples/delta3_tilt.json) is below 0.015. The overlap falls
exponentially in J. This matches the pattern of the gaps, but their size has
not been computed from it.

### Changing the packet width

The packet width √J/λ is a free choice, and the derivation predicts how T
moves with it. The columns give the median of J(T_J − T_∞), from
matrices with the wider offset range |n| ≤ 2√J.

| Shape | λ | derived limit | J = 56 | 84 | 112 |
| --- | ---: | ---: | ---: | ---: | ---: |
| UUU | 1.25 | −26.93 | −195 | −179 | −168 |
| UUU | 2.0 | −27.28 | −195 | −200 | −189 |
| UUU | 2.5 | −27.60 | −190 | −215 | −205 |
| UUU | 3.0 | −27.98 | −181 | −228 | −223 |
| LLL | 1.25 | −22.65 | −1151 | −892 | −475 |
| LLL | 2.0 | −22.40 | −1188 | −1094 | −718 |
| LLL | 2.5 | −22.25 | −1199 | −1219 | −895 |
| LLL | 3.0 | −22.15 | −1198 | −1310 | −1061 |

For UUU the remainder stays of order 200/J at every width. For LLL a wider
packet in n, which is narrower in frequency, cuts the gap at J = 112 by
more than half. That is what an overlap in frequency would do.

## What this does not show

- The −200/J remainder is not derived. It needs the two-loop term, with
  fifth and sixth derivatives of the action.
- For shapes with L cells the 1/J regime is only just reached at J = 196.
  The overlap explanation is supported by the spectrum and the width scan,
  not proved.
- The coefficient depends on the packet, the face weight and the offset
  direction. It is a property of this amplitude and boundary state, not a
  physical observable.
- One Euclidean complex and one γ are tested. The
  [full internal-spin sum](DELTA3_SPIN_SUM.md) and the flatness question are
  treated in a follow-up.

## Reproduce

From the repository root, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
python -m unittest tests.test_delta3_tilt -v
python examples/delta3_tilt.py --summary
python examples/delta3_tilt.py --scan 28 --scan 56 --scan 84 --scan 112 --jobs 4
```

The derivation takes a few seconds. The last command also rewrites the
packet-width scan and takes about four minutes on four cores. The tests
check the third derivatives against the nonlinear integrand, gauge
independence, the mirror symmetry, the Gaussian limit of the
[packet experiment](DELTA3_PACKET.md) and the comparisons above.

## References

- [Barrett et al., Asymptotic analysis of the EPRL four-simplex amplitude](https://arxiv.org/abs/0902.1170) give the leading-order critical points used here.
- [Bianchi, Magliaro and Perini](https://arxiv.org/abs/1004.4550) motivate the extrinsic-curvature packets.

# Selecting a gravitational orientation on Δ₃

**An extrinsic-curvature phase makes the internal-spin ratios complex and
brings their phases close to the Regge prediction at the largest scale.**
At $J=112$, all eight neighbor phases are within 0.060 rad of the signed
Regge step. The target frequency band carries over 98% of the summed
component magnitudes at the center and both neighbors on both Fourier
grids. At that scale, keeping just that band changes the full coherence
by at most 0.0051. At $J=28$ the change reaches 0.127.

This is a finite Euclidean EPRL test on one complex (Tier B). The packet
resolves one combination of boundary angles per cell. Frequency bands are
an operational diagnostic of orientation selection. Several saddles or
finite-spin corrections can contribute to one band. The test cannot
certify a unique saddle or derive a bulk length equation on a complex
with no internal edges.

![Coherence by spin for fixed boundary labels, the packet and its quadratic approximation](delta3_packet.svg)

The [fixed-spin experiment](DELTA3_INTEGRALS.md) found a rebound in all
four geometries from $J=56$ to 84. With the packet, coherence decreases
on A, B and LLL over the sampled scales. UUU still rises from 0.1035 to
0.1340 before falling to 0.0327. This rules out a universal monotonicity
claim for this sample. Changing the boundary state changes both the spin
distribution and interference. A comparison with the untwisted packet
helps separate the effects.

## Boundary state

Keep the [same three four-simplices](DELTA3_PHASE.md), $\gamma=1/2$,
intrinsic normals and shared spin lattice $s=j_{012}=0,4,\ldots,3J$.
Here $J=28,56,84,112$. The three rim squared lengths are LLU, ULU, LLL
and UUU for A, B, LLL and UUU respectively, with $L=12/7,U=16/7$.
The deficits are $+0.195690,-0.310161,+0.701541,-0.816013$ rad.

In each cell independently assign an integer $n$ to the three boundary
triangles containing its rim edge. Local pairs label the **omitted**
vertices. With $K=8J/7$, take

$$
(j_{01}, j_{12}, j_{02})=(K+2n,K+2n,K-2n),\qquad
|n|\le N=\lceil1.25\sqrt J\rceil.
$$

All other boundary labels remain $J$. Each affected boundary tetrahedron
sees two shifted legs. For odd $n$ the chiral rim spins are half-integral
in pairs, so parity is preserved. The internal tetrahedra are unchanged.
The normals are held at the central geometry even when the perturbed
classical areas no longer close. Project the coherent rays onto invariants
as before, without renormalizing each shifted intertwiner. The coefficients
below apply to that basis. An overall state normalization cancels in all
reported ratios.

Let $\psi$ be the rim triangle's exterior angle from the independent Regge
reconstruction. All three rim angles of a cell agree. The boundary action
gradient along this offset is $\gamma(2+2-2)\psi=\psi$. Its values are
1.68213734 rad on L and 1.36943841 rad on U. In the coherent Regge phase
convention the amplitude weights are

$$
w(n)=\exp\left[-\frac{\lambda^2 n^2}{2J}-i\eta n\psi\right],
\qquad \lambda=2.5,\quad \eta=+1.
$$

The negative phase cancels the selected gravitational branch's linear
boundary phase. Reversing $\eta$ selects its conjugate. Setting $\eta=0$
removes the twist at unchanged width. The amplitude width is
$\sqrt J/\lambda$ in offset units. The finite support defines the packet.
These choices and the width scan are exploratory.

The four predicted phase slopes in the offset are
$+\psi,-\psi,+2\psi,-2\psi$ modulo $2\pi$. The first two arise from
opposite chiral signs and the others from equal signs. A uniform
$(2,2,2)$ shift instead gives $\pm3\psi,\pm6\psi$.
On U the desired $3\psi$ lies only 0.241 rad from $-6\psi$ modulo
$2\pi$. The chosen direction gives a minimum gap from the desired
slope of over 1.23 rad on both cell types.

Spinor representatives matter once different boundary labels are added.
For each of the two rotations from the fixed-geometry critical equations,
form the product of raw transported brackets for 01 and 12 divided by
that for 02. Call the results $u_+,u_-$. The code extracts a common
phase $g=\sqrt{u_+u_-}$ with the sign chosen so $u_+/g$ has positive
real part. It checks $u_\pm/g=\exp(\pm i\psi/2)$ against the independent
length reconstruction. Compensate the raw matrices by $g^{-4n}$ and the
individual chiral signals by $g^{-3n}$ and $g^{-n}$. This removes the
common spinor convention without subtracting the relative phase. The
twist uses boundary geometry only. No internal deficit enters the direct
contraction.

## Did the packet select the intended orientation?

**One vertex.** At $s=J$ close the two open nodes with the original
coherent rays. For each chirality, split the discrete Fourier transform
over $n$ into positive and negative frequencies, sharing the zero mode
equally. The expected chiral slopes have absolute values $3\psi/2$ and
$\psi/2$. Form all four products, apply the packet, then divide the
magnitude of the selected $(+,-)$ component by the sum of the four
magnitudes. Reversing the twist swaps $(+,-)$ with $(-,+)$ and $(+,+)$
with $(-,-)$. The ledger also repeats the split with zero padding to
transform length $4(2N+1)+1$. The vertex columns below use the unpadded
split.

**Three glued vertices.** Independently partition each open transfer
matrix's discrete frequencies by the closest of the four predicted cell
slopes on the circle. Share ties. Apply the packet to each band and
contract all $4^3=64$ band triples at $s=J-4,J,J+4$. The complex sum
reproduces the direct contraction. The share below uses the magnitude of
the $(+\psi_1,+\psi_2,+\psi_3)$ term divided by the sum of 64 magnitudes.
The range covers the three internal spins and all four shapes. The second
grid uses three times the transform length, with zero padding. Neither
share is a probability.

| J | L vertex | U vertex | Glued share | Glued, padded |
| ---: | ---: | ---: | ---: | ---: |
| 28 | 75.0% | 75.1% | 61.0–91.4% | 59.7–93.6% |
| 56 | 91.3% | 91.1% | 85.7–97.7% | 91.5–97.8% |
| 84 | 97.2% | 96.9% | 98.9–99.6% | 97.1–98.8% |
| 112 | 99.0% | 99.0% | 99.1–99.9% | 98.9–99.9% |

The frequency diagnostic uses the predicted slopes to define the bands.
The single-vertex sign split, reversal, untwisted control and internal
phase comparison provide separate checks. At $J=28$ appreciable mixing
remains. A finite Fourier window cannot uniquely identify a geometric
saddle.

## Internal-spin comparison

For each $s$ sum the open matrices over $n$ **before** gluing. By
multilinearity this sums the three offsets independently. Contract all
internal intertwiners with the same unit edge weight as before. Use
$R_m=Z_{J+4m}/Z_J$ and $C=|\sum_s Z_s|/\sum_s |Z_s|$. The latter measures
cancellation within a boundary state. All columns use unit face weight.
The band column repeats the full lattice sum with only the target band
retained in each cell. The last column is the mean complex distance
$D=(|R_{-1}-R^{(2)}_{-1}|+|R_{+1}-R^{(2)}_{+1}|)/2$.

| J | Shape | Fixed C | Untwisted C | Packet C | Band C | Gaussian C | D |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 28 | A | 0.7268 | 0.5659 | 0.8602 | 0.8749 | 0.9128 | 0.9849 |
| 28 | B | 0.6175 | 0.2207 | 0.7925 | 0.7947 | 0.8406 | 1.0734 |
| 28 | LLL | 0.7610 | 0.3489 | 0.9366 | 0.8810 | 0.3658 | 0.9873 |
| 28 | UUU | 0.2363 | 0.0806 | 0.7402 | 0.6134 | 0.3763 | 1.2240 |
| 56 | A | 0.2942 | 0.5926 | 0.8234 | 0.8255 | 0.8532 | 0.3768 |
| 56 | B | 0.0448 | 0.5675 | 0.7292 | 0.7392 | 0.7218 | 0.2297 |
| 56 | LLL | 0.2691 | 0.2885 | 0.4952 | 0.4263 | 0.1375 | 0.5559 |
| 56 | UUU | 0.1568 | 0.4904 | 0.1035 | 0.0747 | 0.1445 | 0.1201 |
| 84 | A | 0.7867 | 0.7724 | 0.7446 | 0.7442 | 0.7975 | 0.2244 |
| 84 | B | 0.7668 | 0.6421 | 0.7167 | 0.7157 | 0.6197 | 0.1961 |
| 84 | LLL | 0.7397 | 0.0647 | 0.1842 | 0.1772 | 0.0517 | 0.2879 |
| 84 | UUU | 0.6956 | 0.4224 | 0.1340 | 0.1312 | 0.0555 | 0.1967 |
| 112 | A | 0.3515 | 0.5141 | 0.6926 | 0.6926 | 0.7454 | 0.1392 |
| 112 | B | 0.1770 | 0.0347 | 0.5790 | 0.5791 | 0.5321 | 0.1281 |
| 112 | LLL | 0.3417 | 0.0812 | 0.0619 | 0.0568 | 0.0194 | 0.1578 |
| 112 | UUU | 0.0087 | 0.1980 | 0.0327 | 0.0315 | 0.0213 | 0.1204 |

### Phase and magnitude at the largest scale

At $J=112$ the table compares the direct ratios to the packet Gaussian.
The phase residuals are wrapped differences from $-2\epsilon$ and
$+2\epsilon$, respectively, with $\epsilon$ the central deficit.

| Shape | Direct lower | Gaussian lower | Direct upper | Gaussian upper | Phase residuals (rad) |
| --- | ---: | ---: | ---: | ---: | ---: |
| A | 0.9495−0.3770i | 0.7982−0.3681i | 0.7007+0.2789i | 0.8255+0.3020i | +0.0134, −0.0126 |
| B | 0.8268+0.5723i | 0.7250+0.4720i | 0.5955−0.4590i | 0.6815−0.5328i | −0.0149, −0.0363 |
| LLL | 0.2243−1.0174i | 0.1155−0.8858i | 0.1153+0.7460i | 0.1825+0.8744i | +0.0493, +0.0143 |
| UUU | −0.0175+0.9911i | −0.0133+0.8512i | −0.0904−0.7456i | −0.0908−0.8465i | −0.0436, −0.0594 |

The direct lower neighbor is consistently larger in magnitude than the
upper neighbor. The centered quadratic model predicts equal magnitudes.
The mean discrepancy is 0.120–0.158 at this scale, while restricting
to the target frequency band moves either ratio by less than 0.010.
The measured out-of-band contributions alone cannot explain the residual.
The [per-orientation follow-up](DELTA3_ORIENTATIONS.md) traces the
imbalance to an O(1/J) tilt from the spin dependence of the prefactor.

At $J=112$, varying $\lambda$ from 1.5 to 4 changes coherence from
0.6866 to 0.7008 on A and from 0.5798 to 0.5648 on B. LLL and UUU are
more sensitive, spanning 0.0224–0.2030 and 0.0227–0.1087. The broader
packet uses the same finite support and is more affected by its edges.
Weighting by $2s+1$ at the default width gives 0.7073, 0.5690, 0.0572
and 0.0302 in table order. These four scales do not determine a
large-spin suppression law.

### Matching the quadratic approximation to the boundary state

Use the same 87-dimensional projected group and ray Hessian $H$ per
$J$ as in the [original phase calculation](DELTA3_PHASE.md). Let $B$
collect the mixed derivatives for the internal spin and three offset
directions, and $Q$ denote the projection basis. At the selected saddle
the twist cancels the three linear boundary terms. For $v=(4m,n_1,n_2,n_3)$
compute

$$
K=-(Q^TB)^T H^{-1}(Q^TB)-\mathrm{diag}(0,\lambda^2,\lambda^2,\lambda^2),
\qquad
Z^{(2)}_{J+4m}\propto e^{i m\alpha}
\sum_{n_1,n_2,n_3=-N}^N \exp\left(\frac{v^TKv}{2J}\right).
$$

The mixed derivatives use the nonlinear brackets, including the signs
of all three rim shifts. The code checks that they annihilate the nine
gauge directions. The phase step $\alpha$ comes from the closed-face
overlap, tested against $4\gamma\epsilon$ modulo $2\pi$. Both
calculations use the same finite offset and internal-spin ranges. The
Gaussian freezes the determinant and measure and retains one branch.

## Implementation and reproduction

The [code](../examples/delta3_packet.py) uses cycle order $(3,4,0,1,2)$
in each chiral 15j. This places the internal spin in one 6j, so the other
four can be reused across $s$. The half-integral rim loop contributes
$(-1)^{2k}$ in each chirality for rim spin $k$. The product is positive.
A Racah basis change aligns the open legs before the invariant trace.
The [tests](../tests/test_delta3_packet.py) check against magnetic tensors,
including half-integral channels, the basis change, an independent
finite-difference boundary derivative and synthetic Fourier modes.
Every run also enforces three controls. The zero-offset control must
recover the earlier ratios. Reversing the twist must conjugate them and
the untwisted ratios must be real. The test suite exercises these
controls only at $J=28$; `--verify` repeats them at every scale.

From the repository root, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
python examples/delta3_packet.py --spin 28 --verify
python -m unittest discover -s tests -p 'test_delta3*.py' -v
python examples/delta3_packet.py --verify
python examples/plot_delta3_packet.py
```

The full run takes several minutes and several GiB of memory at the
largest scale. Only plotting needs matplotlib. Without `--verify` the
script prints the [ledger](../examples/delta3_packet.json) to standard
output, so regenerate it with

```bash
python examples/delta3_packet.py > examples/delta3_packet.json
```

The ledger retains the two
single-vertex signals' band shares, the glued diagnostics, the controls
and all 856 direct complex ratios in ascending spin order. Numerical
comparison uses relative tolerance $10^{-7}$ and absolute tolerance
$10^{-9}$.

The motivation for extrinsic-curvature selection comes from
[Bianchi, Magliaro and Perini](https://arxiv.org/abs/1004.4550).
The four Euclidean asymptotic phases are discussed by
[Barrett et al.](https://arxiv.org/abs/0902.1170). The reduced offset
lattice, finite windows and spectral checks here are specific to this
experiment.

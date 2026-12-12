# What survives the internal spin sum on Δ₃?

**The curved examples show strong cancellation at some spins and a rebound
at others.** For geometry B the sum retains 4.48% of the individual
magnitudes at $J=56$ and 76.68% at $J=84$. All four shapes show a rebound
between those scales. The single gravitational saddle in the
[stationary-phase experiment](DELTA3_PHASE.md) reproduces the Regge phase
at the geometric spin. Its local Gaussian fails to predict even the two
neighboring integrated amplitudes in this test.

This Tier B experiment evaluates a finite Euclidean Spin(4) EPRL amplitude
with $\gamma=1/2$. It includes both orientations, all internal intertwiners
and all admissible internal spins. It does **not** isolate the contribution
of the Regge saddle. Consequently the discrepancy can include interference
among branches, changing prefactors and higher-order terms. Four scales
cannot establish an asymptotic rate or settle the flatness problem.

## Geometry and observable

Glue 01234, 01245 and 01253 around 012. The three internal tetrahedra
are 0123, 0124 and 0125. Every edge is on the boundary. The three rim
squared lengths in order 34, 45, 53 take values $L=12/7$ or $U=16/7$.
All other squared lengths are one. Each shape has the same 18 boundary
spins at fixed $J$. A triangle containing a rim edge carries $8J/7$ and
each other boundary triangle carries $J$. The outward normals change with
shape. A and B repeat the original test. LLL and UUU extend the deficit
range while holding these labels fixed.

| Shape | Rim | Deficit at 012 in radians |
| --- | --- | ---: |
| A | LLU | +0.195690 |
| B | ULU | −0.310161 |
| LLL | LLL | +0.701541 |
| UUU | UUU | −0.816013 |

The deficit is $2\pi-\sum_d\arccos(1-3d/4)$. Boundary data fix the
geometric area corresponding to $s=J$ at 012. In the foam, vary $s$
independently. The other three legs at each internal tetrahedron have
spin $J$. Their chiral labels are integers, so both $3s/4$ and $s/4$
must be integers too. The polygon bound gives $s=0,4,\ldots,3J$.

Let $Z_s$ be the integrated contraction before face weighting. We measure

$$
R_m=Z_{J+4m}/Z_J,\qquad
C(w)=\frac{|\sum_s w_s Z_s|}{\sum_s w_s |Z_s|}.
$$

$C=1$ means constructive addition and $C=0$ means complete cancellation.
This is a measure of interference. A probability or an absolute comparison
of different boundary states would require additional normalization.
Rephasing one fixed boundary multiplies every $Z_s$ by the same phase,
which drops out of both observables. The
[numerical ledger](../examples/delta3_integrals.json) records $|Z_J|$,
$|\sum Z_s|$, $\sum |Z_s|$, the peak spin and every complex $R_m$ as
a real/imaginary pair in ascending $s$.

## Results

The direct calculation uses unit face weight. The last column reweights
the same integrals with the SU(2) dimension. The Gaussian column uses the
earlier single-branch Hessian, unit weight and frozen prefactors. Both
calculations use the same finite lattice.

| J | Shape | Peak s | Direct C | Gaussian C | C with weight 2s+1 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 28 | A | 24 | 0.72679 | 0.91355 | 0.68417 |
| 28 | B | 24 | 0.61751 | 0.84796 | 0.56128 |
| 28 | LLL | 24 | 0.76104 | 0.37519 | 0.70002 |
| 28 | UUU | 24 | 0.23634 | 0.41018 | 0.16151 |
| 56 | A | 56 | 0.29416 | 0.85713 | 0.24973 |
| 56 | B | 56 | 0.04476 | 0.73667 | 0.02129 |
| 56 | LLL | 56 | 0.26907 | 0.14508 | 0.28713 |
| 56 | UUU | 60 | 0.15679 | 0.17228 | 0.17050 |
| 84 | A | 84 | 0.78671 | 0.80418 | 0.80462 |
| 84 | B | 84 | 0.76676 | 0.63998 | 0.78307 |
| 84 | LLL | 84 | 0.73974 | 0.05610 | 0.75717 |
| 84 | UUU | 84 | 0.69559 | 0.07232 | 0.69128 |
| 112 | A | 116 | 0.35149 | 0.75451 | 0.36474 |
| 112 | B | 116 | 0.17697 | 0.55598 | 0.21060 |
| 112 | LLL | 108 | 0.34174 | 0.02169 | 0.33815 |
| 112 | UUU | 104 | 0.00869 | 0.03035 | 0.00042 |

At $J=56$, B cancels more strongly than UUU despite its smaller absolute
deficit. At $J=84$ the order reverses. Both comparisons survive the
change of weight. These data rule out a simple monotone ordering by
absolute deficit on the sampled shapes. They do not isolate curvature
from the other shape information in the coherent boundary state.

The strongest cancellation occurs for UUU at $J=112$. Its coherence
drops from 0.008693 to 0.000418 when the dimension weight is included.
The depth of this minimum is sensitive to the face measure.

### A direct test one spin step away

The previous approximation gives
$R_m^{(2)}=\exp(i m\alpha+8K m^2/J)$ with $\alpha=4\gamma\epsilon$
modulo $2\pi$ and $K=-b^T H^{-1}b$ on the gauge-fixed subspace.
The table shows $J=28$. Across **all 856 ratios** in the ledger,
$\max |\operatorname{Im} R_m|=2.04\times10^{-13}$ to three significant
figures. The calculation retains complex values throughout.

| Shape | s | Direct ratio | Gaussian ratio |
| --- | ---: | ---: | ---: |
| A | 24 | −14.809097 | 0.489890 − 0.315719i |
| A | 32 | +1.053269 | 0.569975 + 0.121654i |
| B | 24 | −5.115721 | 0.490370 + 0.220405i |
| B | 32 | +0.207797 | 0.367472 − 0.392435i |

The largest term occurs below the geometric spin on all four boundaries
at this scale. For B at $J=56$ the peak has moved to $s=56$. The ratios
at $s=52,60$ are about $+0.000061$ and $-0.846251$. The upper neighbor
alone cancels most of the central term. A small summed amplitude can
therefore coexist with substantial individual contributions.

### Why the ratios are real

For either cell type, swapping the two rim vertices exchanges the open
tetrahedra and fixes each boundary tetrahedron as a set. In the local
frame of boundary tetrahedron $a$ this is a reflection $O_a$ with normal
parallel to $n_{a3}-n_{a4}$. The antiunitary spinor map
$U(-O_a)\mathcal J$ implements it, where $U$ lifts the proper rotation
and $\mathcal J$ reverses the normal. The rotation drops out of the
invariant projection. Applying $\mathcal J$ to all rays conjugates the
contraction because the invariant tensors are real and the simultaneous
spin flip preserves the singlets.

The reflected rays match the permuted rays up to phases. Their product
$\eta$, with each spinor phase raised to the corresponding $2j$, depends
only on the fixed boundary. The rim swap transposes the transfer matrix
in the common leg ordering, so $V_s^\dagger=\eta V_s$. One phase choice
therefore makes the whole family Hermitian. The [reflection test](../tests/test_delta3_integrals.py)
computes $\eta$ from the rays for each rim type and checks the matrix
identity at $J=28$, $s=24,28,32$. Relative Frobenius residuals were below
$10^{-13}$ there. Relative errors grow in tiny tails.

For the rephased Hermitian matrices $A,B$, complex conjugation reverses
the order in a trace. Each three-cell word here contains a repeated
matrix, so reversal is a cyclic permutation. For example,
$\overline{\mathrm{tr}(A^2 B)}=\mathrm{tr}(B A^2)=\mathrm{tr}(A^2 B)$.
The original boundary phase cancels in $Z_s/Z_J$. Three distinct
Hermitian factors need not have a real trace.

Consequently any nonzero imaginary part of the single-branch Gaussian
already precludes exact agreement. The signs and magnitudes provide a
further test. A small denominator amplifies the ratios. At $J=28$ the
central term supplies only 5.83% of $\sum_s |Z_s|$ for A and 1.84% for
LLL, with $R_{-1}$ about $-14.81$ and $-45.76$ respectively. At $J=112$
its share ranges from 2.88% to 5.50% across the shapes.

At $J=84$ the central share $p=|Z_J|/\sum_s |Z_s|$ rises to 77.15–88.09%
across all four shapes, up from 40.47–57.46% at $J=56$. The reverse
triangle inequality gives $C(1)\ge 2p-1$. Even maximally destructive
neighbors would thus leave at least 54% coherence at $J=84$, above
every measured $J=56$ value. This explains the rebound from the measured
magnitudes alone. Locating interference nodes of individual saddle
contributions would require a branch-resolved calculation.

## How the integrals are evaluated

The [implementation](../examples/delta3_integrals.py) uses the same
oriented tetrahedral frames and spinors as the stationary calculation.
It reduces normalized Haar integration to finite invariant projectors
and evaluates the resulting sums in double precision. No Regge angle or
Hessian is used to compute $Z_s$.

1. Split each spin $j$ into $(3j/4,j/4)$ using the maximal-spin isometry.
   A coherent state then factorizes. In each chirality, the spin-$j$
   coefficient at magnetic index $m$ is
   $\sqrt{\binom{2j}{j+m}}z_0^{j+m}z_1^{j-m}$. Project the product of
   four unit rays onto normalized four-valent singlets. Leave the projected
   packet unnormalized. This fixes the convention for the magnitudes.
2. In a cell label each tetrahedron by the omitted local vertex. Nodes
   0, 1, 2 are boundary nodes. Leave nodes 3 and 4 open. For each
   chirality contract the three packets with the $K_5$ network to give
   an open matrix. Use cyclic order $(3,0,4,1,2)$ and pair the legs at
   offsets $(-1,-2)$ and $(+1,+2)$. Write $r_i$ for link $(i-1,i)$,
   $t_i$ for $(i,i+2)$ and $k_i$ for the singlet channel at cycle
   position $i$. With $d_j=2j+1$ the integer-spin network coefficient
   in this convention is

$$
\left(\prod_i\sqrt{d_{k_i}}\right)
\sum_x d_x\prod_i
\begin{Bmatrix}
 k_{i-1} & t_{i-2} & x \\
 k_i & t_{i-1} & r_i
\end{Bmatrix}.
$$

3. For diagonal channel $I$ and chiral channels $p,m$ the fusion tensor is
   $F_{Ipm}=U_{JJ}^{Ipm}U_{Js}^{Ipm}\sqrt{d_I/(d_p d_m)}$.
   Here $U_{ab}^{Ipm}$ is the Wigner 9j with rows
   $(a^+,a^-,a),(b^+,b^-,b),(p,m,I)$ times $\sqrt{d_a d_b d_p d_m}$.
   The fast path computes the overlap using magnetic indices $a,-b$,
   where the two stretched rows have unique chiral splittings.
4. With chiral matrices $P,Q$, form
   $V_{IH}=(-1)^I\sum_{p,m,q,n} F_{Ipm}P_{pq}Q_{mn}F_{Hqn}$.
   The two node pairings are $(2,1)(0,012)$ and $(0,012)(1,2)$, where
   012 denotes the hinge leg. Reversing the first pair contributes
   $(-1)^{2J-I}=(-1)^I$. The pair exchange is even.
5. Contract matching orthonormal SU(2) channels with unit edge weight.
   The invariant bilinear pairs dual legs, giving
   $Z_s=\mathrm{tr}(V_{34} V_{45} V_{53})$ with no complex conjugation.
   Cyclic relabeling makes two cell matrices sufficient at each $s$.
   There are 22, 43, 64 and 85 sectors per shape, or 856 contributions
   across all four shapes and scales.

The fast Clebsch–Gordan and Racah tables diagonalize tridiagonal angular
momentum operators. A recurrence fixes eigenvector signs when the endpoint
component is tiny. The [tests](../tests/test_delta3_integrals.py) compare
the coherent projection and open network with explicit magnetic sums and
check fusion and the leg permutation against a four-leg embedding. They
also glue three separately framed cells, check the sums on all scales
and test sensitivity to a sign error on one neighbor and invariance
under a common phase.

## Reproduce

From the repository root with NumPy and SciPy installed, run

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONPATH=src
python examples/delta3_integrals.py --spin 28 --verify
python -m unittest discover -s tests -p 'test_delta3*.py' -v
python examples/delta3_integrals.py --verify
```

The last command includes the more expensive larger scales. Omit
`--verify` to emit JSON. The reference calculation used Python 3.12.16,
NumPy 2.3.5 and SciPy 1.17.0. Verification compares magnitudes and scalar
diagnostics at relative tolerance $10^{-7}$ and the full ratio array at
relative componentwise $L^1$ tolerance $10^{-8}$. It separately checks
both neighbors and the center with relative tolerance $10^{-7}$ and
absolute tolerance $10^{-10}$. Tiny tails can be dominated by roundoff.

For a second evaluation of the coefficients, install `pywigxjpf==1.13.3`
and run `python examples/delta3_wigner_check.py`. This replaces the
coefficient routines with WIGXJPF 3j, 6j and 9j symbols and retains the
network contraction. Across all 22 sectors at $J=28$ the relative
componentwise $L^1$ difference was below $10^{-13}$ for each shape.

## Next test

Use a boundary packet peaked on extrinsic curvature to select a gravitational
orientation. Check the selection first on a single vertex, then compare
the selected and unfiltered neighboring ratios on this complex. That would
help separate branch interference from errors in the local expansion.
A length Regge bulk equation still requires a complex with a free internal
edge. Lorentzian timelike gluing remains a separate test.

## References

- [Alesci et al., Asymptotics of LQG fusion coefficients](https://arxiv.org/abs/0809.3718)
- [Barrett et al., Asymptotic analysis of the EPRL four-simplex amplitude](https://arxiv.org/abs/0902.1170)
- [Engle, Kamiński and Oliveira, Addendum on the flatness problem](https://arxiv.org/abs/2012.14822)

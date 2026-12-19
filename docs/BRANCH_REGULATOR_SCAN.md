# Branch selection under CH regulator removal

## Question

The orientation-transport manuscript computes a 2x2 matrix of branch-resolved
two-vertex amplitudes `A[sigma_L, sigma_R]`, `sigma = +1, -1`, through a shared
timelike tetrahedron, but stops short of a branch-selection claim because no
scan removed the Conrady-Hnybida (CH) regulators. This scan removes them for the
bundled reduced CH source and asks whether the branch structure survives.

Module: [`branch_regulator_scan.py`](../src/timelike_foam/branch_regulator_scan.py).
Ledger: [`paper/data/branch_regulator_scan.json`](../paper/data/branch_regulator_scan.json).
Tests: [`tests/test_branch_regulator_scan.py`](../tests/test_branch_regulator_scan.py).

## What is computed

For each branch pair the complete amplitude sums the equal-`k` paired-discrete
shells `k = 3/2, 2, ..., k_max` and glues each shell with the exact inverse
shared-intertwiner Gram matrix:

\[
A^{(N,k_{\max})}_{\sigma_L\sigma_R}
 = N^2\sum_{k\le k_{\max}} (2k-1)^{4p}
   \big(e^{i\sigma_L S^L(k)}c_L(k;N)\big)^\dagger G_N^{-1}
   \big(e^{i\sigma_R S^R(k)}c_R(k;N)\big),
\qquad G_N=\begin{pmatrix}1&1/N\\1/N&1\end{pmatrix}.
\]

`c(k;N)` are the reduced CH coherent-source coefficients (four boosted
Perelomov packets, factorized pair contraction, identical to the dense path to
`1e-13`), `S(k)` the external channel actions, and `p` the face-weight power.
The `N^2` factor is the existing distributional pair-singlet normalization
(`TimelikeIntertwinerBasis.cutoff_volume_factor`). It accounts for most of the earlier
internal-sum finite-section "non-stabilization": that scan compared unnormalized
amplitudes, whose `N=8 -> 10` change of `0.346` (relative to `N=8`) is mostly
the factor `(8/10)^2`. With `N^2` applied, the same `p=0`, `k <= 12` amplitude
moves `3.548, 3.782, 3.911, 3.995` for `N = 4, 6, 8, 10` (real parts), an
`O(1/N)` approach with a `2.1%` last step.

**Every branch-selection observable below is a ratio of the four amplitudes,
so it is independent of this normalization altogether.**

Observables (scale-free):

- `compatibility_contrast C = (|A++|+|A--|-|A+-|-|A-+|) / sum|A|`: `C>0` means
  globally consistent branch pairs dominate the gluing;
- `diagonal_asymmetry D = (|A++|-|A--|)/(|A++|+|A--|)`: `D != 0` would select
  one global orientation over the other;
- the four normalized weights `|A_ss'|/sum|A|`.

## Regulators removed

1. **SU(1,1) finite section `N`**, by two independent routes that must agree:
   a quadratic fit in `1/N` through `N = 8, 12, 16, 24, 32, 48`, and a direct
   section-free evaluation (`G = I`, packets at `N = 96`, checked against
   `N = 192`; difference `<= 3.4e-16`).
2. **Representation shell cutoff `k_max`** = 3, 6, 12, 24, 48, in the
   section-free limit.
3. **Both together** along the diagonal path `(N, k_max) = (12,3), (16,6),
   (24,12), (32,24), (48,48), (inf,48)`.

Convergence (`tolerance = 1e-2`, max-norm over all observables) requires: at
every `k_max` the last `N` step and the Richardson/section-free gap are small;
the last `k_max` step and the last shell's L1 share are small; the last joint
step is small.

## Channel-action scaling

The manuscript's actions `S^L = (0.73, 1.11)`, `S^R = (0.69, 1.05)` are
`k`-independent external inputs. In a representation sum this is unphysical:
Regge actions are linear in face areas. The scan therefore runs both

- `fixed`: the manuscript's `k`-independent actions;
- `area`: `S(k) = S * k / (3/2)`, equal to the manuscript actions at `k = 3/2`.

Neither is a derived CH stationary phase.

## Results

All four runs pass every convergence criterion.

| Actions | `p` | `C` (regulator-free) | `D` | weights `(++, +-, -+, --)` | last `k_max` step | last joint step |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| fixed | 1 | `+0.03115` | `+0.00023` | `0.258, 0.244, 0.240, 0.258` | `1.0e-4` | `2.1e-3` |
| fixed | 0 | `+0.03309` | `+0.00007` | `0.258, 0.242, 0.241, 0.258` | `3.1e-7` | `1.5e-3` |
| area | 1 | `+0.98257` | `-0.00290` | `0.494, 0.004, 0.005, 0.497` | `2.7e-3` | `7.9e-4` |
| area | 0 | `+0.47630` | `-0.00072` | `0.369, 0.130, 0.131, 0.369` | `2.7e-5` | `3.0e-3` |

Section removal is the easy direction: at every `k_max` the Richardson
extrapolation and the section-free limit agree to `<= 8e-4` (typically
`1.5e-5`), and the last finite step (`N = 32 -> 48`) is `<= 2.2e-3`. The
residual finite-`N` dependence is the `O(1/N)` channel overlap in `G_N`.

Shell removal is where the physics happens. With area-scaled actions the
mismatched pairs carry phases `exp(i(S^L + S^R)k)` that dephase across shells,
while matched pairs carry `exp(i(S^R - S^L)k)`, which nearly cancels. `C`
therefore grows with `k_max` and saturates:

| `k_max` | 3 | 6 | 12 | 24 | 48 |
| --- | ---: | ---: | ---: | ---: | ---: |
| `C`, area, `p=1` | 0.165 | 0.571 | 0.803 | 0.985 | 0.983 |
| `C`, area, `p=0` | 0.163 | 0.425 | 0.471 | 0.476 | 0.476 |

For `p = 1` the shell L1 profile peaks at `k = 11` and the sum is only settled
past `k_max = 24`; any cutoff `k_max <= 12` would have reported a wrong value.

Sensitivity to the left/right source mismatch (regulator-free values):

| Actions | `p` | mismatch 0 | 0.025 (reference) | 0.05 |
| --- | ---: | --- | --- | --- |
| fixed | 1 | `C=0.0313, D=0` | `C=0.0312, D=+0.0002` | `C=0.0309, D=+0.0004` |
| area | 1 | `C=0.9866, D=0` | `C=0.9826, D=-0.0029` | `C=0.9773, D=-0.0050` |
| area | 0 | `C=0.4966, D=0` | `C=0.4763, D=-0.0007` | `C=0.4551, D=-0.0012` |

`D` vanishes identically for symmetric sources and is linear in the mismatch:
it measures left/right asymmetry, not orientation selection.

## What this establishes, and what it does not

Within the reduced CH source on the equal-`k` slice, after removing both CH
regulators:

1. **Branch observables are regulator-independent.** The previously reported
   finite-section non-convergence was mostly the missing `N^2` pair-singlet
   normalization, which the ratios do not see, and the representation sum
   converges for both face weights.
2. **No global orientation is selected.** `|D| <= 0.003` in all runs and is
   exactly zero for symmetric sources: `sigma = +1` and `sigma = -1` survive
   with equal weight, as in the familiar two-term (cosine) structure of
   spin-foam asymptotics.
3. **Branch consistency across the shared tetrahedron is selected only if the
   channel actions scale with area.** Then the internal face sum suppresses the
   mismatched gluings `(+,-)` and `(-,+)`, to under 1% of the weight for
   `p = 1`. With the manuscript's `k`-independent actions the effect is a
   3% contrast.
4. **The size of that suppression is measure dependent** (`C = 0.98` for
   `p = 1`, `0.48` for `p = 0`), so it is not a prediction until the face
   amplitude is fixed.

It does not supply:

- a full mixed-causal CH four-simplex vertex (the source is the reduced
  coherent model);
- generic four-label shell sums (only the equal-`k` diagonal);
- channel actions derived from CH stationary points (they are inputs);
- the continuous series, or regulators of a full vertex (Plancherel or Haar
  quadrature, which the reduced source does not have).

The manuscript's open item, a physical branch-selection claim, therefore stays
open. A draft note with paper-ready wording is in
[`paper/notes/branch_regulator_removal.md`](../paper/notes/branch_regulator_removal.md).

## Reproduce

```bash
python paper/generate_branch_regulator_scan.py          # ~15 s, writes the ledger
timelike-foam-branch-scan --action-scaling area --face-amplitude-power 0 \
    --k-maxes 3 6 12 24 48 --require-convergence --output area-p0.json
```

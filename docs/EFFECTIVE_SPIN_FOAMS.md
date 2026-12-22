# Does an effective spin foam keep curvature?

**Yes, inside a window, and it closes as the hinge grows.** At γ = 0.1 and
labels 300 and 1000, the largest error in the real mean relative to the
classical deficit on the six Δ₃ shapes is 0.46% at α = 1 and 2.66% at α = 6.
The amplitude of a curved configuration is suppressed once the flatness
variable passes x_½ = (ln 2/αs)^½: 14–16 for Euclidean and Lorentzian
spacelike hinges and 8–9 for timelike hinges at α = 1. The flatness
variable is γ|ε|√j for Euclidean and spacelike hinges and |ε|√(γn) for
timelike hinges. A quadratic expansion estimates this scale at small |u|. At fixed γ the flatness problem therefore returns for
large hinges. A macroscopic limit needs γ to shrink with scale.

This is a Tier B fixed-complex calculation with one model input, the
width constant α. It follows the effective spin foam proposal of
[Asante, Dittrich and Haggard 2020](https://doi.org/10.1103/PhysRevLett.125.231301)
and its Lorentzian extension by
[Asante, Dittrich and Padua-Argüelles 2021](https://doi.org/10.1088/1361-6382/ac1b44).
The code is in [`effective_spin_foam.py`](../src/timelike_foam/effective_spin_foam.py).
The ledger comes from [the benchmark](../examples/effective_spin_foam_benchmark.py),
which `--verify` recomputes and checks against the committed values.

## The model

The variables are triangle areas. Spacelike areas are γj with j in ℕ/2;
timelike areas are n in ℕ, independent of γ. Units have
ℓ_P² = 8πGℏ = 1. For each 4-simplex the ten areas are inverted to ten
signed edge squares by adaptive continuation from the reference simplex.
We follow a straight line in signed area squares with a tangent predictor
and Newton correction. A step is halved if the correction exceeds half the
predicted displacement or the spectral radius of J⁻¹(J_new − J) reaches
0.7. The Jacobian is linear in the edge squares, so this bound excludes
a singularity on each accepted chord in exact arithmetic. It gives a local
check only. Different roots can share a determinant sign. We count both
failed reconstructions and causal exclusions in the ledger. The
amplitude of a configuration is

$$
\mathcal A(a)=\exp\Big(i\,S_{\rm AR}(a)-\sum_\tau \frac{|C_\tau(a)|^2}{4\Sigma_\tau^2}\Big),
\qquad
S_{\rm AR}=\sum_{t\ \rm bulk}a_t\varepsilon_t+\sum_{t\ \rm bdry}a_t\psi_t .
$$

Deficits and Hartle–Sorkin turning angles reuse the cancellation-free
branch rules of [`bulk_geometry.py`](../src/timelike_foam/bulk_geometry.py).
C_τ collects the six off-diagonal entries of p = B adj(H) Bᵀ/4. Here p
is the matrix of inner products of the area normals of tetrahedron τ. It
is computed separately in the two simplices that share τ. Boundary
tetrahedra are compared with the reference boundary shape. The width
Σ_τ² = α(9/4)γ(|V_σ²| + |V_σ′²|)/2 saturates the uncertainty relation of the
shape bracket {p₁, p₂} = ±(9/2)γV². Every configuration whose simplices
change signature, change a causal type or flip time orientation is
removed. This removal is the regularity factor Θ_σ.

The order-one constant α and the six-entry quadratic form are
model choices. The published quadratic form differs by a constant
factor. The scans below show how the results move with α.

## Exact checks (Tier A)

- **Length Regge is recovered.** On metric configurations of the
  Euclidean and mixed-causal Lorentzian 1-to-5, the area model returns
  the repository's length-Regge deficits to 3e-14. It returns the
  unsubtracted action to 1e-14 and gluing exponents below 1e-25.
- **Schläfli holds in area variables.** dS_AR/da = ε on Δ₃ to 1.2e-9
  by central differences, in both signatures and for both Lorentzian
  hinge types.
- **Closure.** −Σ_b p_ab equals the signed area square of face a.
- **Folds of the area-length map.** The symmetric Δ₃ shapes of
  [DELTA3_PHASE.md](DELTA3_PHASE.md) sit next to a fold. Their
  bulk area can fall but cannot rise by 2% at fixed boundary areas, so
  the allowed interval is asymmetric. We use three generic embeddings.
The two spacelike shapes retain all labels in both width scans.

## Δ₃: one bulk area, summed exactly (Tier B)

Each scan fixes the shape and boundary data and sums over every
admissible bulk label within eight Gaussian widths of the classical one.
"Coherence" is |Σ𝒜|/Σ|𝒜|. Low coherence means that the curved
configuration interferes itself away; this is how the flatness problem
appears in this model.

### Closed form

Write a = a_c + δ. The gluing exponent is δ²/(4σ²) and, by Schläfli,
S_AR = S_c + ε_c δ + ε′δ²/2. The Gaussian integral with u = 2σ²ε′ gives

- coherence = (1 + u²)^(−1/4) exp(−ε_c²σ²/(1 + u²)),
- ⟨ε⟩ = ε_c/(1 − iu),
- Δε = |ε′|(2σ²)^½(1 + u²)^(−1/4), with Δε = |⟨(ε − ⟨ε⟩)²⟩|^½ the
  complex-weight spread.

By scaling, σ² = αγa·s and ε′ = k/a with shape constants s and k, so
u = 2αγsk, ε_c²σ² = αs·x², and x_½ = (ln 2/αs)^½ exactly at small u.
`one_hinge_gaussian` computes these; the ledger stores them per row.

| Hinge | ε_c | s | k | x_½ (α = 1) | x_½ (α = 6) | Im⟨ε⟩/(γ\|ε_c\|), γ → 0, α = 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Euclidean | 0.2 | 0.00305 | 1.54 | 15.1 | 6.16 | +0.009 |
| Euclidean | −0.4 | 0.00350 | −0.90 | 14.1 | 5.75 | +0.006 |
| Lorentzian timelike | −0.25 | 0.01074 | 3.89 | 8.04 | 3.28 | −0.083 |
| Lorentzian timelike | −0.6 | 0.00855 | 2.83 | 9.00 | 3.68 | −0.048 |
| Lorentzian spacelike | 0.2 | 0.00270 | 6.79 | 16.0 | 6.55 | +0.037 |
| Lorentzian spacelike | −0.2 | 0.00312 | 6.26 | 14.9 | 6.09 | −0.039 |

On clean rows (no excluded label, σ at least one spectral step,
\|u\| ≤ 0.1, coherence > 0.05) a Gaussian fit of x_½ using coherence below 0.999 agrees with the
closed form to 0.4% at α = 1. The coherence agrees to 0.006 and ⟨ε⟩ to
1.4% of \|ε_c\|. At α = 6 the largest mean error on clean rows is 21.72% of |ε_c| for
the spacelike shape ε_c = 0.2, j = 30 and γ = 0.01. Small |u| alone
does not control the finite-area error.

### Selected sums (α = 1)

| Hinge | ε_c | γ | label | u | ⟨ε⟩ exact | ⟨ε⟩ closed form | coherence exact / closed |
| --- | ---: | ---: | ---: | ---: | --- | --- | --- |
| Euclidean | 0.2 | 1 | j = 1000 | 0.009 | 0.2000 + 0.0019i | 0.2000 + 0.0019i | 0.885 / 0.885 |
| Euclidean | −0.4 | 1 | j = 1000 | −0.006 | −0.4000 + 0.0025i | −0.4000 + 0.0025i | 0.572 / 0.572 |
| Lorentzian timelike | −0.6 | 0.1 | n = 1000 | 0.005 | −0.6000 − 0.0029i | −0.6000 − 0.0029i | 0.735 / 0.735 |
| Lorentzian timelike | −0.6 | 5 | n = 100 | 0.242 | −0.5546 − 0.1204i | −0.5669 − 0.1371i | 0.235 / 0.230 |
| Lorentzian spacelike | 0.2 | 1 | j = 1000 | 0.037 | 0.1999 + 0.0073i | 0.1997 + 0.0073i | 0.897 / 0.898 |
| Lorentzian spacelike | −0.2 | 5 | j = 300 | 0.195 | −0.1930 − 0.0380i | −0.1926 − 0.0376i | 0.403 / 0.402 |

Quadratic predictions and comparisons with the 288 sums in the main ledger

1. **Im⟨ε⟩/|ε_c| is u/(1 + u²) with the sign of ε_c·k.** At small γ it
   is linear in αγ and does not fall with scale. Its magnitude peaks at 1/2 when |u| = 1 in the quadratic model.
   The real part falls as 1/(1 + u²); this is the drift of the Lorentzian
   real part at γ ≥ 5.
2. **Coherence collapses onto 2^(−(x/x_½)²) at small u.** At larger u the
   phase curvature widens the window and lowers its height, so coherence
   is not a function of x alone. This is the bound γε√j ≲ O(1) of the
   effective spin foam papers, with the O(1) measured.
3. **x_½ ∝ α^(−1/2) exactly.** For the Euclidean ε_c = −0.4 shape the
   clean-row fits give 28.2, 14.1 and 7.06 at α = 0.25, 1 and 4, against
   28.2, 14.1 and 7.04 from the closed form. At α = 25 every scan row
   loses labels at the fold, so that scan is not used.
4. **Spacelike hinges behave like Euclidean ones.** No label is excluded
   in any of their 64 sums, and their window constants are close to the
   Euclidean ones. Causally irregular configurations are excluded, so
   this does not test the enhancement the published Lorentzian model finds.

Earlier versions of this note fitted one Gaussian in x to every row,
including rows truncated by the inversion domain and rows with large u,
and quoted x_½ = 21, 10.2 and 9.7 for three of these shapes and smaller
Lorentzian slopes. The closed form supersedes them.

A power-law measure (a/a_c)^p with p in {−2, …, 2} moves ⟨ε⟩ of the
timelike ε_c = −0.6 hinge at n = 1000, γ = 0.1 by at most 1.4e-5 and Δε
by less than 0.03%.

## Refinement: 1-to-5, 1-to-9, 1-to-13 (Tier B, quadratic order)

At a flat, length-metric configuration the complex Hessian of
log 𝒜 in the bulk areas splits into the kernel of the constraint
Hessian, which is the length-metric directions, and its range, which
is the non-metric directions.

| Complex | bulk areas | metric directions | Regge null modes | min simplex quality | suppression × γ, min / median |
| --- | ---: | ---: | ---: | ---: | --- |
| 1-to-5 Euclidean | 10 | 5 | 4 | 0.114 | 40.8 / 46.0 |
| 1-to-9 Euclidean | 20 | 10 | 8 | 0.051 | 26.8 / 38.4 |
| 1-to-13 Euclidean | 30 | 15 | 12 | 0.036 | 11.7 / 35.7 |
| 1-to-5 Lorentzian mixed | 10 | 5 | 4 | – | 90.2 / 118.1 |
| 1-to-5 uniform | 10 | 5 | 4 | 0.200 | 42.9 / 42.9 |
| 1-to-9 uniform | 20 | 10 | 8 | 0.111 | 26.3 / 44.6 |
| 1-to-13 uniform | 30 | 15 | 12 | 0.077 | 10.6 / 34.6 |

The suppressions are 1/|μ| for the eigenvalues μ of K_r^(−1/2) R_r K_r^(−1/2)
on the range of the constraint Hessian K (`pencil_suppression`); their
minimum is the minimum of v·K·v / |v·R·v| over all non-metric v. The
ledger also keeps the older eigenvector-of-K ratio. The metric directions
always number the interior edges. On them the dynamics is the
length-Regge Hessian, with four vertex-displacement null modes per
interior vertex. Every suppression scales exactly as 1/γ. The 1-to-9
complex subdivides one child of the first 1-to-5 move and the 1-to-13
complex a second child; no simplex is subdivided twice. The median holds
steady along the ladder, but the weakest mode falls by 2.3 from 1-to-9 to
1-to-13, and by 2.5 with uniform coordinates whose worst simplex is twice
as well shaped. This is only a quadratic expansion on flat backgrounds;
no continuum limit is claimed.

## One observable

On the Lorentzian Δ₃ with a timelike hinge of classical deficit
ε_c = −0.6 and γ = 0.1, the quantum spread of the deficit is

$$
\Delta\varepsilon = 0.3697\,\sqrt{\gamma\,\ell_P^2/a}.
$$

The area fit at α = 1 has slope −0.50001 from 10³ to 3×10⁴ ℓ_P². At
10⁴ ℓ_P² the coefficient Δε√(a/γ) is 0.36966–0.36976 for γ from 0.025 to
0.2. At γ = 0.4 it changes from 0.3828 at eight widths to 0.36935 at
twelve widths. The coherence there is 4.55×10⁻⁶, so the discarded tails
matter. We report twelve widths for this observable. All tested coefficients
change by less than 10⁻⁵ relative between twelve and fourteen widths.
The scans for the window fits still use eight widths. At α = 6 and γ = 0.1,
the coefficient at labels 1000 and 3000 is 0.90364 and 0.90348 respectively.

## Verification under cancellation

The default absolute and relative tolerances are 10⁻⁹ and 10⁻⁶. When the
larger of the two coherences C is below 10⁻³, the absolute tolerance for
ratios of complex-weight sums and derived spread diagnostics increases to
max(10⁻⁹, min(10⁻³, 5×10⁻¹¹/max(C,10⁻¹⁵))). This empirical allowance
accounts for amplification by the small denominator. It does not change
the coherence, geometry, fit or Gaussian prediction checks. Label counts
and exclusions must match exactly. The cutoff checks test truncation
separately from floating-point reproducibility.

## What the foundational papers say about these results

- **Δ₃ is the standard flatness test.** The 3-3 Pachner complex, three
  4-simplices around one interior triangle, is Δ₃.
  [Hellmann and Kamiński 2013](https://doi.org/10.1007/JHEP10%282013%29165)
  use it as their explicit example. For Euclidean EPRL/FK with γ ≠ 0 they
  find that boundary data are suppressed at large boundary spins unless the
  interior deficit obeys γΘ_f = 0 mod 2π. This is a necessary condition,
  not a sufficient one. They trace it to the face amplitude not being
  twisted by γ. The window found here, γ|ε|√j ≲ 15, is the finite-spin
  regime in which that constraint has not yet taken hold.
- **Why the gluing term is needed.**
  [Barrett, Roček and Williams 1999](https://doi.org/10.1088/0264-9381/16/4/025)
  show that unconstrained area-Regge equations force every deficit to
  zero. [Bonzom 2009](https://doi.org/10.1103/PhysRevD.80.064028) finds
  the same flatness when the classical areas are integrated in a lattice
  path integral with the EPRL/FK gluing. The Gaussian constraint term C_τ
  here is the weak gluing that lets curvature survive.
- **The fold is known.** Barrett, Roček and Williams give the edge-square
  example (1, …, 1, a). It has the same ten areas on both sides of a = 2,
  and a = 2 is where the areas peak. The symmetric Δ₃ shapes sit at the
  same kind of fold.
- **One orientation only.** The Euclidean EPRL vertex asymptotics of
  [Barrett et al. 2009](https://doi.org/10.1063/1.3244218) contain
  cos(γΣkΘ) plus two γ-independent terms exp(±iΣkΘ). The effective model
  keeps a single exp(iS_AR) and drops the rest, as the published effective
  models do.
- **Timelike area spectrum.**
  [Conrady and Hnybida 2010](https://doi.org/10.1088/0264-9381/27/18/185011) derive
  timelike area n/2 with n > γ, independent of γ. Asante, Dittrich and
  Padua-Argüelles keep even n only, giving a = n. The benchmark follows
  them. For ε_c = −0.25, n = 30, γ = 20 and α = 1 on [9,51],
  halving the step changes the mean by 3.66×10⁻⁴ and coherence by
  1.38×10⁻⁵ relative. The ledger records both sums. Spacelike labels use the
  full j ∈ ℕ/2 of [Engle et al. 2008](https://doi.org/10.1016/j.nuclphysb.2008.02.018),
  where the published numerics keep integer j.

## Criteria from the project plan

| Criterion | Result |
| --- | --- |
| (a) Regge limit | Metric configurations recover length Regge. At γ = 0.1 and labels 300 and 1000, the maximum real-mean error is 0.46% at α = 1 and 2.66% at α = 6. |
| (b) Curvature not frozen | Passes inside x ≲ x_½ = 8–16 (α = 1) or 3.3–6.5 (α = 6), for Euclidean and both Lorentzian hinge types. Fails outside: at fixed γ, large curved hinges are suppressed. |
| (c) Refinement | Fails for the spread, partial otherwise. Mode counting and 1/γ suppression survive to 1-to-13 on flat backgrounds, but the weakest non-metric mode weakens. On refined curved Δ₃ the spread gains a γ-independent part that no αγ removes ([EFFECTIVE_REFINEMENT.md](EFFECTIVE_REFINEMENT.md)). |
| (d) One observable | The timelike spread is approximately 0.37√(αγℓ_P²/a) at small |u| on this shape. It is specific to Δ₃ and does not survive refinement. |

## Open

- Including causally irregular configurations. The published models
  find that these enhance the amplitude.
- The full refinement limit. Curved backgrounds with up to 31 bulk areas
  are in [EFFECTIVE_REFINEMENT.md](EFFECTIVE_REFINEMENT.md).
- Fixing α from first principles, or matching the published constraint
  form exactly.

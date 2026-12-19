# Does an effective spin foam keep curvature?

**Yes, inside a window, and it closes as the hinge grows.** On Δ₃ the
effective amplitude reproduces the classical Regge deficit. With
γ = 0.1 and j ≥ 300 the real part of ⟨ε⟩ is within 0.1% in Euclidean
signature. Around a Lorentzian timelike hinge it is within 0.2% for
n ≥ 30. The amplitude of a
curved configuration is suppressed once the flatness variable exceeds
about 15 in Euclidean signature and about 10 in Lorentzian signature.
The flatness variable is γ|ε|√j for Euclidean hinges and |ε|√(γa) for
timelike hinges. At fixed γ the flatness problem therefore returns for
large hinges. A macroscopic limit needs γ to shrink with scale.

This is a Tier B fixed-complex calculation with one model input, the
width constant α. It follows the effective spin foam proposal of
[Asante, Dittrich and Haggard 2020](https://doi.org/10.1103/PhysRevLett.125.231301)
and its Lorentzian extension by
[Asante, Dittrich and Padua-Argüelles 2021](https://doi.org/10.1088/1361-6382/ac1b44).
The code is in [`effective_spin_foam.py`](../src/timelike_foam/effective_spin_foam.py).
The ledger comes from [the benchmark](../examples/effective_spin_foam_benchmark.py),
which `--verify` recomputes in about two minutes.

## The model

The variables are triangle areas. Spacelike areas are γj with j in ℕ/2;
timelike areas are n in ℕ, independent of γ. Units have
ℓ_P² = 8πGℏ = 1. For each 4-simplex the ten areas are inverted to ten
signed edge squares by Newton iteration from the reference simplex. The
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
Σ_τ² = α(9/4)γ(V_σ² + V_σ′²)/2 saturates the uncertainty relation of the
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
  unsubtracted action to 1e-14 and a gluing exponent of 1e-26.
- **Schläfli holds in area variables.** dS_AR/da = ε on Δ₃ to 1.2e-9
  by central differences, in both signatures.
- **Closure.** −Σ_b p_ab equals the signed area square of face a.
- **Folds of the area-length map.** The symmetric Δ₃ shapes of
  [DELTA3_PHASE.md](DELTA3_PHASE.md) sit next to a fold. Their
  bulk area can fall but cannot rise by 2% at fixed boundary areas, so
  a sum over that area is one-sided. The benchmark therefore uses two
  generic embeddings, found by a seeded search, whose hinge area can move
  about 6% (Euclidean) and 18% (Lorentzian, negative curvature)
  either way. Positive-curvature Lorentzian shapes of this family allow
  only about 3% growth.

## Δ₃: one bulk area, summed exactly (Tier B)

Each scan fixes the shape and boundary data and sums over every
admissible bulk label within eight Gaussian widths of the classical one.
"Coherence" is |Σ𝒜|/Σ|𝒜|. Low coherence means that the curved
configuration interferes itself away; this is how the flatness problem
appears in this model.

| Hinge | ε_c | γ | label | ⟨ε⟩ | coherence |
| --- | ---: | ---: | ---: | --- | ---: |
| Euclidean | 0.2 | 0.1 | j = 1000 | 0.2000 + 0.0002i | 0.999 |
| Euclidean | 0.2 | 1 | j = 1000 | 0.2000 + 0.0019i | 0.885 |
| Euclidean | 0.2 | 5 | j = 1000 | 0.1998 + 0.0094i | 0.048 |
| Euclidean | −0.4 | 1 | j = 1000 | −0.4000 + 0.0025i | 0.572 |
| Lorentzian timelike | −0.25 | 0.1 | n = 1000 | −0.2500 − 0.0021i | 0.935 |
| Lorentzian timelike | −0.6 | 0.1 | n = 1000 | −0.6000 − 0.0029i | 0.735 |
| Lorentzian timelike | −0.6 | 1 | n = 1000 | −0.5974 − 0.0287i | 0.047 |
| Lorentzian timelike | −0.6 | 5 | n = 100 | −0.5546 − 0.1204i | 0.235 |

Three regularities hold across the 224 sums in the ledger.

1. **Im⟨ε⟩/|ε_c| grows linearly with γ and does not fall with scale.**
   The slope is 0.004 to 0.009 for the Euclidean shapes and 0.024 to
   0.035 for the Lorentzian ones. A Gaussian of width σ² ∝ αγa times a
   phase of slope ε gives exactly this.
2. **Coherence collapses as exp(−(x/x₀)²).** It halves at x = 15 and
   21 for the two Euclidean shapes, and at x = 10.2 and 9.7 for the two
   Lorentzian ones. Here x = γ|ε|√j (Euclidean) or |ε|√(γn)
   (Lorentzian timelike). This is the bound γε√j ≲ O(1) of the
   effective spin foam papers, with the O(1) measured.
3. **A wider Gaussian closes the window sooner.** x_½ is 46, 21 and 7.1
   for α = 0.25, 1 and 4, roughly as α^(−2/3). At α = 25 every scan row
   loses labels at the fold, so that scan is not used.

At γ ≥ 5 the Lorentzian real part also drifts, reaching 63% and 34%
on the two shapes at γ = 20. Rows with coherence below 10⁻³ are dominated by
cancellation and are not used.

## Refinement: 1-to-5, 1-to-9, 1-to-13 (Tier B, quadratic order)

At a flat, length-metric configuration the complex Hessian of
log 𝒜 in the bulk areas splits into the kernel of the constraint
Hessian, which is the length-metric directions, and its range, which
is the non-metric directions.

| Complex | bulk areas | metric directions | Regge null modes | non-metric suppression × γ, min / median |
| --- | ---: | ---: | ---: | --- |
| 1-to-5 Euclidean | 10 | 5 | 4 | 41.6 / 45.9 |
| 1-to-9 Euclidean | 20 | 10 | 8 | 36.3 / 49.4 |
| 1-to-13 Euclidean | 30 | 15 | 12 | 13.7 / 40.6 |
| 1-to-5 Lorentzian mixed | 10 | 5 | 4 | 93.3 / 116.3 |

The metric directions always number the interior edges. On them the
dynamics is the length-Regge Hessian, with four vertex-displacement null
modes per interior vertex. Suppression of each non-metric mode,
v·K·v / |v·R·v|, scales exactly as 1/γ. The median holds steady along the
ladder, but the weakest mode loses a factor of 2.6 between 1-to-9 and
1-to-13. This is only a quadratic expansion on flat backgrounds; no
continuum limit is claimed.

## One observable

On the Lorentzian Δ₃ with a timelike hinge of classical deficit
ε_c = −0.6 and γ = 0.1, the quantum spread of the deficit is

$$
\Delta\varepsilon = 0.3697\,\sqrt{\gamma\,\ell_P^2/a}.
$$

The coefficient is constant to 0.1% for hinge areas from 10³ to
3×10⁴ ℓ_P², and the fitted exponent is −0.5003. Over the same range
⟨ε⟩ = −0.59997 − 0.0029i. The coherence falls from 0.735 to
1e-4, so at γ = 0.1 the hinge stops carrying this curvature somewhere
near a = 10⁴ ℓ_P². The coefficient depends on the shape, and on α through √α.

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
  them. Rerunning the Lorentzian scans and the observable with step 1/2
  moves x_½ by less than 0.01% and the spread coefficient by less than
  0.01%. The γ-slope of Im⟨ε⟩ moves by 0.3%. Spacelike labels use the
  full j ∈ ℕ/2 of [Engle et al. 2008](https://doi.org/10.1016/j.nuclphysb.2008.02.018),
  where the published numerics keep integer j.

## Criteria from the project plan

| Criterion | Result |
| --- | --- |
| (a) Regge limit | Passes for γ ≲ 0.1. Metric configurations reproduce length Regge exactly. Away from them the error is linear in γ and does not shrink with scale. |
| (b) Curvature not frozen | Passes inside x ≲ 10–20. Fails outside: at fixed γ, large curved hinges are suppressed. |
| (c) Refinement | Partial. Mode counting and 1/γ suppression survive to 1-to-13, but the weakest non-metric mode weakens. Only flat backgrounds at quadratic order. |
| (d) One observable | Passes. Δε = 0.37√(γℓ_P²/a) is finite and scale-clean, but depends on the shape and on α. |

## Open

- Lorentzian spacelike hinges in a quantum sum. They appear here only in
  the 1-to-5 mode analysis.
- Including causally irregular configurations. The published models
  find that these enhance the amplitude.
- Non-flat backgrounds and the full refinement limit.
- Fixing α from first principles, or matching the published constraint
  form exactly.

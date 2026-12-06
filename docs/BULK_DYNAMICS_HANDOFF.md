# Bulk gravitational dynamics — work-in-progress handoff

This file is the handoff for the `bulk-gravitational-dynamics` branch, which
builds on PR #18 (`bulk-regge-one-to-five`). It records what is finished, what
is in progress, and what is left, so that someone else can pick up the work.
Delete it, or fold it into `docs/BULK_GRAVITATIONAL_DYNAMICS.md`, once the
work is merged.

## Goal

A reproducible engine for bulk gravitational dynamics on general finite 4D
simplicial complexes, in three geometries. The metric is
`g_kappa = diag(-kappa, -1, -1, -1)`:

- Euclidean (`kappa > 0`),
- Lorentzian mixed-causal (`kappa < 0`),
- intrinsic clocked Carroll (`kappa = 0`).

It is validated on the 1-to-5 move, the 2-to-4 Pachner move, the nested
refinement ladder (`1-to-5`, `1-to-9`, `1-to-13`), and two matter
discretizations.

Deliverables:

1. Modules in `src/timelike_foam/` with tests in `tests/`. They must pass
   `unittest`, `ruff check .`, `mypy` (do **not** add modules to the
   `pyproject.toml` `ignore_errors` list), and `python -m build`.
2. A reproducible benchmark script `examples/bulk_dynamics_benchmark.py` with
   `--write` and `--verify` options, plus the committed ledger
   `examples/bulk_dynamics_ledger.json`.
3. Updated docs: a new `docs/BULK_GRAVITATIONAL_DYNAMICS.md`, plus
   `docs/BULK_REGGE_ONE_TO_FIVE.md`, `docs/EVIDENCE_LEDGER.md`,
   `docs/ARCHITECTURE.md`, `RESEARCH_STATUS.md` and `README.md`.

## Status

| Checkpoint | Content | State |
| --- | --- | --- |
| 1 | `simplicial_complex.py`, `bulk_geometry.py`, `bulk_connection.py`, `bulk_matter.py` + tests (35 tests) | **Done**, verified, commit `3ba852c` |
| 2 | `bulk_dynamics.py` + `tests/test_bulk_dynamics.py` | **Drafted, not independently audited** (see below) |
| 3 | `__init__.py` exports, benchmark + ledger, docs, full CI | **Not started** |

### Checkpoint 1 (done)

- `simplicial_complex.py` (9 tests): `SimplicialFourComplex` validates the
  complex: each tetrahedron is in 1 or 2 simplices, the dual graph is
  connected, and hinge links are cyclic. Also provided:
  - complex builders: `one_to_five_complex`, `pachner_two_to_four_complex`,
    `nested_subdivision_complex`, `refinement_ladder`;
  - reference coordinates: regular, asymmetric, `carroll_connected_coordinates`
    and `mixed_causal_lorentzian_coordinates`;
  - exact Jacobians: `vertex_displacement_jacobian` and
    `carroll_displacement_jacobian`.
- `bulk_geometry.py` (7 tests):
  - `evaluate_complex_regge` uses branch-tracked dihedral angles and returns
    the flat-subtracted action, the unsubtracted action, and the exact
    Schläfli gradient.
  - `evaluate_carroll_bulk_regge` computes `I_Car^(3)(q)` by 16-point
    Gauss–Legendre integration. The leading Carroll Schläfli residual is
    2.2e-16.
  - `verify_carroll_regge_contraction` gives two-sided `O(c^-2)` slopes of
    about -2.00.
  - `reconstruct_simplex_orthochronous` performs orthochronous reconstruction.
  - Caches use a bounded `lru_cache`.
- `bulk_connection.py` (8 tests): `build_complex_spin_connection` lifts the
  gauge along a BFS spanning tree, using an SVD polar lift for `kappa < 0`. It
  provides `H(N)` observer fiber metrics, non-commuting hinge holonomies, and
  Carroll parabolic shear links.
- `bulk_matter.py` (6 tests):
  - fermions with two discretizations, `"symmetric_hopping"` and
    `"simplicial_dirac"`;
  - `H(N)` focusing bosons;
  - `scaling_mode` set to `"unscaled"`, `"carroll"` or `"naive"`;
  - checks: agreement with PR #18 (gradient difference 7e-11),
    boost/`Spin^+(1,3)` covariance, and two-sided `O(c^-2)` matter contraction.

### Checkpoint 2 (drafted, needs audit)

`src/timelike_foam/bulk_dynamics.py` (about 1190 lines) and
`tests/test_bulk_dynamics.py` (6 tests) were written by a worker that ran out
of quota before it reported back. `ruff` and `mypy` are clean on both files.
**No independent audit has been done yet.** The test outcome at handoff time
is recorded in the PR description.

Public API:
`LiftedModeSpectrum`, `analyze_lifted_modes`, `ComplexBulkSolution`,
`solve_complex_bulk`, `CarrollBulkContractionPoint`,
`CarrollBulkContractionReport`, `scan_carroll_bulk_contraction`,
`DiscretizationComparisonReport`, `compare_matter_discretizations`,
`RefinementLevelResult`, `RefinementLadderReport`, `run_refinement_ladder`.

## Remaining plan

### Step A — audit and finish Checkpoint 2

1. Run:
   ```sh
   OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -p "test_bulk_dynamics.py" -v
   ruff check src/timelike_foam/bulk_dynamics.py tests/test_bulk_dynamics.py
   mypy src/timelike_foam/bulk_dynamics.py tests/test_bulk_dynamics.py
   ```
2. Check `solve_complex_bulk` against the intended algorithm below. Pay
   particular attention to the sign conventions and the Broyden update.
3. The tests must assert all of the following:
   - **Regular Euclidean `1-to-5`:** matches PR #18 `solve_regular_bulk`
     (variables, deficits, fermion/boson actions, gradient) to < 1e-7.
   - **Asymmetric Euclidean `1-to-5`:** `certified_gradient_norm < 1e-8`, with
     lifted displacement eigenvalues and `mixing_norm` reported.
   - **Lorentzian mixed-causal `1-to-5` and `2-to-4`:**
     - `certified_gradient_norm < 1e-8`;
     - both elliptic and hyperbolic deficits;
     - non-commuting holonomies;
     - positive focusing margin;
     - for `2-to-4`, `displacement_rank == 0` and `bulk_count == 1`.
   - **Carroll `kappa = 0` on `1-to-5`:**
     - certified gradient < 1e-8;
     - 3 exact spatial zero modes, 1 lifted clock mode, 1 bulk mode.
   - **Two-sided controlled `O(c^-2)` contraction:** slopes in
     `[-2.15, -1.85]` on **both** `2-to-4` and `1-to-5`, compared with the
     naive limit. Naive failures are recorded as `status` / `failure_reason`
     with NaN fields, and slopes are **never** fitted through failed points.
   - **Discretization comparison:** `symmetric_hopping` vs `simplicial_dirac`.
     Both runs converge, and the measured differences are nonzero.
   - **Refinement ladder (`1-to-5`, `1-to-9`, `1-to-13`, `2-to-4` control):**
     - `bulk_count == (1, 2, 3, 1)`;
     - `displacement_rank == (4, 8, 12, 0)`;
     - every level converged with certified gradient < 1e-8.
4. Commit and push.

### Step B — Checkpoint 3: integration, ledger, docs, CI

1. **`src/timelike_foam/bulk_regge.py`:** fix the mypy error that already
   exists at lines 222–228. The loop `for k, (a, b, _) in enumerate(HINGES)`
   shadows the earlier ndarray `a`, `b`; rename them to `va`, `vb`.
2. **`src/timelike_foam/__init__.py`:**
   - Export the public symbols of the five new modules. `BulkDomainError` is
     already exported from `bulk_regge`, so do not import it twice.
   - **Sort `__all__`.** It already fails `RUF022` on `main`/PR #18; run
     `ruff check --fix` for that rule.
3. **`examples/bulk_dynamics_benchmark.py`:** support `--write` and
   `--verify`. `--verify` exits nonzero on a mismatch. Generate
   `examples/bulk_dynamics_ledger.json` with these sections:
   1. Euclidean `1-to-5`, regular and asymmetric: difference from PR #18,
      lifted spectrum, Morse inertia, mixing norm.
   2. Lorentzian mixed-causal `1-to-5` and `2-to-4`: deficits, residuals,
      holonomy commutator, focusing margins, lifted spectrum.
   3. Carroll `kappa = 0`, and controlled vs naive contraction on `2-to-4` and
      `1-to-5`: all points, statuses and slopes.
   4. Discretization comparison on Euclidean `1-to-5` and Lorentzian `2-to-4`.
   5. The refinement ladder: counts, ranks, deficits, margins, gradient norms.
4. **Docs:** every number cited must come from the ledger.
   - Write `docs/BULK_GRAVITATIONAL_DYNAMICS.md`. It covers the formulation,
     incidence, three-geometry Regge and Carroll Schläfli cancellation, the
     spin connection, the matter discretizations, the solver and lifted
     spectrum, ledger tables, and how to reproduce the results.
   - Update the five existing docs, and say which PR #18 open gates are now
     closed.
   - Keep Tier A, Tier C and Open separate (see the evidence boundaries below).
5. **Full CI:**
   ```sh
   OPENBLAS_NUM_THREADS=1 python -m unittest discover -s tests -v
   python -m ruff check .
   python -m mypy            # pyproject.toml unchanged
   python -m build           # then rm -rf dist build src/*.egg-info
   OPENBLAS_NUM_THREADS=1 python examples/bulk_regge_one_to_five.py
   OPENBLAS_NUM_THREADS=1 python examples/bulk_dynamics_benchmark.py --verify
   ```
6. Push, update the PR description with results from the ledger, and mark the
   PR ready for review.

## Key technical findings (needed to continue)

### Carroll scaling law

Take an all-spacelike complex with `s_e = s_e^(0) - kappa q_e`.

- The leading `O(sqrt|kappa|)` Regge sum vanishes identically, by the 4D
  Carroll Schläfli identity.
- The first nonzero term is
  `I_HS_sub(kappa) = kappa sqrt|kappa| I_Car^(3)(q) + O(|kappa|^{5/2})`.

### Sign conventions in the `q` variables

With `scaling_mode="carroll"`, the gravitational action is
`+raw_hs_action / (8 pi G kappa sqrt|kappa|)`. Its gradients are:

- in `q`: `dS_G/dq = +g_s / sqrt|kappa|`, where `g_s` is the gradient from
  `evaluate_complex_regge`;
- in `s`: `dS_G/ds = -g_s / (kappa sqrt|kappa|)`.

With `scaling_mode="naive"`, the gradient in `q` is `-kappa g_s`.

The controlled action matches `evaluate_carroll_bulk_regge` at `O(c^-2)` from
both `kappa = ±1/c^2`.

### Exact Carroll gauge modes

At `kappa = 0`, the `3|V_int|` spatial displacement columns of
`carroll_displacement_jacobian` are an exact symmetry, to all orders, of the
Carroll matter action (measured difference 0 to 1.7e-16). What remains is
`|V_int|` clock shifts plus the bulk modes.

### Solver: what works

- **Full-space Newton/LM fails.** The flat displacement modes have stiffness
  about 1e-4, while the bulk modes have stiffness about 1e2. This causes
  Maratos-type valley-wall stalls (`||g|| ~ 5.6e-5`).
- **`|V_int| = 0` (`2-to-4`):** damped Newton directly in `x` converges in
  under 1 s.
- **`|V_int| > 0`:** use a curvilinear Schur complement `(y, z*(y))`:
  - Parametrize `x(y, z) = x_flat(y) + Q_perp z`. Here `y` moves the interior
    vertices, or only their clocks `c_0(v)` in the Carroll / gauge-slice case.
  - Inner solve: `Q_perp^T g = 0`, using directional matter differences and a
    Hessian from Regge terms only.
  - Outer solve: `R(y) = J_y^T g = 0`, starting from a forward-difference
    Jacobian `B`, then applying the **full unsymmetric Broyden** update
    `B += outer(yv - B sv, sv) / (sv·sv)`. **Do not symmetrize `B`.**
  - On asymmetric Euclidean `1-to-5`: `cond(B) = 6.3`, every step accepted at
    `eta = 1`, `||g_full|| = 2.4e-10` in about 21 s.
- **Final Hessian:** compute it split, as
  `H = H_grav` (from `2 n_int` Regge gradient calls) plus `H_matter` (from
  direct second differences of the scalar `S_M`). This is about 7× faster
  than differencing finite-difference gradients.
- Always run with `OPENBLAS_NUM_THREADS=1`. A warm evaluation of matter on
  `1-to-13` takes about 190 ms.

### Evidence boundaries

- **Tier A:** exact incidence, Regge/Schläfli gradients, holonomy identities,
  the Carroll Regge contraction, gauge covariance.
- **Tier C:** matter couplings and discretizations, stationary roots, lifted
  mode spectra.
- **Open:** spin-foam measure, continuum/coarse-graining limit, global
  existence/stability, and curvature far outside the near-flat patch.

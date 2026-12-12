"""Independent diagnostics for gutama/timelike-foam at e58d5b5.
Run from a checkout with OPENBLAS_NUM_THREADS=1 PYTHONPATH=src python paper/theory_review/review_timelike_foam.py
Add --bulk to rerun the Lorentzian branch and invariant focusing diagnostics.
Add --null to check the dimension formula and explicit bases.
The script is read-only and emits JSON.
"""

import argparse
import json
import platform
from dataclasses import replace
from itertools import combinations

import numpy as np
import scipy
from scipy.linalg import block_diag, eigvalsh, expm

from timelike_foam import equal_area_timelike_disphenoid
from timelike_foam.branches import calculate_branch_gluing_matrix
from timelike_foam.bulk_dynamics import solve_complex_bulk
from timelike_foam.bulk_matter import ComplexMatterConfig, evaluate_carroll_bulk_matter
from timelike_foam.complex import SimplicialTwoVertexComplex
from timelike_foam.curvature import lorentzian_gamma_matrices
from timelike_foam.experiment import reference_orientations, reference_sources
from timelike_foam.geometry import SharedTimelikeTetrahedron
from timelike_foam.intertwiners import TimelikeIntertwinerBasis
from timelike_foam.orientation_experiment import (
    LEFT_CHANNEL_ACTIONS,
    RIGHT_CHANNEL_ACTIONS,
)
from timelike_foam.reconstruction import edge_squared_data
from timelike_foam.simplicial_complex import (
    SimplicialFourComplex,
    carroll_connected_coordinates,
    one_to_five_complex,
    pachner_two_to_four_complex,
)
from timelike_foam.stack import calculate_research_stack
from timelike_foam.vertex import BranchResolvedCHVertexSource


def complex_pair(z):
    return [float(z.real), float(z.imag)]


def paired_sections():
    from timelike_foam.ch_node_derivation import derive_channels_algebraic
    from timelike_foam.conventions import CHSeries
    from timelike_foam.representations import discrete_series_generators

    rows = []
    for k in (1.5, 2.0, 3.5):
        for n in range(2, 8):
            gen = discrete_series_generators(k, n, CHSeries.DISCRETE_PLUS)
            defect = gen.k_plus @ gen.k_minus - gen.k_minus @ gen.k_plus + 2 * gen.k0
            target = np.zeros_like(defect)
            target[-1, -1] = n * (2 * k + n - 1)
            err = np.linalg.norm(defect - target)
            section = derive_channels_algebraic(k, n)
            assert err < 1e-11 and section.dimension == 2
            rows.append((k, n, err, section.supplied_span_residual))
    return {
        "checked": len(rows),
        "k": [1.5, 2, 3.5],
        "sizes": [2, 3, 4, 5, 6, 7],
        "kernel_dimension": 2,
        "max_defect_error": max(r[2] for r in rows),
        "max_span_residual": max(r[3] for r in rows),
    }


def carrier():
    c = SimplicialTwoVertexComplex()
    topology = SimplicialFourComplex((c.left_simplex, c.right_simplex))
    assert topology.interior_tetrahedra == (c.shared_tetrahedron,)
    assert len(topology.boundary_triangles) == 16 and not topology.interior_triangles
    faces = tuple(combinations(c.shared_tetrahedron, 3))
    target = SharedTimelikeTetrahedron.paired_discrete().faces[0].area
    original = calculate_research_stack()
    # Embed the existing disphenoid in z=0. Rescale lengths to match the
    # discrete-area convention and alternate the face sheets by permutation.
    height = 0.35
    intrinsic = equal_area_timelike_disphenoid(height).intrinsic_coordinates
    scale = (target / np.sqrt(1 - height**2)) ** 0.5
    xyz = np.column_stack((scale * intrinsic[[0, 2, 1, 3]], np.zeros(4)))
    left = np.vstack(([0.35, -0.25, 0.45, 0.95], xyz))
    right = np.vstack((xyz, [0.6, 0.55, -0.3, -1.2]))
    geometry = c.reconstruct_geometry(
        edge_squared_data(c.left_simplex, left),
        edge_squared_data(c.right_simplex, right),
    )
    control = calculate_research_stack(geometry=geometry)

    def summarize(r):
        tris = [r.geometry.left.simplex.triangle(t) for t in faces]
        return {
            "causal": [t.causal_type.value for t in tris],
            "areas": [t.area for t in tris],
            "shape_error": r.geometry.shape_matching.max_residual,
            "proper_det": r.geometry.alignment.determinant,
            "orthochronous": bool(r.geometry.alignment.orthochronous),
            "amplitude": complex_pair(r.gluing.total_amplitude),
            "regge": r.coupled_action.regge,
        }

    trial = summarize(control)
    np.testing.assert_allclose(trial["areas"], target, atol=1e-12, rtol=0)
    assert set(trial["causal"]) == {"spacelike"}
    assert trial["orthochronous"] and trial["proper_det"] > 0
    ring = SimplicialFourComplex(((0, 1, 2, 3, 4), (0, 1, 2, 4, 5), (0, 1, 2, 3, 5)))
    assert ring.interior_triangles == ((0, 1, 2),)
    return {
        "shared": faces,
        "boundary_tetrahedra": len(topology.boundary_tetrahedra),
        "interior_tetrahedra": topology.interior_tetrahedra,
        "boundary_triangles": len(topology.boundary_triangles),
        "interior_triangles": topology.interior_triangles,
        "ring_control": ring.hinge_cycles[(0, 1, 2)],
        "paired_target_area": target,
        "default": summarize(original),
        "disphenoid": trial,
        "amplitude_change": abs(
            control.gluing.total_amplitude - original.gluing.total_amplitude
        ),
    }


def orientation():
    t = SharedTimelikeTetrahedron.paired_discrete()
    basis = TimelikeIntertwinerBasis.paired_discrete_series(t, 16)
    left, right = reference_sources()
    lo, ro = reference_orientations()
    A, B = (
        BranchResolvedCHVertexSource(left, LEFT_CHANNEL_ACTIONS),
        BranchResolvedCHVertexSource(right, RIGHT_CHANNEL_ACTIONS),
    )

    def matrix(b, a, d):
        return calculate_branch_gluing_matrix(t, b, a, d, lo, ro).amplitudes

    def contrast(m):
        return float(abs(np.mean(abs(np.diag(m))) - np.mean(abs(np.diag(m[:, ::-1])))))

    # A nontrivial real orthogonal rotation avoids ill-conditioning.
    S = np.array([[1.0, 1.0], [-1.0, 1.0]]) / np.sqrt(2)
    new = basis.transformed(S)
    m = matrix(basis, A, B)
    fresh = matrix(new, A, B)

    def columns(b, a, o):
        return np.column_stack(
            [a.evaluate(t, b, o.with_simplex_branch(s)).coefficients for s in (1, -1)]
        )

    left_columns, right_columns = columns(basis, A, lo), columns(basis, B, ro)
    la, ra = S.T.conj() @ left_columns, S.T.conj() @ right_columns
    transported = basis.cutoff_volume_factor * la.T.conj() @ new.gram_inverse @ ra
    np.testing.assert_allclose(transported, m, atol=1e-12, rtol=0)
    antipode = calculate_branch_gluing_matrix(
        t.boundary_antipode(),
        basis,
        A,
        B.boundary_antipode(),
        lo,
        ro.boundary_antipode((1, 0, 3, 2)),
    ).amplitudes
    pa = np.diag(np.exp(1j * np.asarray(LEFT_CHANNEL_ACTIONS)))

    # Control with no channel preferences or phases.
    def plain(src):
        return BranchResolvedCHVertexSource(
            replace(src, channel_source=(1, 1)), (0.0, 0.0)
        )

    plain_error = np.max(
        abs(
            matrix(new, plain(left), plain(right))
            - matrix(basis, plain(left), plain(right))
        )
    )
    return {
        "canonical_contrast": contrast(m),
        "reevaluated_contrast": contrast(fresh),
        "covariant_error": np.max(abs(transported - m)),
        "plain_error": plain_error,
        "reevaluated_matrix_change": np.max(abs(m - fresh)),
        "phase_metric_defect": np.linalg.norm(
            pa.conj().T @ basis.gram_inverse @ pa - basis.gram_inverse
        ),
        "antipode_complex_distance": np.max(abs(m - antipode)),
        "antipode_magnitude_distance": np.max(abs(abs(m) - abs(antipode))),
        "antipode_complex_distance_right_phase_pi_over_2": np.max(abs(m + antipode)),
    }


def null_formula(spins):
    """The dimension prediction includes zero spins and arbitrary unequal spins."""
    n = sum(k > 0 for k in spins)
    return 6 * min(spins) if n == 4 else (2 if n == 3 else 1)


def null_checks():
    from fractions import Fraction
    from itertools import combinations_with_replacement
    from math import comb

    from timelike_foam.closure_invariants import null_chiral_invariant_space

    def candidates(spins):
        yield {(0, 0, 0, 0): 1}
        active = [i for i, k in enumerate(spins) if k]
        if len(active) == 3:
            vec = {}
            for a, b in zip(active, active[1:] + active[:1]):
                m = [0] * 4
                m[a], m[b] = 1, -1
                vec[tuple(m)] = 1
                vec[tuple(-r for r in m)] = -1
            yield vec
        for h in range(1, min(spins) + 1):
            for i, j in combinations(range(4), 2):
                k, r = sorted(set(range(4)) - {i, j})
                vec = {}
                for a in range(h + 1):
                    for b in range(h + 1):
                        m = [0] * 4
                        m[i], m[j], m[k], m[r] = a, h - a, -b, b - h
                        vec[tuple(m)] = (-1) ** (a + b) * comb(h, a) * comb(h, b)
                yield vec

    def rank_and_check(spins):
        # Exact checks on binomial expansions, independent of the repository's pivots.
        pivots = {}
        for v in candidates(spins):
            rows = {}
            for m, a in v.items():
                assert sum(m) == 0 and all(
                    abs(t) <= spin for t, spin in zip(m, spins, strict=True)
                )
                for i, t in enumerate(m):
                    if t:
                        step = 1 if t > 0 else -1
                        key = (step, m[:i] + (t - step,) + m[i + 1 :])
                        rows[key] = rows.get(key, 0) + abs(t) * a
            assert not any(rows.values())
            v = {k: Fraction(a) for k, a in v.items()}
            while v:
                p = min(v)
                fac = v[p]
                if p not in pivots:
                    pivots[p] = {k: a / fac for k, a in v.items()}
                    break
                for k, a in pivots[p].items():
                    v[k] = v.get(k, 0) - fac * a
                    if not v[k]:
                        del v[k]
        return len(pivots)

    samples = list(combinations_with_replacement(range(6), 4))
    samples += [(k,) * 4 for k in range(6, 11)]
    samples += [(2, 4, 3, 6), (0, 6, 2, 5), (1, 7, 3, 5), (4, 5, 6, 7)]
    equal = {}
    for spins in samples:
        space = null_chiral_invariant_space(spins)
        dim = null_formula(spins)
        rank = rank_and_check(spins)
        assert rank == dim == space.dimension, (spins, rank, dim, space.dimension)
        if len(set(spins)) == 1:
            equal[spins[0]] = dim
    return {
        "checked": len(samples),
        "equal": equal,
        "mixed": len(samples) - len(equal),
        "exact_kernel_and_candidate_rank_match": True,
    }


def shell_probe():
    from timelike_foam.internal_sum import (
        paired_ch_internal_configurations,
        reference_paired_ch_internal_backend,
        sum_internal_sectors,
    )

    cfg = paired_ch_internal_configurations(tuple(1.5 + 0.5 * k for k in range(22)))
    last_shell = cfg[-1].shell
    backend = reference_paired_ch_internal_backend(
        section_cutoff=8, face_amplitude_power=0.0
    )
    S = np.array([[1.0, 0.1], [0.0, 1.0]])

    class Transported:
        name = backend.name
        formulation = backend.formulation
        face_amplitude_convention = backend.face_amplitude_convention
        transformed = False

        def evaluate(self, conf):
            a = backend.evaluate(conf)
            if conf.shell != last_shell:
                return a
            self.transformed = True
            inv = np.linalg.inv(S)
            return replace(
                a,
                left_coefficients=S.T @ a.left_coefficients,
                right_coefficients=S.T @ a.right_coefficients,
                gram_inverse=inv @ a.gram_inverse @ inv.T,
            )

    transported = Transported()
    a = sum_internal_sectors(cfg, backend, relative_tolerance=1e-2)
    b = sum_internal_sectors(cfg, transported, relative_tolerance=1e-2)
    assert transported.transformed, "The final shell was never transported"
    diff = max(
        abs(x.contribution - y.contribution)
        for x, y in zip(a.sectors, b.sectors, strict=True)
    )
    assert diff < 1e-14

    def stats(result):
        return {
            "amplitude": complex_pair(result.amplitude),
            "flag": result.converged,
            "tail_relative": result.tail_relative_estimate,
            "last_l1": result.last_shell_l1_fraction,
        }

    return {
        "before": stats(a),
        "after": stats(b),
        "sector_max_change": diff,
        "basis_condition": np.linalg.cond(S),
    }


def focus_metrics(ev):
    h = block_diag(*ev.connection.fiber_metrics)
    return np.array(
        [
            ev.focusing_min_eigenvalue,
            eigvalsh(ev.focusing_matrix, h)[0],
            ev.normalized_min_eigenvalue,
        ]
    )


def boost_control(ev):
    f = ev.focusing_matrix
    h = block_diag(*ev.connection.fiber_metrics)
    g0, g1, *_ = lorentzian_gamma_matrices()
    # Passive local change of spin frame on site zero only.
    inv = block_diag(expm(-0.35 * g0 @ g1), np.eye(len(f) - 4))
    fb, hb = (inv.conj().T @ z @ inv for z in (f, h))
    generalized = np.max(abs(eigvalsh(fb, hb) - eigvalsh(f, h)))
    assert generalized < 1e-10
    return {
        "raw_min_before": eigvalsh(f)[0],
        "raw_min_after": eigvalsh(fb)[0],
        "generalized_max_change": generalized,
        "logdet_change": abs(np.linalg.slogdet(fb)[1] - np.linalg.slogdet(f)[1]),
    }


def bulk(c, speeds, constrained):
    coords = carroll_connected_coordinates(c, clock_scale=0.25)
    cfg = ComplexMatterConfig(scaling_mode="carroll")
    ref = solve_complex_bulk(c, coords, cfg, kappa=0.0, use_carroll_q=True, tol=2e-9)
    assert ref.fully_converged
    q, ev = ref.variables, ref.evaluation
    flat = evaluate_carroll_bulk_matter(c, coords, config=cfg)
    no_source = replace(cfg, focusing_coupling=0.0)
    flat0 = evaluate_carroll_bulk_matter(c, coords, config=no_source)
    curved0 = evaluate_carroll_bulk_matter(c, coords, q, config=no_source)
    no_fermions = solve_complex_bulk(
        c,
        coords,
        replace(cfg, include_fermion=False),
        kappa=0.0,
        use_carroll_q=True,
        tol=2e-9,
    )
    assert no_fermions.fully_converged
    data = {
        "ref_residual": ref.slice_gradient_norm,
        "q_min": min(q),
        "q_max": max(q),
        "max_carroll_deficit": max(abs(ev.geometry.hinge_carroll_deficits)),
        "shear_defect": ev.connection.carroll_shear_defect,
        "dirac_change": np.linalg.norm(ev.dirac_matrix - flat.dirac_matrix),
        "fermion_action_change": ev.fermion_action - flat.fermion_action,
        "boson_action_change": ev.boson_action - flat.boson_action,
        "boson_change_no_source": curved0.boson_action - flat0.boson_action,
        "q_change_no_fermions": np.linalg.norm(q - no_fermions.variables),
        "columns": ["raw_F", "generalized_F_H", "generalized_F_Delta"],
        "reference": focus_metrics(ev).tolist(),
        "points": [],
    }
    for speed in speeds:
        sol = solve_complex_bulk(
            c,
            coords,
            cfg,
            kappa=-1.0 / speed**2,
            use_carroll_q=True,
            gauge_slice=constrained,
            initial_vars=q,
            tol=2e-9,
            max_iter=12,
        )
        assert sol.converged and (constrained or sol.fully_converged)
        row = {
            "c": speed,
            "status": sol.stationarity,
            "slice": sol.slice_gradient_norm,
            "full": max(sol.gradient_norm, sol.certified_gradient_norm),
            "errors": abs(focus_metrics(sol.evaluation) - focus_metrics(ev)).tolist(),
        }
        data["points"].append(row)
    data["boost_at_last_speed"] = boost_control(sol.evaluation)
    errors = np.array([row["errors"] for row in data["points"][-3:]])
    assert np.all(errors > 0.0)
    data["last_three_slopes"] = np.polyfit(np.log(speeds[-3:]), np.log(errors), 1)[
        0
    ].tolist()
    return data


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError(
            "These checks require assertions. Run without -O or PYTHONOPTIMIZE."
        )
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bulk", action="store_true")
    parser.add_argument(
        "--null",
        action="store_true",
        help="check the null-closure theorem over exact rationals",
    )
    args = parser.parse_args()
    info = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "carrier": carrier(),
        "orientation": orientation(),
        "shell": shell_probe(),
        "paired_sections": paired_sections(),
    }
    if args.null:
        info["null"] = null_checks()
    if args.bulk:
        info["2_to_4"] = bulk(pachner_two_to_four_complex(), [2, 4, 8, 16, 32], False)
        info["1_to_5"] = bulk(one_to_five_complex(), [2, 4, 8, 16], True)
    print(json.dumps(info, indent=2, allow_nan=False))

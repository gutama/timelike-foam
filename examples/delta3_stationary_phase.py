"""Euclidean coherent EPRL critical points on Delta3. See docs/DELTA3_PHASE.md."""

from __future__ import annotations

import argparse
import json
from itertools import combinations, product
from math import pi
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from timelike_foam.lorentz import PAULI
from timelike_foam.simplicial_complex import SimplicialFourComplex
from timelike_foam.spacetime_four_simplex import SpacetimeFourSimplex

HINGE = (0, 1, 2)
CELLS = ((0, 1, 2, 3, 4), (0, 1, 2, 4, 5), (0, 1, 2, 5, 3))
COMPLEX = SimplicialFourComplex(CELLS, name="Delta3")
PAIRS = list(combinations(range(5), 2))
SIGMA = np.array(PAULI)
GAMMA = 0.5
STEP = 4
CENTRAL_AREA = np.sqrt(3) / 4


def lengths(rim):
    """Positive squared lengths. The first three points form a unit equilateral triangle."""
    if len(rim) != 3 or not all(0 < d < 8 / 3 for d in rim):
        raise ValueError("Each rim square must lie in (0, 8/3)")
    edges = dict.fromkeys(COMPLEX.edges, 1.0)
    for cell, d in zip(CELLS, rim, strict=True):
        edges[tuple(sorted(cell[-2:]))] = d
    return edges


def regge(edges):
    """Independent 4D reconstruction. Return areas and interior/boundary turning angles."""
    angles = {f: 2 * pi if f == HINGE else pi for f in COMPLEX.triangles}
    areas = {}
    for s in COMPLEX.simplices:
        sim = SpacetimeFourSimplex.from_edge_squares(
            s, {e: -edges[e] for e in combinations(s, 2)}, kappa=1.0
        )
        for triangle in sim.triangles:
            areas[triangle.vertices] = triangle.metric_area
        for wedge in sim.dihedrals:
            angles[wedge.hinge] -= wedge.interior_angle
    return areas, angles


def unit(v):
    return v / np.linalg.norm(v)


def tetrahedra(cell, edges):
    """Intrinsic Cholesky charts in boundary orientation, opposite on glued tetrahedra."""
    charts = []
    for a in range(5):
        ids = [v for i, v in enumerate(cell) if i != a]
        d = np.array(
            [[0 if i == j else edges[tuple(sorted((i, j)))] for j in ids] for i in ids]
        )
        gram = (d[0, None, :] + d[:, 0, None] - d) / 2
        xyz = np.vstack((np.zeros(3), np.linalg.cholesky(gram[1:, 1:])))
        charts.append(dict(zip(ids, (-1) ** a * xyz, strict=True)))
    return charts


def lift(r):
    """SO(3) rotation to either SU(2) lift. All benchmark chiral spins are integral."""
    q = Rotation.from_matrix(r).as_quat()
    return q[3] * np.eye(2) - 1j * np.einsum("i,ijk->jk", q[:3], SIGMA)


def dual(z):
    return np.array([-z[1].conjugate(), z[0].conjugate()])


def spinor(n):
    return np.linalg.eigh(np.einsum("i,ijk->jk", n, SIGMA))[1][:, 1]


def data(cell, edges):
    charts = tetrahedra(cell, edges)
    normals = np.zeros((5, 5, 3))
    faces = []
    for a, b in PAIRS:
        f = tuple(sorted(set(cell) - {cell[a], cell[b]}))
        frames = []
        for i, j in ((a, b), (b, a)):
            p, q, r = [charts[i][v] for v in f]
            w = np.cross(q - p, r - p)
            area = np.linalg.norm(w) / 2
            n = unit(w)
            normals[i, j] = -n if n @ (charts[i][cell[j]] - p) > 0 else n
            u = unit(q - p)
            frames.append(np.column_stack([u, np.cross(n, u), n]))
        # Intrinsic Levi-Civita identification fixes the coherent boundary phase.
        rot = frames[0] @ frames[1].T
        if np.linalg.norm(rot @ normals[b, a] + normals[a, b]) > 1e-10:
            raise ValueError("Inconsistent tetrahedron orientation")
        faces.append((f, area, lift(rot)))
    return normals, faces


def rotations(n):
    """Solve R_a n_ab = -R_b n_ba using only the 20 local normals, R_0 = I."""
    targets = np.zeros_like(n)
    targets[0] = n[0]
    targets[:, 0] = -n[0]
    choices = []
    for a, b in combinations(range(1, 5), 2):
        # Two scalar products and unit norm give at most two possible matched vectors.
        rows = targets[[a, b], 0]
        rhs = np.array([n[a, b] @ n[a, 0], -n[b, a] @ n[b, 0]])
        center = rows.T @ np.linalg.solve(rows @ rows.T, rhs)
        if center @ center >= 1:
            raise ValueError("No nondegenerate matching")
        offset = unit(np.cross(*rows)) * np.sqrt(1 - center @ center)
        choices.append((center + offset, center - offset))
    solutions = []
    for vectors in product(*choices):
        for (a, b), v in zip(combinations(range(1, 5), 2), vectors, strict=True):
            targets[a, b], targets[b, a] = v, -v
        rot = [np.eye(3)]
        for a in range(1, 5):
            r = np.linalg.lstsq(n[a], targets[a], rcond=None)[0].T
            if (
                np.linalg.norm(r @ n[a].T - targets[a].T) > 1e-9
                or np.linalg.norm(r.T @ r - np.eye(3)) > 1e-9
                or np.linalg.det(r) < 0
            ):
                break
            rot.append(r)
        else:
            solutions.append(np.array([lift(r) for r in rot]))
    if len(solutions) != 2:
        raise ValueError(f"Expected two orientation solutions, got {len(solutions)}")
    return solutions


def bracket(x, y):
    return x[..., 0] * y[..., 1] - x[..., 1] * y[..., 0]


def solve_vertex(cell, edges):
    n, faces = data(cell, edges)
    solutions = rotations(n)
    zs = []
    for u in solutions:
        phase = []
        for (a, b), (_, _, g) in zip(PAIRS, faces, strict=True):
            left, right = spinor(n[a, b]), spinor(n[b, a])
            z = bracket(u[a] @ left, u[b] @ right) / bracket(left, g @ right)
            phase.append(z)
        zs.append(np.array(phase))
    # Use the same orientation rule in every ordered cell. No 4D angle enters it.
    signs = [(z[0] ** 2).imag for z in zs]
    if min(signs) >= -1e-10 or max(signs) <= 1e-10:
        raise ValueError("Cannot separate the two parity branches")
    order = np.argsort(signs)[::-1]
    return n, faces, np.array(solutions)[order], np.array(zs)[order]


# 3 vertices x 2 chiralities x 4 unfixed groups x 3 generators,
# plus 3 shared tetrahedra x 4 spinors x 2 tangent directions.
NVAR = 96
TAU = -0.5j * SIGMA


def shared_charts(vertices):
    """One spinor per (internal tetrahedron, triangle), dual on the second side."""
    charts = {}
    for s, (n, *_) in zip(CELLS, vertices, strict=True):
        for b in range(4):
            charts[s[3], s[b]] = spinor(n[4, b])
    return charts


def leg(cell, n, charts, a, b, group, start):
    """Value, first and second derivatives of X exp(t . tau) |xi(u,v)>."""
    value = spinor(n[a, b])
    first = np.zeros((NVAR, 2), complex)
    second = np.zeros((NVAR, NVAR, 2), complex)
    if a >= 3:
        # The face index is the omitted local vertex. On a shared tetrahedron
        # the retained rim vertex is the other one of the pair (3, 4).
        rim = cell[7 - a]
        opposite = cell[b]
        value = charts[rim, opposite]
        tangents = np.array([dual(value), 1j * dual(value)])
        if a == 3:
            value = dual(value)
            tangents = np.array([dual(t) for t in tangents])
        bloch = np.einsum("i,kij,j->k", value.conj(), SIGMA, value).real
        if np.linalg.norm(bloch - n[a, b]) > 1e-9:
            raise ValueError("Shared spinors are not dual")
        i = 72 + 8 * (rim - 3) + 2 * min(opposite, 3)
        first[i : i + 2] = tangents
        second[i, i] = second[i + 1, i + 1] = -value
    if a:
        j = start + 3 * (a - 1)
        for k, tau in enumerate(TAU, j):
            second[k] = first @ tau.T
            second[:, k] = second[k]
            second[k, k] = -value / 4
        first[j : j + 3] = TAU @ value
    return group @ value, first @ group.T, second @ group.T


def log_wedge(left, right):
    x, dx, d2x = left
    y, dy, d2y = right
    z = bracket(x, y)
    grad = (bracket(dx, y) + bracket(x, dy)) / z
    cross = bracket(dx[:, None, :], dy[None, :, :])
    hess = (bracket(d2x, y) + bracket(x, d2y) + cross + cross.T) / z - np.outer(
        grad, grad
    )
    return z, grad, hess


def variations(vertices, *, rim_shift=None):
    """Differentiate the log integrand per central spin at the geometric labels."""
    charts = shared_charts(vertices)
    grad = np.zeros(NVAR, complex)
    hess = np.zeros((NVAR, NVAR), complex)
    mixed = np.zeros_like(grad)
    step_phase = 1 + 0j
    boundary = np.zeros((NVAR, len(vertices)), complex)

    for v, (cell, (n, faces, groups, _)) in enumerate(
        zip(CELLS, vertices, strict=True)
    ):
        for (a, b), (f, area, _) in zip(PAIRS, faces, strict=True):
            for chirality, sign in enumerate((1, -1)):
                g = groups[chirality]
                start = 24 * v + 12 * chirality
                left = leg(cell, n, charts, a, b, g[a], start)
                right = leg(cell, n, charts, b, a, g[b], start)
                z, d, h = log_wedge(left, right)
                power = 1 + sign * GAMMA
                weight = power * area / CENTRAL_AREA
                grad += weight * d
                hess += weight * h
                if rim_shift is not None and b < 3:
                    boundary[:, v] += rim_shift[a, b] * power * d
                if f == HINGE:
                    mixed += power * d
                    step_phase *= z ** round(STEP * power)

    if rim_shift is not None:
        mixed = np.column_stack((mixed, boundary))
    return grad, hess, mixed, step_phase


def fluctuations(vertices):
    grad, hess, mixed, step = variations(vertices)
    # Project out simultaneous rotations of the four normals in each glued frame.
    _, sing, vh = np.linalg.svd(np.vstack((hess.real, hess.imag)), full_matrices=False)
    if sing[-10] < 1e-7 or sing[-9] > 1e-8:
        raise ValueError("Unexpected gauge nullity")
    q = vh[:-9].T
    reduced = q.T @ hess @ q
    rhs = q.T @ mixed
    k = -rhs @ np.linalg.solve(reduced, rhs)
    return {
        "gradient_max": float(max(abs(grad))),
        "gauge_null_max": float(sing[-9]),
        "mixed_gauge_error": float(max(abs(vh[-9:] @ mixed))),
        "reduced_min_singular": float(np.linalg.svd(reduced, compute_uv=False)[-1]),
        "real_hessian_max": float(np.linalg.eigvalsh(reduced.real)[-1]),
        "schur": [float(k.real), float(k.imag)],
        "spin_step_phase": float(np.angle(step)),
        "spin_step_defect": float(abs(step - 1)),
    }


def compare(rim, j0=1, *, with_fluctuations=False):
    """Compare per central spin. Continuous weights are allowed only as classical symbols."""
    if not np.isfinite(j0) or j0 <= 0:
        raise ValueError("Positive scale required")
    edges = lengths(rim)
    vertices = [solve_vertex(s, edges) for s in CELLS]
    areas, angles = regge(edges)
    ratios = {}
    counts = dict.fromkeys(areas, 0)
    phases = dict.fromkeys(areas, 0.0)
    magnitude_error = 0.0
    conjugacy_error = 0.0
    overlap_product = 1 + 0j
    integral = True
    for _, faces, _, zs in vertices:
        for (f, area, _), pair in zip(faces, zs.T, strict=True):
            if abs(area - areas[f]) > 1e-10:
                raise ValueError("Face areas disagree")
            ratios[f] = area / CENTRAL_AREA
            counts[f] += 1
            magnitude_error = max(magnitude_error, max(abs(abs(pair) - 1)))
            conjugacy_error = max(conjugacy_error, abs((pair[0] * pair[1]) ** 2 - 1))
            exponent = area / CENTRAL_AREA * np.array([1 + GAMMA, 1 - GAMMA])
            phases[f] += exponent @ np.angle(pair**2) / 2
            j = j0 * area / CENTRAL_AREA
            if j < STEP - 1e-9 or abs(j / STEP - round(j / STEP)) > 1e-9:
                integral = False
            else:
                overlap_product *= np.prod(pair ** np.rint(j0 * exponent).astype(int))
    # Choose the continuous exterior-to-turning lift. The raw product above
    # does not use this correction (it exponentiates to 1 on this lattice).
    for f in phases:
        corners = (2 if f == HINGE else 1) - counts[f]
        phases[f] += pi * corners * GAMMA * ratios[f]
    targets = {f: GAMMA * area / areas[HINGE] * angles[f] for f, area in areas.items()}
    result = {
        "rim": list(rim),
        "j0": j0,
        "quantized": integral,
        "deficit": angles[HINGE],
        "bulk_phase": phases[HINGE],
        "boundary_phase": sum(phases[f] for f in COMPLEX.boundary_triangles),
        "phase": sum(phases.values()),
        "regge": sum(targets.values()),
        "max_face_error": max(abs(phases[f] - targets[f]) for f in areas),
        "magnitude_error": magnitude_error,
        "conjugacy_error": conjugacy_error,
        "product_error": abs(overlap_product - np.exp(1j * j0 * sum(targets.values())))
        if integral
        else None,
    }
    if with_fluctuations:
        result.update(fluctuations(vertices))
        result["step_error"] = abs(
            np.exp(1j * result["spin_step_phase"])
            - np.exp(1j * STEP * GAMMA * angles[HINGE])
        )
    return result


def response(rim, h):
    """Boundary derivative on the continuous area symbol, fixed other 14 lengths."""

    def shifted(delta):
        return compare((rim[0] + delta, *rim[1:]))

    high, low = shifted(h), shifted(-h)
    _, angles = regge(lengths(rim))
    d = rim[0]
    dq = (2 - d) / np.sqrt(3 * d * (4 - d))
    schlafli = GAMMA * dq * sum(angles[i, 3, 4] for i in HINGE)
    return {
        "step": h,
        "phase": (high["phase"] - low["phase"]) / (2 * h),
        "regge": (high["regge"] - low["regge"]) / (2 * h),
        "schlafli": schlafli,
    }


def mismatch():
    """Replace one tetrahedron by its equal-area partner. Its closure survives."""
    n, faces = data(CELLS[0], lengths([12 / 7] * 3))
    other, _ = data(CELLS[0], lengths([16 / 7] * 3))
    n[0] = other[0]
    weights = np.zeros((5, 5))
    for (a, b), (_, area, _) in zip(PAIRS, faces, strict=True):
        weights[a, b] = weights[b, a] = area
    residual = np.linalg.norm(np.einsum("ab,abi->ai", weights, n), axis=1).max()
    try:
        rotations(n)
    except ValueError as error:
        return {"closure": residual, "rejection": str(error)}
    raise ValueError("Equal-area shape mismatch unexpectedly matched")


def local_sum(record, scale):
    """Quadratic stationary approximation with prefactors frozen at the saddle."""
    if not record["quantized"] or scale <= 0 or not isinstance(scale, int):
        raise ValueError("Require quantized data and a positive integer scale")
    j = record["j0"] * scale
    k = complex(*record["schur"])
    if k.real >= 0:
        raise ValueError("No Gaussian decay")
    # j_int in [0,3j], parity of both chiral intertwiners requires steps of four.
    m = np.arange(-j // STEP, 2 * j // STEP + 1)
    weights = np.exp(0.5 * k * (STEP * m) ** 2 / j)
    return float(
        abs(weights @ np.exp(1j * m * record["spin_step_phase"])) / np.sum(abs(weights))
    )


def benchmark():
    lo, hi = 12 / 7, 16 / 7

    def sample(rim, j):
        return compare(rim, j, with_fluctuations=True)

    a, b = [sample((d, lo, hi), 28) for d in (lo, hi)]
    # 4n^2 - 3p^2 = 1 gives exactly admissible q=p/n at d=2-1/n.
    sequence = [sample([2 - 1 / n] * 3, 4 * n) for n in (13, 181, 2521)]
    return {
        "incidence": {
            "hinge": list(COMPLEX.interior_triangles[0]),
            "cycle": list(COMPLEX.hinge_cycles[HINGE]),
            "internal_tetrahedra": len(COMPLEX.interior_tetrahedra),
            "internal_edges": len(COMPLEX.interior_edges),
            "boundary_triangles": len(COMPLEX.boundary_triangles),
            "boundary_tetrahedra": len(COMPLEX.boundary_tetrahedra),
        },
        "flat_continuous": sample((2, 2, 2), 28),
        "same_spins": [a, b],
        "delta_phase": 28 * (b["phase"] - a["phase"]),
        "delta_regge": 28 * (b["regge"] - a["regge"]),
        "response": [response(a["rim"], h) for h in (1e-3, 5e-4, 2.5e-4)],
        "shape_mismatch": mismatch(),
        "near_flat_quantized": sequence,
        "quadratic_only": {
            "fixed_geometry": [
                {"spin": 28 * s, "coherence": local_sum(a, s)} for s in (1, 4, 16, 64)
            ],
            "changing_geometry": [
                {"spin": r["j0"], "coherence": local_sum(r, 1)} for r in sequence
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", action="store_true", help="compare with committed results"
    )
    opts = parser.parse_args()
    result = benchmark()
    if not opts.verify:
        print(json.dumps(result, indent=2, allow_nan=False))
        return
    expected = json.loads(Path(__file__).with_suffix(".json").read_text())
    verify(expected, result)
    print("Delta3 critical phase, response and spin diagnostics reproduced.")


# Residual fields sit at round-off on the reference run. An absolute
# tolerance would hide a loss of precision, so they get an upper bound.
RESIDUALS = {
    "gradient_max",
    "max_face_error",
    "gauge_null_max",
    "mixed_gauge_error",
    "magnitude_error",
    "conjugacy_error",
    "step_error",
    "product_error",
    "closure",
}


def verify(reference, actual, path="root"):
    if (
        isinstance(reference, dict)
        and isinstance(actual, dict)
        and reference.keys() == actual.keys()
    ):
        for k in reference:
            verify(reference[k], actual[k], f"{path}.{k}")
    elif (
        isinstance(reference, list)
        and isinstance(actual, list)
        and len(reference) == len(actual)
    ):
        for i, (x, y) in enumerate(zip(reference, actual, strict=True)):
            verify(x, y, f"{path}[{i}]")
    elif isinstance(reference, float) and isinstance(actual, (float, np.floating)):
        if path.rsplit(".", 1)[-1] in RESIDUALS or abs(reference) < 1e-12:
            ok = abs(actual) <= max(100 * abs(reference), 1e-13)
        else:
            ok = np.isclose(reference, actual, rtol=1e-7, atol=1e-9)
        if not ok:
            raise ValueError(f"{path} expected {reference}, got {actual}")
    elif type(reference) is not type(actual) or reference != actual:
        raise ValueError(f"Mismatch at {path}")


if __name__ == "__main__":
    main()

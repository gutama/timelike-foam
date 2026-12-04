"""Exact finite checks for the hypercomplex Clifford-Weyl paper.

Requires Python 3.11+ and SymPy. No timelike-foam installation is needed.
The formulas are independently implemented in unnormalized chiral columns;
rank calculations use exact rationals. No numerical rank cutoff is used.
"""
from __future__ import annotations

import argparse
import itertools
import json
import math
import platform
from pathlib import Path

import sympy as sp
from sympy.polys.matrices import DomainMatrix

ROOT = Path(__file__).resolve().parent


def scalar_add(a, b):
    return a[0] + b[0], a[1] + b[1]


def scalar_mul(a, b, tau):
    return a[0] * b[0] - tau * a[1] * b[1], a[0] * b[1] + a[1] * b[0]


def scalar_pow(a, n, tau):
    out = (1, 0)
    for _ in range(n):
        out = scalar_mul(out, a, tau)
    return out


ZERO = (0, 0)
ONE = (0, 0, 0, 0)
Q = (1, 0, 0, 0)
P = (0, 1, 0, 0)
XI = (0, 0, 1, 0)
ETA = (0, 0, 0, 1)


def monomial(key, coefficient=(1, 0)):
    return {key: coefficient} if coefficient != ZERO else {}


def accumulate(out, key, coeff):
    new = scalar_add(out.get(key, ZERO), coeff)
    if new == ZERO:
        out.pop(key, None)
    else:
        out[key] = new


def plus(a, b, sign=1):
    out = dict(a)
    for k, (r, s) in b.items():
        accumulate(out, k, (sign * r, sign * s))
    return out


def multiply(a, b, tau):
    # hbar=2: [q,p]=2J, xi^2=eta^2=1, xi eta=-eta xi.
    out = {}
    for (q1, p1, x1, y1), c1 in a.items():
        for (q2, p2, x2, y2), c2 in b.items():
            sign = (-1) ** (y1 * x2)
            for k in range(min(p1, q2) + 1):
                falling = math.factorial(q2) // math.factorial(q2 - k)
                factor = sign * math.comb(p1, k) * falling
                coeff = scalar_mul(scalar_mul(c1, c2, tau), scalar_pow((0, -2), k, tau), tau)
                key = (q1 + q2 - k, p1 + p2 - k, (x1 + x2) % 2, (y1 + y2) % 2)
                accumulate(out, key, (factor * coeff[0], factor * coeff[1]))
    return out


def adjoint(a, tau):
    out = {}
    for (q, p, x, y), (r, s) in a.items():
        reversed_even = multiply(monomial((0, p, 0, 0)), monomial((q, 0, 0, 0)), tau)
        for (qa, pa, _, _), c in reversed_even.items():
            z = scalar_mul((r, -s), c, tau)
            sign = (-1) ** (x * y)
            accumulate(out, (qa, pa, x, y), (sign * z[0], sign * z[1]))
    return out


def algebra_checks(tau):
    i, q, p, x, y = (monomial(j) for j in (ONE, Q, P, XI, ETA))
    assert plus(multiply(q, p, tau), multiply(p, q, tau), -1) == monomial(ONE, (0, 2))
    assert multiply(x, x, tau) == i == multiply(y, y, tau)
    assert plus(multiply(x, y, tau), multiply(y, x, tau)) == {}
    assert plus(multiply(q, x, tau), multiply(x, q, tau), -1) == {}
    basis = [monomial(key) for key in itertools.product(range(3), range(3), range(2), range(2)) if sum(key) <= 2]
    # Include a J-valued coefficient explicitly to exercise the scalar involution.
    basis.append(monomial(ONE, (0, 1)))
    for a, b, c in itertools.product(basis, repeat=3):
        assert multiply(multiply(a, b, tau), c, tau) == multiply(a, multiply(b, c, tau), tau)
    for a, b in itertools.product(basis, repeat=2):
        assert adjoint(adjoint(a, tau), tau) == a
        assert adjoint(multiply(a, b, tau), tau) == multiply(adjoint(b, tau), adjoint(a, tau), tau)
    return {"tau": tau, "basis_elements": len(basis), "associativity_cases": len(basis) ** 3,
            "adjoint_product_cases": len(basis) ** 2, "generator_relations": "passed"}


def ladder_blocks(spins):
    """D(kappa)=D0+kappa D1 on total weight zero, without the common factor i.

    H_m=w^(l-|m|) z_m^|m| + lower w-degree harmonic corrections.
    Inward coefficient -2|m|, outward (l-|m|)(l+|m|+1)/(2(|m|+1)).
    Rows keep the two total weight +1 and -1 constraints separate.
    """
    states = list(itertools.product(*(range(-l, l + 1) for l in spins)))
    cols = [s for s in states if sum(s) == 0]
    target = [s for s in states if abs(sum(s)) == 1]
    row = {s: i for i, s in enumerate(target)}
    d0, d1 = {}, {}
    for c, m_tuple in enumerate(cols):
        for f, (l, m) in enumerate(zip(spins, m_tuple, strict=True)):
            for direction in (-1, 1):
                dest = m + direction
                if abs(dest) > l:
                    continue
                nxt = list(m_tuple)
                nxt[f] = dest
                ix = (row[tuple(nxt)], c)
                r = abs(m)
                if m * direction < 0:
                    d0[ix] = d0.get(ix, 0) - 2 * r
                else:
                    val = sp.Rational((l - r) * (l + r + 1), 2 * (r + 1))
                    d1[ix] = d1.get(ix, 0) + val
    shape = (len(target), len(cols))
    a = sp.SparseMatrix(*shape, d0)
    b = sp.SparseMatrix(*shape, d1)
    return len(states), cols, target, a, b


def exact_rank(mat):
    return DomainMatrix.from_Matrix(mat).convert_to(sp.QQ).rank()


def compact_dimension(spins):
    low = max(abs(spins[0] - spins[1]), abs(spins[2] - spins[3]))
    high = min(spins[0] + spins[1], spins[2] + spins[3])
    return max(0, high - low + 1)


def geometry_jet_rank(cols, targets, d0, d1, order):
    """Exact rank on Q[t]/(t^order), split by total |m|-2*power.

    Inward steps decrease total |m| by one, outward steps increase it
    by one and raise t-power by one. Each maps grade g to g-1.
    """
    col_groups, row_groups = {}, {}
    col_index, row_index = {}, {}
    for j in range(order):
        for c, m in enumerate(cols):
            g = sum(map(abs, m)) - 2 * j
            group = col_groups.setdefault(g, [])
            col_index[(j, c)] = (g, len(group))
            group.append((j, c))
        for r, m in enumerate(targets):
            g = sum(map(abs, m)) - 2 * j + 1
            group = row_groups.setdefault(g, [])
            row_index[(j, r)] = (g, len(group))
            group.append((j, r))
    blocks = {}
    for j in range(order):
        for (r, c), val in d0.todok().items():
            cg, ci = col_index[(j, c)]
            rg, ri = row_index[(j, r)]
            assert cg == rg
            blocks.setdefault(cg, {})[(ri, ci)] = val
        if j + 1 < order:
            for (r, c), val in d1.todok().items():
                cg, ci = col_index[(j, c)]
                rg, ri = row_index[(j + 1, r)]
                assert cg == rg
                blocks.setdefault(cg, {})[(ri, ci)] = val
    return sum(exact_rank(sp.SparseMatrix(len(row_groups[g]), len(col_groups[g]), entries))
               for g, entries in blocks.items())


def _face_monomials(l):
    """Exponents (a, b, c) of w^a z^b zbar^c in degree l."""
    return [(a, b, l - a - b) for a in range(l + 1) for b in range(l + 1 - a)]


def _face_constraints(mono):
    """Single-face images of w^a z^b zbar^c, as (kind, t-power, target, coefficient).

    Delta_t = t d_w^2 + 4 d_z d_zbar, R_t = 2 w d_zbar - t z d_w and
    L_t = 2 w d_z - t zbar d_w, so that R_t and L_t are X_1 + i X_2 and X_1 - i X_2 at kappa = t.
    """
    a, b, c = mono
    out = []
    if b and c:
        out.append(("lap", 0, (a, b - 1, c - 1), 4 * b * c))
    if a >= 2:
        out.append(("lap", 1, (a - 2, b, c), a * (a - 1)))
    if c:
        out.append(("R", 0, (a + 1, b, c - 1), 2 * c))
    if b:
        out.append(("L", 0, (a + 1, b - 1, c), 2 * b))
    if a:
        out.append(("R", 1, (a - 1, b + 1, c), -a))
        out.append(("L", 1, (a - 1, b, c + 1), -a))
    return out


def monomial_jet_leading_dims(spins, max_order):
    """Leading dimensions a_1..a_max_order in the (w, z, zbar) monomial basis.

    An independent cross-check of the chiral computation: it imposes the
    t-dependent harmonic condition on each face and the summed raising and
    lowering constraints directly on all total-weight-zero monomials, and
    uses neither the chiral recurrence nor the ladder coefficients. Exact
    rational ranks, split by the grade sum(b + c) - 2 * t_power.
    """
    cols = [tup for tup in itertools.product(*(_face_monomials(l) for l in spins))
            if sum(b - c for _, b, c in tup) == 0]
    entries = []
    for ci, tup in enumerate(cols):
        for f, mono in enumerate(tup):
            for kind, power, image, value in _face_constraints(mono):
                target = (*tup[:f], image, *tup[f + 1:])
                row = (kind, f if kind == "lap" else None, target)
                entries.append((power, row, ci, value))
    grade = {ci: sum(b + c for _, b, c in tup) for ci, tup in enumerate(cols)}
    dims = []
    for order in range(1, max_order + 1):
        blocks = {}
        for j in range(order):
            for power, row, ci, value in entries:
                if j < power:
                    continue
                g = grade[ci] - 2 * (j - power)
                block = blocks.setdefault(g, {})
                key = ((j, row), (j - power, ci))
                block[key] = block.get(key, 0) + value
        rank = 0
        for block in blocks.values():
            rows = {r: i for i, r in enumerate(sorted({r for r, _ in block}, key=repr))}
            cidx = {c: i for i, c in enumerate(sorted({c for _, c in block}))}
            sparse = {}
            for (r, c), v in block.items():
                if v:
                    sparse.setdefault(rows[r], {})[cidx[c]] = sp.QQ(v)
            rank += DomainMatrix(sparse, (len(rows), len(cidx)), sp.QQ).rank()
        dims.append(order * len(cols) - rank)
    return [dims[0], *(b - a for a, b in itertools.pairwise(dims))]


def closure_checks(spins, cross_check_max_l):
    n, cols, targets, d0, d1 = ladder_blocks(spins)
    w = len(cols)
    ranks = {str(k): exact_rank(d0 + k * d1) for k in (1, -1, 0)}
    dims = {k: w - v for k, v in ranks.items()}
    assert dims['1'] == dims['-1'] == compact_dimension(spins)
    # Geometry jet kappa=epsilon, with the quantization constraint already normalized.
    # (D0 f, D1 f + D0 g)=0 and rotation requires weight zero in both components.
    jet_rank = geometry_jet_rank(cols, targets, d0, d1, 2)
    jet_dim = 2 * w - jet_rank
    liftable = jet_dim - dims['0']
    assert 0 <= liftable <= dims['0']
    assert liftable >= dims['1']  # every rational generic section gives a limiting vector
    if spins == (1, 1, 1, 1):
        # Independent unsplit first-order block rank check.
        jet = sp.BlockMatrix([[d0, sp.zeros(*d0.shape)], [d1, d0]]).as_explicit()
        assert exact_rank(jet) == jet_rank
    jet_orders = [{"order": 1, "rank": ranks['0'], "kernel_dim": dims['0'], "leading_dim": dims['0']}]
    last_dim = dims['0']
    for order in range(2, 2 * sum(spins) + 3):
        rank = jet_rank if order == 2 else geometry_jet_rank(cols, targets, d0, d1, order)
        dim = order * w - rank
        leading = dim - last_dim
        assert dims['1'] <= leading <= jet_orders[-1]['leading_dim']
        jet_orders.append({"order": order, "rank": rank, "kernel_dim": dim, "leading_dim": leading})
        last_dim = dim
        if leading == dims['1']:
            break
    assert jet_orders[-1]['leading_dim'] == dims['1']
    elementary_divisors = {str(a['order']): a['leading_dim'] - b['leading_dim']
                           for a, b in itertools.pairwise(jet_orders)
                           if a['leading_dim'] != b['leading_dim']}
    cross_check = None
    if max(spins) <= cross_check_max_l:
        chiral = [row['leading_dim'] for row in jet_orders]
        monomial = monomial_jet_leading_dims(spins, len(chiral) + 1)
        assert monomial == [*chiral, chiral[-1]], (spins, monomial, chiral)
        cross_check = {"basis": "w^a z^b zbar^c monomials, t-dependent Laplacian", "leading_dims": monomial,
                       "matches_chiral_and_stable_one_order_past": True}
    return {"spins": list(spins), "full_real_carrier_dim": n, "weight_zero_dim": w,
            "ladder_rows": d0.rows, "ladder_ranks": ranks, "invariant_dim": dims,
            "naive_dual_dim": {k: n + v for k, v in dims.items()},
            "normalized_dual_dim": {k: 2 * v for k, v in dims.items()},
            "nilpotent_excess_dim": {k: n - v for k, v in dims.items()},
            "geometry_jet_rank": jet_rank, "geometry_jet_dim": jet_dim,
            "liftable_null_leading_dim": liftable, "first_order_obstruction_rank": dims['0'] - liftable,
            "geometry_jet_orders": jet_orders, "positive_elementary_divisor_multiplicities": elementary_divisors,
            "monomial_cross_check": cross_check}


def linear_cartesian_checks():
    ident = sp.eye(3)
    out = []
    for k in (1, -1, 0):
        operators = [sp.Matrix([[0, 1, 0], [-k, 0, 0], [0, 0, 0]]),
                     sp.Matrix([[0, 0, 1], [0, 0, 0], [-k, 0, 0]]),
                     sp.Matrix([[0, 0, 0], [0, 0, 1], [0, -1, 0]])]
        assert operators[0] * operators[1] - operators[1] * operators[0] == -k * operators[2]
        totals = []
        for op in operators:
            total = sp.zeros(81)
            for f in range(4):
                total += sp.kronecker_product(*(op if g == f else ident for g in range(4)))
            totals.append(total)
        d = sp.Matrix.vstack(*totals)
        rank = exact_rank(d)
        naive = sp.Matrix.vstack(sp.zeros(*d.shape).row_join(sp.zeros(*d.shape)), d.row_join(sp.zeros(*d.shape)))
        lifted = sp.diag(d, d)
        naive_rank = exact_rank(naive)
        lifted_rank = exact_rank(lifted)
        assert naive_rank == rank and lifted_rank == 2 * rank
        out.append({"kappa": k, "constraint_rank": rank, "ordinary_dim": 81 - rank,
                    "naive_dual_rank": naive_rank, "naive_dual_dim": 162 - naive_rank,
                    "normalized_dual_rank": lifted_rank, "normalized_dual_dim": 162 - lifted_rank})
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max-l', type=int, default=4, choices=range(1, 6))
    parser.add_argument('--cross-check-max-l', type=int, default=4, choices=range(6),
                        help='largest label recomputed in the monomial basis (5 takes about two minutes)')
    args = parser.parse_args()
    data = {"schema": "hypercomplex-clifford-weyl-exact-v2",
            "repository_reference": "f2cf62227bd83b9a0355e68b81e87eefcaaca8ca",
            "runtime": {"python": platform.python_version(), "sympy": sp.__version__},
            "algebra_checks": [algebra_checks(t) for t in (1, 0, -1)],
            "linear_cartesian_checks": linear_cartesian_checks(),
            "closure": []}
    samples = [(l,) * 4 for l in range(1, args.max_l + 1)] + [(1, 1, 1, 2), (0, 1, 1, 1), (2, 0, 0, 0)]
    for spins in samples:
        row = closure_checks(spins, args.cross_check_max_l)
        data["closure"].append(row)
        checked = 'monomial cross-check passed' if row['monomial_cross_check'] else 'no monomial cross-check'
        print(spins, row['invariant_dim'], 'jet', row['geometry_jet_dim'], 'liftable', row['liftable_null_leading_dim'],
              checked, flush=True)
    for row in data['linear_cartesian_checks']:
        k = str(row['kappa'])
        assert row['ordinary_dim'] == data['closure'][0]['invariant_dim'][k]
        assert row['naive_dual_dim'] == data['closure'][0]['naive_dual_dim'][k]
    path = ROOT / 'data' / 'exact_verification.json'
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    print('Wrote', path)


if __name__ == '__main__':
    main()

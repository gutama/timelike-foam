"""Run with python examples/bulk_regge_one_to_five.py after installation."""

import json

import numpy as np

from timelike_foam.bulk_regge import (
    evaluate_bulk_regge,
    flat_radial_squares,
    regular_bulk_boundary,
    solve_regular_bulk,
)

p = regular_bulk_boundary()
vac = evaluate_bulk_regge(p, flat_radial_squares(p))
sol = solve_regular_bulk()
ev = sol.evaluation
print(json.dumps({
    "scope": "Euclidean regular fixed-boundary stationary model; not a minimum or continuum claim",
    "vacuum_deficits": vac.deficits.tolist(),
    "vacuum_hessian_eigenvalues": sol.vacuum_hessian_eigenvalues.tolist(),
    "radial_signed_squares": ev.geometry.radial_squares.tolist(),
    "interior_deficits": ev.geometry.deficits.tolist(),
    "full_gradient_norm": float(np.linalg.norm(sol.gradient)),
    "focusing_min_eigenvalue": float(ev.focusing_eigenvalues[0]),
    "shape_residual": ev.connection.shape_residual,
    "spin_residual": ev.connection.spin_residual,
    "hinge_loop_residual": ev.connection.hinge_residual,
}, indent=2))

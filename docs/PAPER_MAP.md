# Paper-to-code map

## Matter-first dynamics (2606.0064)

- `lorentz.py`: `SL(2,C)`/spacetime-algebra transport and bivector logarithms.
- `reconstruction.py`: signed-length Lorentzian Gram reconstruction on both
  four-simplices, complete shared-tetrahedron metric matching, and frame
  alignment. See `LORENTZIAN_RECONSTRUCTION.md` for the classical/dynamical
  transfer boundary.
- `matter_graph.py`: graph Dirac determinant, cycle holonomies, propagator current,
  and induced stationarity equation.
- Evidence boundary: induced finite model; no Einstein continuum claim.

## Matter-first spin foams (2606.0074)

- `reconstruction.py`: simplicity invariant ray, closure/admissibility bridge,
  and shared shape checks.
- `recoupling.py`: four-valent intertwiners and 15j.
- `eprl.py` and `sl2cfoam.py`: certified principal-series generators, normalized
  and phased `B4`, complete four-booster tensors, exact tree changes, and pinned
  production-code validation.
- `ch.py`: discrete/continuous CH sectors and full K5 tensor contraction.

## Matter backreaction on hinges (2606.0077)

- `curvature.py`: Regge deficits, spin lifts, obstruction, hinge-link Dirac, and
  parity-odd plane pairing.
- `backreaction.py`: disconnected factorization, shared-hinge determinant
  interaction, and coupled finite effective action.

## Orientation continuation

- `orientation.py`, `branches.py`, and `null_controls.py`: physical boundary
  antipode, all four simplex branches, and the Haar-coordinate inversion null.
- `benchmark.py` and `ch.py`: independent coefficient paths and external full-CH
  archives needed before interpreting a nonzero orientation signal.
- `sl2cfoam.py`: closes the analogous spacelike-EPRL low-spin validation gate;
  it does not substitute for mixed-causal full-CH coefficients.

# Derived timelike-node intertwiner channels

The paired direct/crossed channels of `TimelikeIntertwinerBasis` were
previously supplied by explicit construction. `ch_node_derivation.py` derives
them from the group structure of the shared timelike tetrahedron's `SU(1,1)`
stabilizer inside `SL(2,C)`, along two independent paths, and quantifies why a
third natural path fails in a finite section.

## What is derived

For the equal-`k` paired-discrete node with sheet order `(D+, D-, D+, D-)`:

1. **Compact direction, exact.** The average of `exp(-i theta K0_total)` over
   one period is the projector onto the weight-zero subspace. All total
   weights are integers, so the projector is an exact index selection
   (`weight_zero_section`), independently validated against explicit
   quadrature.
2. **Algebraic path.** The joint kernel of the retained total `K1` and `K2`
   actions inside the weight-zero subspace (`derive_channels_algebraic`).
   Because `K2 = -i[K0, K1]`, this kernel is the complete invariant space. At
   `k = 3/2` it has dimension exactly two and matches the supplied channel
   span at machine precision, with an order-one singular-value gap.
3. **Group-integral path.** The symmetric Cesaro average of the boost flow
   over the regulated KAK slice `|t| <= S`, sandwiched between exact
   weight-zero projections (`derive_channels_group_average`). The operator is
   Hermitian; its eigenvalue-one eigenspace is exactly the invariant space
   (supplied channels are exact fixed points at every `S`), and the spectral
   gap to the complement, the quadrature refinement residual, and `S` are the
   explicit regulators.

The derived channels can be packaged as a gluing-compatible basis
(`derived_intertwiner_basis`). Because the two-vertex contraction is exactly
basis independent, a covariant boundary source glued in the derived basis
reproduces the supplied-basis amplitude exactly; this is tested. A non-unit
per-channel source weighting is anchored to the supplied channel labels and
deliberately breaks that equality.

## The deliberate negative control

The Cartan decomposition of `SU(1,1)` carries the Haar density `sinh(t)` on
the boost parameter used here (the defining-representation boost has singular
values `exp(+-t/2)`). That density concentrates the average on the shell
`t ~ S`. In an infinite-dimensional unitary representation, Howe-Moore decay
of matrix coefficients makes the shell contribution vanish; in every finite
unitary section the boost flow is almost periodic instead, so the sinh-weighted
average cannot converge. `cartan_weighted_diagnostic` measures this: the
operator keeps changing at order one as `S` grows and the complement
suppression saturates well above zero. The Cesaro average avoids the
obstruction because its uniform weight implements a mean-ergodic projection.

## Scope boundary

This derivation covers the shared-node intertwiner structure used by the
two-vertex gluing pipeline. It does not derive the per-vertex K5 CH node
tensors: the transverse `SL(2,C)` boost directions on `SU(1,1)` sections and
generic four-label recoupling remain supplied finite tensors, and the
corresponding research gate remains open in `RESEARCH_STATUS.md`.

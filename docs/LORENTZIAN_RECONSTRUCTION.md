# Lorentzian two-simplex reconstruction

## Scope and status

This module implements classical Lorentzian Regge length geometry on the fixed
two-vertex carrier. It is a Tier A finite-algebra result: given consistent signed
squared edge lengths, reconstruction and shape matching are exact up to numerical
linear-algebra tolerance. It does not derive the lengths from a CH or EPRL
stationary point and is not a continuum claim.

The spacetime signature is `(+---)`. For each labelled edge,

```text
s_ab = (x_b - x_a)^T eta (x_b - x_a).
```

Positive, negative, and zero values are respectively timelike, spacelike, and
null squared edge lengths. No absolute-value conversion is made.

## One four-simplex

For labels `(v0,v1,v2,v3,v4)`, the ten edge squares determine the Gram matrix of
the four edges based at `v0`:

```text
G_ij = (s_0i + s_0j - s_ij) / 2.
```

The data define a nondegenerate Lorentzian four-simplex exactly when `G` is
nonsingular with inertia `(1,3,0)`. Spectral factorization constructs an edge
matrix `E` satisfying

```text
G = E eta E^T.
```

Translation and Lorentz freedom are gauge. The `orientation=+1/-1` argument
selects the remaining parity branch. By default, reconstruction also rejects
null triangles and null tetrahedral facets; this is the package's meaning of a
generic boundary.

## The shared timelike tetrahedron

The canonical carrier has left simplex `(0,1,2,3,4)`, right simplex
`(1,2,3,4,5)`, and shared tetrahedron `(1,2,3,4)`. A timelike tetrahedron has
induced inertia `(1,2,0)` and a spacelike unit normal in the package signature.

Each of its four triangles has a two-dimensional intrinsic Gram matrix with
three independent components. The implementation checks all four labelled
triangle metrics, exposing twelve component constraints. Because triangles
overlap, these reduce to equality of the six unique shared squared edge lengths.
Both views are retained in `SharedTetrahedronShapeMatchingResult`. A failed
condition raises `ShapeMatchingError`; a mismatched pair cannot enter the
reconstructed research stack.

After shape matching, the right coordinate frame is mapped onto the left by the
unique labelled shared-facet isometry plus a choice of normal sign. The selected
sign places the two apexes on opposite sides of the common facet. The returned
alignment records

- `Lambda^T eta Lambda - eta` residual;
- common-vertex coordinate residual;
- transported shared-triangle bivector residual;
- determinant and time-orientation component;
- signed apex locations and the opposite-side predicate.

This alignment is a coordinate gluing operation. It must not be identified with
the boundary antipode, a reconstructed four-simplex branch, or a causal
orientation observable.

## API

```python
from timelike_foam import (
    SimplicialTwoVertexComplex,
    calculate_research_stack,
    edge_squared_data,
)

carrier = SimplicialTwoVertexComplex()

# left_coordinates and right_coordinates have shapes (5,4) in their respective
# carrier label orders. Independent edge data may also come from another solver.
left_edges = edge_squared_data(carrier.left_simplex, left_coordinates)
right_edges = edge_squared_data(carrier.right_simplex, right_coordinates)

geometry = carrier.reconstruct_geometry(left_edges, right_edges)
result = calculate_research_stack(geometry=geometry)

assert geometry.shape_matching.matches
assert len(geometry.shape_matching.triangles) == 4
assert geometry.shape_matching.independent_edge_constraints == 6
assert geometry.alignment.opposite_sides
```

`reference_two_vertex_geometry()` supplies an asymmetric, generic regression
geometry used by the integrated CLI. It is only a test fixture; the public
reconstruction accepts arbitrary valid signed-length data.

## Invariant validation

The test suite verifies:

1. Lorentzian Gram inertia `(1,3,0)` and nonzero four-volume on both sides;
2. reconstruction of all ten signed edge squares per simplex;
3. non-null triangle and tetrahedral Gram determinants;
4. all four shared triangle metrics and six independent shared edges;
5. rejection when one shared edge spoils the two incident triangles;
6. a spacelike common normal, Lorentz metric preservation, coincident shared
   coordinates, and opposite apex sides after alignment;
7. rejection of non-Lorentzian Gram signatures;
8. oriented facet 3-blades `V_a`, exact flat-face FTGC identities `sum_a V_a = 0`
   and `sum_a (x_a + t) ^ V_a = 4 W` (including on null-facet simplices),
   strictly validated normalized even `Cl(1,3)` spin-versor transport
   (`apply_lorentz_versor`), scale-invariant triangle causal classification, and
   full five-facet extraction into `SpacetimeTetrahedron`
   (`to_spacetime_tetrahedra`) with explicit parent incidence signs
   `facet_incidence_signs = (+1, -1, +1, -1, +1)` verifying `partial^2 = 0`
   (`boundary_of_boundary_cancellation_residual`).

## Dihedral wedge classification and three-geometry generalization

`LorentzianSimplex.dihedral_angle` classifies every hinge pair using both the
facet normal squares and the scale-invariant causal character of the shared
triangle:

- two spacelike facets (`n^2 = +1`, spacelike hinge) and two timelike facets
  (`n^2 = -1`) sharing a **spacelike** hinge both yield `kind="hyperbolic"`,
  `value = arccosh(|g|)`, explicit `wedge_sign in {-1, +1}`, and
  `signed_schlafli_value = wedge_sign * value`;
- two timelike facets sharing a **timelike** hinge yield `kind="elliptic"`,
  exterior normal angle `value = arccos(-g)`, and `signed_schlafli_value = value`;
- mixed spacelike/timelike facets yield `kind="mixed"`, `value = arcsinh(g)`;
- pairs involving a null facet return `kind="null"` (`value = nan`) without
  raising, while `facet_normal(..., allow_null=True)` returns the normalized
  null generator (default `allow_null=False` preserves the `ValueError` guard).

For the unified three-geometry 4-simplex (`kappa > 0` Euclidean, `kappa = 0`
Carroll-type degenerate null, `kappa < 0` Lorentzian), exact analytic 4D
Schlafli identity, Wick duality, `O(c^-2)` contraction, global 10-triangle
five-facet coherent intertwiner assembly, 4D `CW(E, B)` algebras, and `K_5`
matter probes, see `docs/SPACETIME_FOUR_SIMPLEX.md`.


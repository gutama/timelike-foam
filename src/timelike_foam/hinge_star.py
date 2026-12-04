"""A closed timelike hinge: ``n`` Lorentzian four-simplices around one triangle.

The two-vertex carrier glues two simplices across one timelike tetrahedron.
Every triangle of that pair lies on its boundary, so the pair is internally
flat and any curvature source has to be supplied. The hinge star closes the
cycle. The simplices

    sigma_i = (0, 1, 2, a_i, a_{i+1}),   i = 0, ..., n-1 (indices mod n),

share the timelike tetrahedra ``tau_i = (0, 1, 2, a_{i+1})``. Each adjacent
pair is an instance of the two-vertex carrier. The triangle ``(0, 1, 2)`` is
then interior, and the complex is a four-ball with Euler characteristic 1.

From the signed squared edge lengths alone this module derives:

- each simplex in its own Minkowski frame;
- the interior dihedral angles at the hinge and the deficit
  ``epsilon = 2 pi - sum theta_i``;
- the Poincare holonomy of the developed cycle and its Dirac-spinor lift.

The holonomy fixes the hinge pointwise and rotates its orthogonal plane by
``epsilon``.

The focusing operator then lives on the dual ring. Its sites are the
simplices and its links are the shared tetrahedra. The dual ring is the
canonical carrier for transport around the hinge: a primal vertex on the hinge
has no unambiguous frame. The source is ``k = kappa A epsilon / n`` per site,
and the fiber metric comes from an observer in the hinge plane, which the
holonomy preserves. Admissibility and the Morse index are then outputs of the
edge data, with a closed form to check them against.

Evidence: the geometry is exact finite algebra (Tier A). The matter
placement on the dual ring and the curvature-to-source map are model choices
(Tier C).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy.linalg import expm
from scipy.optimize import brentq

from .conventions import EvidenceTier, FaceCausalType
from .curvature import (
    ReggeHinge,
    dirac_fiber_metric,
    lorentzian_gamma_matrices,
    spin_plane_generator,
)
from .focusing import (
    FocusingResult,
    covariant_laplacian,
    focusing_analysis,
    vertex_potential,
)
from .lorentz import MINKOWSKI_METRIC
from .matter_graph import covariant_loop_dirac
from .reconstruction import (
    Edge,
    LorentzianSimplex,
    SharedTetrahedronAlignment,
    SimplexReconstructionResult,
    _align_right_simplex,
    compare_shared_tetrahedron_shape,
    edge_squared_data,
    reconstruct_lorentzian_simplex,
)

HINGE = (0, 1, 2)


def _dot(left: np.ndarray, right: np.ndarray) -> float:
    return float(left @ MINKOWSKI_METRIC @ right)


def _canonical(labels: Sequence[int]) -> tuple[int, ...]:
    return tuple(sorted(labels))


@dataclass(frozen=True)
class HingeStarComplex:
    """``n >= 3`` four-simplices sharing the interior triangle ``(0, 1, 2)``."""

    apex_count: int = 3

    def __post_init__(self) -> None:
        if self.apex_count < 3:
            raise ValueError("a closed hinge needs at least three simplices")

    @property
    def hinge(self) -> tuple[int, int, int]:
        return HINGE

    @property
    def apexes(self) -> tuple[int, ...]:
        return tuple(range(3, 3 + self.apex_count))

    def apex(self, index: int) -> int:
        return 3 + index % self.apex_count

    @property
    def vertices(self) -> tuple[int, ...]:
        return (*HINGE, *self.apexes)

    @property
    def simplices(self) -> tuple[tuple[int, int, int, int, int], ...]:
        """Ordered ``(0, 1, 2, a_i, a_{i+1})``; the ordering is coherent."""

        return tuple(
            (*HINGE, self.apex(index), self.apex(index + 1)) for index in range(self.apex_count)
        )

    @property
    def shared_tetrahedra(self) -> tuple[tuple[int, int, int, int], ...]:
        """``tau_i = (0, 1, 2, a_{i+1})``, shared by ``sigma_i`` and ``sigma_{i+1}``."""

        return tuple((*HINGE, self.apex(index + 1)) for index in range(self.apex_count))

    def _faces(self, size: int) -> tuple[tuple[int, ...], ...]:
        faces = {_canonical(face) for simplex in self.simplices for face in combinations(simplex, size)}
        return tuple(sorted(faces))

    @property
    def edges(self) -> tuple[tuple[int, int], ...]:
        return self._faces(2)  # type: ignore[return-value]

    @property
    def triangles(self) -> tuple[tuple[int, int, int], ...]:
        return self._faces(3)  # type: ignore[return-value]

    @property
    def tetrahedra(self) -> tuple[tuple[int, int, int, int], ...]:
        return self._faces(4)  # type: ignore[return-value]

    @property
    def boundary_tetrahedra(self) -> tuple[tuple[int, int, int, int], ...]:
        shared = {_canonical(tetrahedron) for tetrahedron in self.shared_tetrahedra}
        return tuple(tetrahedron for tetrahedron in self.tetrahedra if tetrahedron not in shared)

    @property
    def interior_triangles(self) -> tuple[tuple[int, int, int], ...]:
        """Triangles whose link is a closed cycle of simplices: only the hinge."""

        shared = {_canonical(tetrahedron) for tetrahedron in self.shared_tetrahedra}
        return tuple(
            triangle
            for triangle in self.triangles
            if all(
                tetrahedron in shared
                for tetrahedron in self.tetrahedra
                if set(triangle) <= set(tetrahedron)
            )
        )

    @property
    def euler_characteristic(self) -> int:
        counts = (
            len(self.vertices),
            len(self.edges),
            len(self.triangles),
            len(self.tetrahedra),
            len(self.simplices),
        )
        return sum((-1) ** index * count for index, count in enumerate(counts))

    @property
    def first_betti_number(self) -> int:
        """Cycle rank of the primal 1-skeleton, ``E - V + 1``."""

        return len(self.edges) - len(self.vertices) + 1


# ---------------------------------------------------------------------------
# Edge data fixture: a cone with a wedge of angle ``deficit`` removed
# ---------------------------------------------------------------------------

REFERENCE_HINGE_POINTS: Mapping[int, tuple[float, float, float, float]] = {
    0: (0.0, 0.0, 0.0, 0.0),
    1: (0.6, 0.15, 0.0, 0.0),
    2: (0.2, 1.0, 0.0, 0.0),
}
"""A timelike hinge triangle in the ``(t, x)`` plane; its normal plane is ``(y, z)``."""


def _reference_apex(index: int) -> tuple[float, float, float]:
    return (
        0.25 * np.sin(2.1 * index + 0.3),
        0.45 + 0.2 * np.cos(1.3 * index + 0.5),
        1.0 + 0.12 * np.sin(0.9 * index + 1.1),
    )


def conical_hinge_star_edges(
    complex_data: HingeStarComplex,
    deficit: float,
) -> tuple[dict[Edge, float], ...]:
    """Signed squared edge lengths of each simplex for a target deficit.

    Apex ``a_i`` sits at azimuth ``i (2 pi - deficit)/n`` in the plane normal
    to the hinge, at a generic ``(t, x, r)``. Each simplex is embedded on its
    own, so shared tetrahedra agree while the cycle fails to close by the
    deficit. This is only a convenient source of consistent edge data:
    ``reconstruct_hinge_star`` sees nothing but the returned numbers.
    """

    count = complex_data.apex_count
    span = 2.0 * np.pi - deficit
    if not 0.0 < span / count < np.pi:
        raise ValueError("each interior dihedral angle must lie strictly between 0 and pi")
    points = {label: np.asarray(point, dtype=float) for label, point in REFERENCE_HINGE_POINTS.items()}

    def apex_point(position: int) -> np.ndarray:
        time, space, radius = _reference_apex(position % count)
        azimuth = position * span / count
        return np.array([time, space, radius * np.cos(azimuth), radius * np.sin(azimuth)])

    data = []
    for index, labels in enumerate(complex_data.simplices):
        coordinates = np.vstack(
            [points[0], points[1], points[2], apex_point(index), apex_point(index + 1)]
        )
        data.append(edge_squared_data(labels, coordinates))
    return tuple(data)


# ---------------------------------------------------------------------------
# Reconstruction, deficit and holonomy
# ---------------------------------------------------------------------------


def _hinge_projector(simplex: LorentzianSimplex) -> tuple[np.ndarray, np.ndarray]:
    origin = simplex.point(HINGE[0])
    spanning = np.vstack([simplex.point(label) - origin for label in HINGE[1:]])
    gram = spanning @ MINKOWSKI_METRIC @ spanning.T
    inverse = np.linalg.inv(gram)

    def project(vector: np.ndarray) -> np.ndarray:
        coefficients = inverse @ (spanning @ MINKOWSKI_METRIC @ vector)
        return vector - coefficients @ spanning

    return origin, np.vstack([project(np.eye(4)[axis]) for axis in range(4)]).T


def _normal_component(simplex: LorentzianSimplex, label: int) -> np.ndarray:
    origin, projector = _hinge_projector(simplex)
    return projector @ (simplex.point(label) - origin)


def _spacelike_unit(vector: np.ndarray) -> np.ndarray:
    square = _dot(vector, vector)
    if square >= 0.0:
        raise ValueError("expected a spacelike vector normal to a timelike hinge")
    return vector / np.sqrt(-square)


def interior_hinge_angle(simplex: LorentzianSimplex, first_apex: int, second_apex: int) -> float:
    """Interior dihedral angle at the hinge between ``(hinge, a)`` and ``(hinge, b)``.

    It is the angle between the two apex directions in the spacelike plane
    normal to a timelike hinge. ``LorentzianSimplex.dihedral_angle`` returns
    the angle between outward facet normals, which is ``pi`` minus this value.
    """

    first = _spacelike_unit(_normal_component(simplex, first_apex))
    second = _spacelike_unit(_normal_component(simplex, second_apex))
    cosine = -_dot(first, second)
    return float(np.arccos(np.clip(cosine, -1.0, 1.0)))


def spinor_vector_action(spinor: np.ndarray) -> np.ndarray:
    """Vector matrix ``Lambda`` with ``S v-slash S^{-1} = (Lambda v)-slash``."""

    gamma = lorentzian_gamma_matrices()
    inverse = np.linalg.inv(spinor)
    action = np.zeros((4, 4))
    for column in range(4):
        moved = spinor @ gamma[column] @ inverse
        for row in range(4):
            action[row, column] = np.trace(gamma[row] @ moved).real / (4.0 * MINKOWSKI_METRIC[row, row])
    return action


@dataclass(frozen=True)
class HingeStarGeometry:
    complex: HingeStarComplex
    simplices: tuple[SimplexReconstructionResult, ...]
    developed: tuple[LorentzianSimplex, ...]
    alignments: tuple[SharedTetrahedronAlignment, ...]
    interior_angles: tuple[float, ...]
    hinge_area: float
    deficit: float
    holonomy: np.ndarray
    holonomy_translation: np.ndarray
    holonomy_angle: float
    normal_frame: tuple[np.ndarray, np.ndarray]
    observer: np.ndarray
    spin_holonomy: np.ndarray
    hinge_fixed_residual: float
    shape_matching_residual: float
    spin_lift_residual: float
    evidence: EvidenceTier = EvidenceTier.EXACT

    @property
    def regge_hinge(self) -> ReggeHinge:
        return ReggeHinge(
            label=self.complex.hinge,
            area=self.hinge_area,
            dihedral_angles=self.interior_angles,
            kind="elliptic",
        )


def reconstruct_hinge_star(
    complex_data: HingeStarComplex,
    simplex_edge_squares: Sequence[Mapping[Edge, float]],
    *,
    orientation: int = 1,
    tolerance: float = 1e-9,
) -> HingeStarGeometry:
    """Reconstruct every simplex, derive the deficit, and close the cycle.

    Each simplex is rebuilt from its ten signed edge squares. Shared
    tetrahedra must match in shape. ``sigma_1, ..., sigma_{n-1}`` are then
    developed into the frame of ``sigma_0`` across ``tau_0, ..., tau_{n-2}``.
    Aligning ``sigma_0`` itself across ``tau_{n-1}`` gives the holonomy
    ``(Lambda, b)``. It must fix the hinge, and its rotation angle in the
    oriented normal plane must equal minus the deficit derived from the angles.
    """

    simplices_labels = complex_data.simplices
    if len(simplex_edge_squares) != len(simplices_labels):
        raise ValueError("one edge-square map is required per simplex")
    reconstructed = tuple(
        reconstruct_lorentzian_simplex(labels, data, orientation=orientation, tolerance=tolerance)
        for labels, data in zip(simplices_labels, simplex_edge_squares, strict=True)
    )
    first = reconstructed[0].simplex
    hinge_triangle = first.triangle(complex_data.hinge)
    if hinge_triangle.causal_type is not FaceCausalType.TIMELIKE:
        raise ValueError("only timelike (elliptic) hinges are supported")

    count = complex_data.apex_count
    shared = complex_data.shared_tetrahedra
    shape_residual = 0.0
    for index in range(count):
        matching = compare_shared_tetrahedron_shape(
            reconstructed[index].simplex,
            reconstructed[(index + 1) % count].simplex,
            shared[index],
            tolerance=tolerance,
            relative_tolerance=tolerance,
        )
        matching.require_match()
        shape_residual = max(shape_residual, matching.max_residual)

    interior_angles = tuple(
        interior_hinge_angle(result.simplex, labels[3], labels[4])
        for result, labels in zip(reconstructed, simplices_labels, strict=True)
    )
    deficit = float(2.0 * np.pi - sum(interior_angles))

    developed = [first]
    alignments = []
    for index in range(1, count):
        aligned, alignment = _align_right_simplex(
            developed[-1], reconstructed[index].simplex, shared[index - 1], opposite_sides=True  # type: ignore[arg-type]
        )
        developed.append(aligned)
        alignments.append(alignment)
    _, closing = _align_right_simplex(
        developed[-1], first, shared[-1], opposite_sides=True  # type: ignore[arg-type]
    )
    alignments.append(closing)
    holonomy = closing.lorentz_matrix
    translation = closing.translation
    hinge_residual = max(
        float(np.linalg.norm(holonomy @ first.point(label) + translation - first.point(label)))
        for label in complex_data.hinge
    )

    first_normal = _spacelike_unit(_normal_component(first, complex_data.apex(0)))
    second_raw = _normal_component(first, complex_data.apex(1))
    second_raw = second_raw + _dot(second_raw, first_normal) * first_normal
    second_normal = _spacelike_unit(second_raw)
    image = holonomy @ first_normal
    angle = float(np.arctan2(-_dot(second_normal, image), -_dot(first_normal, image)))

    observer = _hinge_observer(first)

    # The spin lift continuous from the flat star (S = I at zero deficit) is
    # the rotation by the derived deficit in the oriented normal plane. The
    # sign of the generator is fixed by matching the vector holonomy.
    generator = spin_plane_generator(first_normal.tolist(), second_normal.tolist())
    candidates = [expm(sign * deficit * generator) for sign in (1.0, -1.0)]
    residuals = [float(np.linalg.norm(spinor_vector_action(c) - holonomy)) for c in candidates]
    best = int(np.argmin(residuals))
    spinor, lift_residual = candidates[best], residuals[best]
    return HingeStarGeometry(
        complex=complex_data,
        simplices=reconstructed,
        developed=tuple(developed),
        alignments=tuple(alignments),
        interior_angles=interior_angles,
        hinge_area=hinge_triangle.area,
        deficit=deficit,
        holonomy=holonomy,
        holonomy_translation=translation,
        holonomy_angle=angle,
        normal_frame=(first_normal, second_normal),
        observer=observer,
        spin_holonomy=spinor,
        hinge_fixed_residual=hinge_residual,
        shape_matching_residual=float(shape_residual),
        spin_lift_residual=lift_residual,
    )


def _hinge_observer(simplex: LorentzianSimplex) -> np.ndarray:
    """Unit future-timelike vector in the plane of a timelike hinge."""

    origin = simplex.point(HINGE[0])
    spanning = np.vstack([simplex.point(label) - origin for label in HINGE[1:]])
    gram = spanning @ MINKOWSKI_METRIC @ spanning.T
    values, vectors = np.linalg.eigh(gram)
    observer = vectors[:, int(np.argmax(values))] @ spanning
    observer = observer / np.sqrt(_dot(observer, observer))
    return -observer if observer[0] < 0.0 else observer


# ---------------------------------------------------------------------------
# Focusing operator on the dual ring
# ---------------------------------------------------------------------------


def twisted_ring_spectrum(sites: int, mass: float, twist: float) -> np.ndarray:
    """``m^2 + 2 - 2 cos((2 pi j + twist)/n)``, ``j = 0, ..., n-1``, ascending."""

    modes = np.arange(sites)
    return np.sort(mass**2 + 2.0 - 2.0 * np.cos((2.0 * np.pi * modes + twist) / sites))


def hinge_focusing_margin(
    deficit: float | np.ndarray,
    *,
    sites: int,
    mass: float,
    coupling: float,
    area: float,
) -> float | np.ndarray:
    """Lowest twisted-ring eigenvalue minus the site source.

    The spin phase is ``epsilon/2`` modulo ``2 pi``. With its principal
    representative ``phi`` in ``[-pi, pi]``, the actual lowest mode is
    ``m^2 + 4 sin^2(phi/(2n)) - kappa A epsilon / n``. The source uses
    the unwrapped deficit. For ``|epsilon| <= 2 pi`` this reduces to the
    familiar ``sin^2(epsilon/(4n))`` formula.
    """

    deficit = np.asarray(deficit, dtype=float)
    phase = 0.5 * deficit
    phase = np.where(np.abs(phase) <= np.pi, phase, (phase + np.pi) % (2.0 * np.pi) - np.pi)
    value = mass**2 + 4.0 * np.sin(phase / (2.0 * sites)) ** 2 - coupling * area * deficit / sites
    return float(value) if value.ndim == 0 else value


def hinge_admissibility_windows(
    *,
    sites: int,
    mass: float,
    coupling: float,
    area: float,
    upper: float = 2.0 * np.pi,
    samples: int = 8001,
) -> tuple[tuple[float, float], ...]:
    """Deficit intervals in ``(0, upper)`` where the focusing operator is not admissible.

    Crossings of ``hinge_focusing_margin`` are bracketed on a grid and refined
    with Brent's method. An interval that starts at ``0`` or ends at ``upper``
    is open at that end.
    """

    def margin(value: float) -> float:
        return float(
            hinge_focusing_margin(value, sites=sites, mass=mass, coupling=coupling, area=area)
        )

    grid = np.linspace(0.0, upper, samples)[1:]
    values = np.array([margin(value) for value in grid])
    negative = values < 0.0
    edges: list[float] = []
    for index in np.flatnonzero(negative[1:] != negative[:-1]):
        edges.append(float(brentq(margin, grid[index], grid[index + 1], xtol=1e-14)))
    if negative[0]:
        edges.insert(0, 0.0)
    if negative[-1]:
        edges.append(upper)
    return tuple((edges[i], edges[i + 1]) for i in range(0, len(edges), 2))


def critical_hinge_deficit(*, sites: int, mass: float, coupling: float, area: float) -> float:
    """First positive deficit at which admissibility is lost (``inf`` if never)."""

    windows = hinge_admissibility_windows(sites=sites, mass=mass, coupling=coupling, area=area)
    return windows[0][0] if windows else float("inf")


@dataclass(frozen=True)
class HingeStarFocusing:
    geometry: HingeStarGeometry
    links: tuple[np.ndarray, ...]
    fiber_metric: np.ndarray
    site_curvature: float
    focusing: FocusingResult
    fermion_determinant: complex
    ring_spectrum: np.ndarray
    predicted_morse_index: int
    evidence: EvidenceTier = EvidenceTier.MODEL


def hinge_star_focusing(
    geometry: HingeStarGeometry,
    *,
    coupling: float = 1.0,
    mass: float = 0.3,
    tolerance: float = 1e-10,
) -> HingeStarFocusing:
    """Focusing operator ``F = Delta - K`` on the dual ring of a closed hinge.

    Sites are the simplices in developed gauge. Links are the identity except
    the closing link, which carries the derived spin holonomy. The fiber
    metric is ``dirac_fiber_metric`` of the hinge observer, which the
    holonomy preserves. Each site receives ``kappa A epsilon / n``.
    """

    sites = geometry.complex.apex_count
    links = [np.eye(4, dtype=complex) for _ in range(sites)]
    links[-1] = geometry.spin_holonomy
    vertices = tuple(range(sites))
    edges = tuple((index, (index + 1) % sites) for index in vertices)
    metric = dirac_fiber_metric(geometry.observer.tolist())
    laplacian = covariant_laplacian(vertices, edges, links, mass, fiber_metrics=[metric] * sites)
    site_curvature = coupling * geometry.hinge_area * geometry.deficit / sites
    result = focusing_analysis(
        laplacian, vertex_potential([metric] * sites, [site_curvature] * sites), tolerance=tolerance
    )
    spectrum = twisted_ring_spectrum(sites, mass, 0.5 * geometry.deficit)
    predicted = 4 * int(np.sum(spectrum < site_curvature - tolerance))
    fermion = complex(np.linalg.det(covariant_loop_dirac(links, mass)))
    return HingeStarFocusing(
        geometry=geometry,
        links=tuple(links),
        fiber_metric=metric,
        site_curvature=float(site_curvature),
        focusing=result,
        fermion_determinant=fermion,
        ring_spectrum=spectrum,
        predicted_morse_index=predicted,
    )

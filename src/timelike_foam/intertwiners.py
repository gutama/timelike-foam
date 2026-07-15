"""Finite timelike-tetrahedron intertwiner spaces and their dual metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .conventions import CHSeries, EvidenceTier
from .geometry import SharedTimelikeTetrahedron
from .representations import discrete_series_generators


@dataclass(frozen=True)
class TimelikeIntertwinerBasis:
    """Non-orthogonal paired basis for (+,-,+,-) discrete-series faces.

    Columns of ``vectors`` are ambient four-face tensors. The inverse Gram
    matrix, not a Euclidean dot product on channel labels, implements the
    resolution of identity on their span.
    """

    vectors: np.ndarray
    gram: np.ndarray
    gram_inverse: np.ndarray
    channel_names: tuple[str, ...]
    series_order: tuple[CHSeries, CHSeries, CHSeries, CHSeries]
    cutoff: int
    k: float
    evidence: EvidenceTier = EvidenceTier.TRUNCATED

    @property
    def dimension(self) -> int:
        return self.vectors.shape[1]

    @property
    def ambient_dimension(self) -> int:
        return self.vectors.shape[0]

    @property
    def cutoff_volume_factor(self) -> float:
        """Minimal volume renormalization for two distributional pair singlets.

        Each normalized finite pair contributes one factor ``cutoff**(-1/2)``
        to a vertex coefficient. A two-vertex contraction with two pairs thus
        carries the leading ``cutoff**(-2)`` suppression. The raw amplitude is
        always retained; this factor only defines an explicit diagnostic
        renormalization convention.
        """

        return float(self.cutoff**2)

    @classmethod
    def paired_discrete_series(
        cls,
        tetrahedron: SharedTimelikeTetrahedron,
        cutoff: int,
    ) -> "TimelikeIntertwinerBasis":
        tetrahedron.validate_paired_discrete_backend()
        k = tetrahedron.faces[0].k
        n = cutoff
        if n < 2:
            raise ValueError("cutoff must be at least 2 to resolve both pairings")

        series_order = tuple(face.series for face in tetrahedron.faces)
        plus_axes = tuple(
            i for i, series in enumerate(series_order) if series is CHSeries.DISCRETE_PLUS
        )
        minus_axes = tuple(
            i for i, series in enumerate(series_order) if series is CHSeries.DISCRETE_MINUS
        )
        if len(plus_axes) != 2 or len(minus_axes) != 2:
            raise NotImplementedError("paired basis requires two D+ and two D- faces")

        direct = np.zeros((n, n, n, n), dtype=complex)
        crossed = np.zeros_like(direct)
        normalization = 1.0 / n
        for p in range(n):
            for q in range(n):
                index = [0, 0, 0, 0]
                index[plus_axes[0]] = p
                index[minus_axes[0]] = p
                index[plus_axes[1]] = q
                index[minus_axes[1]] = q
                direct[tuple(index)] = normalization

                index = [0, 0, 0, 0]
                index[plus_axes[0]] = p
                index[minus_axes[1]] = p
                index[plus_axes[1]] = q
                index[minus_axes[0]] = q
                crossed[tuple(index)] = normalization
        vectors = np.column_stack((direct.reshape(-1), crossed.reshape(-1)))
        gram = vectors.conj().T @ vectors
        if np.linalg.matrix_rank(gram) != 2:
            raise np.linalg.LinAlgError("paired intertwiner Gram matrix is singular")
        return cls(
            vectors=vectors,
            gram=gram,
            gram_inverse=np.linalg.inv(gram),
            channel_names=(
                f"({plus_axes[0]}{minus_axes[0]})({plus_axes[1]}{minus_axes[1]})",
                f"({plus_axes[0]}{minus_axes[1]})({plus_axes[1]}{minus_axes[0]})",
            ),
            series_order=series_order,  # type: ignore[arg-type]
            cutoff=cutoff,
            k=k,
        )

    def covariant_coefficients(self, ambient_state: np.ndarray) -> np.ndarray:
        state = np.asarray(ambient_state, dtype=complex)
        if state.shape != (self.ambient_dimension,):
            raise ValueError(
                f"ambient state must have shape ({self.ambient_dimension},)"
            )
        return self.vectors.conj().T @ state

    def project(self, ambient_state: np.ndarray) -> np.ndarray:
        coeff = self.covariant_coefficients(ambient_state)
        return self.vectors @ (self.gram_inverse @ coeff)

    def projector(self) -> np.ndarray:
        return self.vectors @ self.gram_inverse @ self.vectors.conj().T

    def invariance_residuals(self) -> dict[str, float]:
        """Residual of total SU(1,1) generators on each channel.

        D- is the finite contragredient of D+, so paired tensors are invariant
        exactly even though the truncated representations have a top-state
        algebra defect.
        """

        plus = discrete_series_generators(
            self.k, self.cutoff, CHSeries.DISCRETE_PLUS
        )
        minus = discrete_series_generators(
            self.k, self.cutoff, CHSeries.DISCRETE_MINUS
        )
        reps = tuple(
            plus if series is CHSeries.DISCRETE_PLUS else minus
            for series in self.series_order
        )
        results: dict[str, float] = {}

        def act_on_axis(
            generator: np.ndarray, tensor: np.ndarray, axis: int
        ) -> np.ndarray:
            acted = np.tensordot(generator, tensor, axes=([1], [axis]))
            return np.moveaxis(acted, 0, axis)

        for generator_name in ("k0", "k1", "k2"):
            for column, channel in enumerate(self.channel_names):
                tensor = self.vectors[:, column].reshape(
                    (self.cutoff,) * 4
                )
                transformed = np.zeros_like(tensor)
                for axis, rep in enumerate(reps):
                    transformed += act_on_axis(
                        getattr(rep, generator_name), tensor, axis
                    )
                results[f"{generator_name}:{channel}"] = float(
                    np.linalg.norm(transformed)
                )
        return results

    def transformed(self, matrix: np.ndarray) -> "TimelikeIntertwinerBasis":
        """Return an invertible channel-basis transformation for validation."""

        matrix = np.asarray(matrix, dtype=complex)
        if matrix.shape != (self.dimension, self.dimension):
            raise ValueError("basis transformation has the wrong shape")
        if abs(np.linalg.det(matrix)) < 1e-12:
            raise ValueError("basis transformation must be invertible")
        vectors = self.vectors @ matrix
        gram = vectors.conj().T @ vectors
        return TimelikeIntertwinerBasis(
            vectors=vectors,
            gram=gram,
            gram_inverse=np.linalg.inv(gram),
            channel_names=tuple(f"mixed-{i}" for i in range(self.dimension)),
            series_order=self.series_order,
            cutoff=self.cutoff,
            k=self.k,
        )

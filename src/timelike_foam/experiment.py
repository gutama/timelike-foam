"""Reference two-vertex calculation and cutoff scan."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from pathlib import Path

from .complex import TwoVertexComplex
from .conventions import BoundaryRole, OrientationData
from .geometry import SharedTimelikeTetrahedron
from .gluing import glue_two_vertices
from .intertwiners import TimelikeIntertwinerBasis
from .vertex import CoherentCHVertexSource


@dataclass(frozen=True)
class CutoffRecord:
    cutoff: int
    real: float
    imag: float
    absolute: float
    renormalized_real: float
    renormalized_imag: float
    renormalized_absolute: float
    normalized_overlap: float
    max_left_tail_probability: float
    max_right_tail_probability: float
    gram_condition_number: float


@dataclass(frozen=True)
class CutoffExtrapolation:
    real: float
    imag: float
    absolute: float
    systematic_difference: float
    points_used: int
    model: str = "quadratic in inverse cutoff"


def reference_orientations() -> tuple[OrientationData, OrientationData]:
    left = OrientationData(
        boundary_role=BoundaryRole.OUTGOING,
        face_coorientations=(1, -1, 1, -1),
        tetrahedron_handedness=1,
        simplex_branch=1,
        wedge_orientations=(1, 1, 1, 1),
        globally_time_orientable=True,
    )
    return left, left.dual_role()


def reference_sources(mismatch: float = 0.025) -> tuple[CoherentCHVertexSource, CoherentCHVertexSource]:
    left = CoherentCHVertexSource(
        zetas=(0.18 + 0.04j, -0.12 + 0.08j, 0.15 - 0.07j, -0.09 - 0.05j),
        rapidities=(0.18, -0.11, 0.09, -0.15),
        channel_source=(1.0 + 0.0j, 0.82 + 0.13j),
        name="left-reduced-ch-source",
    )
    right = CoherentCHVertexSource(
        zetas=(
            0.18 + mismatch + 0.04j,
            -0.12 + 0.08j,
            0.15 - 0.07j,
            -0.09 - mismatch * 0.5 - 0.05j,
        ),
        rapidities=(0.18, -0.11, 0.09 + mismatch, -0.15),
        channel_source=(1.0 + 0.0j, 0.82 + 0.13j),
        name="right-reduced-ch-source",
    )
    return left, right


def calculate(cutoff: int, mismatch: float = 0.025) -> CutoffRecord:
    import numpy as np

    tetrahedron = SharedTimelikeTetrahedron.paired_discrete(k=1.5, gamma=1.2)
    basis = TimelikeIntertwinerBasis.paired_discrete_series(tetrahedron, cutoff)
    left_orientation, right_orientation = reference_orientations()
    foam = TwoVertexComplex(
        left_vertex="v_left",
        right_vertex="v_right",
        shared_tetrahedron=tetrahedron,
        left_orientation=left_orientation,
        right_orientation=right_orientation,
    )
    left_source, right_source = reference_sources(mismatch)
    left = left_source.evaluate(
        foam.shared_tetrahedron, basis, foam.left_orientation
    )
    right = right_source.evaluate(
        foam.shared_tetrahedron, basis, foam.right_orientation
    )
    result = glue_two_vertices(left, right, basis)
    return CutoffRecord(
        cutoff=cutoff,
        real=float(result.total_amplitude.real),
        imag=float(result.total_amplitude.imag),
        absolute=float(abs(result.total_amplitude)),
        renormalized_real=float(result.renormalized_total_amplitude.real),
        renormalized_imag=float(result.renormalized_total_amplitude.imag),
        renormalized_absolute=float(abs(result.renormalized_total_amplitude)),
        normalized_overlap=result.normalized_overlap,
        max_left_tail_probability=left.diagnostics["max_tail_probability"],
        max_right_tail_probability=right.diagnostics["max_tail_probability"],
        gram_condition_number=float(np.linalg.cond(basis.gram)),
    )


def cutoff_scan(
    cutoffs: tuple[int, ...] = (3, 4, 5, 6, 8, 10),
    mismatch: float = 0.025,
) -> list[CutoffRecord]:
    if any(cutoff < 2 for cutoff in cutoffs):
        raise ValueError("all cutoffs must be at least 2")
    return [calculate(cutoff, mismatch) for cutoff in cutoffs]


def extrapolate_renormalized_amplitude(
    records: list[CutoffRecord],
    points: int = 5,
) -> CutoffExtrapolation:
    """Extrapolate A_ren with linear/quadratic inverse-cutoff fits.

    The difference between the fits is a systematic diagnostic, not a
    statistical confidence interval.
    """

    import numpy as np

    if len(records) < 3:
        raise ValueError("at least three cutoff records are required")
    selected = records[-min(points, len(records)) :]
    x = np.asarray([1.0 / record.cutoff for record in selected])
    y = np.asarray(
        [
            complex(record.renormalized_real, record.renormalized_imag)
            for record in selected
        ]
    )
    quadratic = complex(
        np.polyfit(x, y.real, 2)[-1],
        np.polyfit(x, y.imag, 2)[-1],
    )
    linear = complex(
        np.polyfit(x, y.real, 1)[-1],
        np.polyfit(x, y.imag, 1)[-1],
    )
    return CutoffExtrapolation(
        real=float(quadratic.real),
        imag=float(quadratic.imag),
        absolute=float(abs(quadratic)),
        systematic_difference=float(abs(quadratic - linear)),
        points_used=len(selected),
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Two-vertex gluing through a shared timelike tetrahedron"
    )
    parser.add_argument(
        "--cutoffs",
        nargs="+",
        type=int,
        default=(3, 4, 5, 6, 8, 10),
        help="finite D_k^+/- section dimensions",
    )
    parser.add_argument(
        "--mismatch",
        type=float,
        default=0.025,
        help="right-vertex coherent-boundary deformation",
    )
    parser.add_argument("--json", type=Path, help="optional JSON output path")
    args = parser.parse_args(argv)
    records = cutoff_scan(tuple(args.cutoffs), args.mismatch)
    extrapolation = (
        extrapolate_renormalized_amplitude(records) if len(records) >= 3 else None
    )

    print("Two-vertex timelike-tetrahedron gluing (reduced CH source backend)")
    print(
        "cutoff      Re(A_raw)    Im(A_raw)    |A_raw|    "
        "|A_ren|    overlap    max-tail"
    )
    for record in records:
        tail = max(
            record.max_left_tail_probability,
            record.max_right_tail_probability,
        )
        print(
            f"{record.cutoff:6d}  {record.real:+.7e}  {record.imag:+.7e}  "
            f"{record.absolute:.7e}  {record.renormalized_absolute:.7e}  "
            f"{record.normalized_overlap:.7f}  {tail:.2e}"
        )
    if len(records) >= 2:
        relative = abs(
            records[-1].renormalized_absolute
            - records[-2].renormalized_absolute
        ) / max(
            records[-1].renormalized_absolute, 1e-30
        )
        print(f"last-step relative |A_ren| change: {relative:.3e}")
    if extrapolation is not None:
        value = complex(extrapolation.real, extrapolation.imag)
        print(
            "inverse-cutoff extrapolation: "
            f"A_ren(infinity) = {value.real:+.7e}{value.imag:+.7e}j, "
            f"|A| = {extrapolation.absolute:.7e}, "
            f"linear/quadratic difference = "
            f"{extrapolation.systematic_difference:.2e}"
        )

    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(
            json.dumps(
                {
                    "model": {
                        "shared_tetrahedron": "timelike",
                        "face_sectors": ["D+", "D-", "D+", "D-"],
                        "k": 1.5,
                        "gamma": 1.2,
                        "mismatch": args.mismatch,
                        "vertex_backend": "reduced-ch-coherent-source",
                    },
                    "records": [asdict(record) for record in records],
                    "extrapolation": (
                        asdict(extrapolation) if extrapolation is not None else None
                    ),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

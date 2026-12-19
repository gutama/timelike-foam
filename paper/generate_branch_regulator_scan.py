"""Generate the CH regulator-removal ledger for branch selection.

Four settings are scanned: k-independent (``fixed``) and area-scaled channel
actions, each with face-weight power ``p=1`` and ``p=0``. The ledger is the
evidence behind the draft note ``paper/notes/branch_regulator_removal.md``; it
does not change any claim of the orientation-transport manuscript.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from timelike_foam.branch_regulator_scan import (
    ActionScaling,
    BranchScanSettings,
    scan_branch_regulator_removal,
)

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "data" / "branch_regulator_scan.json"
SECTION_CUTOFFS = (8, 12, 16, 24, 32, 48)
K_MAXES = (3.0, 6.0, 12.0, 24.0, 48.0)
TOLERANCE = 1e-2


def generate() -> dict[str, object]:
    runs = []
    for scaling in (ActionScaling.FIXED, ActionScaling.AREA):
        for power in (1.0, 0.0):
            result = scan_branch_regulator_removal(
                BranchScanSettings(face_amplitude_power=power, action_scaling=scaling),
                section_cutoffs=SECTION_CUTOFFS,
                k_maxes=K_MAXES,
                tolerance=TOLERANCE,
            )
            payload = result.payload()
            payload.pop("grid")  # every grid point is reproducible from the generator
            runs.append(payload)
            limit = result.limit.observables
            print(
                f"{scaling.value:5s} p={power:g}: converged={result.converged} "
                f"C={limit.compatibility_contrast:+.6f} D={limit.diagonal_asymmetry:+.6f} "
                f"-> {result.verdict()}"
            )
    return {
        "schema": "timelike-foam-branch-regulator-ledger-v1",
        "section_cutoffs": list(SECTION_CUTOFFS),
        "k_maxes": list(K_MAXES),
        "tolerance": TOLERANCE,
        "runs": runs,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args(argv)
    payload = generate()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

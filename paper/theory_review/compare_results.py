"""Compare a complete --null --bulk rerun with the theory review ledger."""

import argparse
import json
import math
from pathlib import Path

REFERENCE = Path(__file__).with_name("data") / "timelike-foam-results.json"
VERSIONS = {"python", "numpy", "scipy"}
REL_TOL = 1e-6
ABS_TOL = 1e-11


def differences(expected, actual, path="$"):
    """Yield mismatches with their JSON paths, ignoring only version values."""
    if type(expected) is not type(actual):
        yield f"{path} expected {type(expected).__name__}, got {type(actual).__name__}"
    elif isinstance(expected, dict):
        for key in sorted(expected.keys() - actual.keys()):
            yield f"{path}.{key} missing"
        for key in sorted(actual.keys() - expected.keys()):
            yield f"{path}.{key} unexpected"
        for key in sorted(expected.keys() & actual.keys()):
            if path == "$" and key in VERSIONS:
                continue
            yield from differences(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            yield f"{path} expected {len(expected)} entries, got {len(actual)}"
        else:
            for i, (left, right) in enumerate(zip(expected, actual, strict=True)):
                yield from differences(left, right, f"{path}[{i}]")
    elif isinstance(expected, float):
        if not math.isclose(expected, actual, rel_tol=REL_TOL, abs_tol=ABS_TOL):
            yield f"{path} expected {expected}, got {actual}"
    elif expected != actual:
        yield f"{path} expected {expected!r}, got {actual!r}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rerun", type=Path)
    args = parser.parse_args()
    expected = json.loads(REFERENCE.read_text(encoding="utf-8"))
    actual = json.loads(args.rerun.read_text(encoding="utf-8"))
    errors = list(differences(expected, actual))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Review results match (rel_tol={REL_TOL:g}, abs_tol={ABS_TOL:g}).")


if __name__ == "__main__":
    main()

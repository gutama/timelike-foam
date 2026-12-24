"""Build every manuscript PDF from source into ``output/pdf/``.

PDFs are generated, never committed. This script regenerates figures where
applicable from the committed numerical ledgers, then runs ``latexmk``.
It does not recompute the ledgers. It needs the package
importable (``pip install .`` or ``PYTHONPATH=src``), NumPy, SciPy,
Matplotlib, and a TeX distribution with ``latexmk``.

Usage from the repository root::

    python paper/build_papers.py                 # all manuscripts
    python paper/build_papers.py --only hypercomplex_clifford_weyl
    python paper/build_papers.py --only timelike-foam-review
    python paper/build_papers.py --skip-figures  # reuse figures already on disk
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
PAPER = REPO / "paper"
OUTPUT = REPO / "output" / "pdf"


@dataclass(frozen=True)
class Manuscript:
    name: str
    figure_command: tuple[str, ...]
    tex_dir: Path
    tex_file: str


MANUSCRIPTS = (
    Manuscript(
        "orientation_transport_two_vertex",
        ("paper/generate_continuation_data.py", "--figure-only"),
        REPO,
        "paper/orientation_transport_two_vertex.tex",
    ),
    Manuscript(
        "coherent_quantum_tetrahedra",
        ("paper/coherent_quantum_tetrahedra/generate_coherent_data.py", "--figure-only"),
        PAPER / "coherent_quantum_tetrahedra",
        "coherent_quantum_tetrahedra.tex",
    ),
    Manuscript(
        "hypercomplex_clifford_weyl",
        ("paper/hypercomplex_clifford_weyl/plot_verification.py",),
        PAPER / "hypercomplex_clifford_weyl",
        "hypercomplex_clifford_weyl.tex",
    ),
    Manuscript(
        "causal_four_simplex_dynamics",
        ("paper/causal_four_simplex_dynamics/plot_verification.py",),
        PAPER / "causal_four_simplex_dynamics",
        "causal_four_simplex_dynamics.tex",
    ),
    Manuscript(
        "effective_spin_foams",
        ("paper/effective_spin_foams/plot_figures.py",),
        PAPER / "effective_spin_foams",
        "effective_spin_foams.tex",
    ),
    Manuscript(
        "discrete_area_cosmology",
        ("paper/discrete_area_cosmology/plot_figures.py",),
        PAPER / "discrete_area_cosmology",
        "discrete_area_cosmology.tex",
    ),
    Manuscript(
        "timelike-foam-review",
        (),
        PAPER / "theory_review",
        "timelike-foam-review.tex",
    ),
)


def _environment() -> dict[str, str]:
    env = dict(os.environ)
    source = str(REPO / "src")
    env["PYTHONPATH"] = source + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("MPLCONFIGDIR", str(REPO / "output" / ".matplotlib"))
    return env


def build(manuscript: Manuscript, *, skip_figures: bool) -> Path:
    env = _environment()
    if manuscript.figure_command and not skip_figures:
        subprocess.run([sys.executable, *manuscript.figure_command], cwd=REPO, env=env, check=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            "latexmk",
            "-pdf",
            "-interaction=nonstopmode",
            "-halt-on-error",
            f"-outdir={OUTPUT}",
            manuscript.tex_file,
        ],
        cwd=manuscript.tex_dir,
        env=env,
        check=True,
    )
    pdf = OUTPUT / f"{manuscript.name}.pdf"
    if not pdf.is_file():
        raise FileNotFoundError(pdf)
    return pdf


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", choices=[m.name for m in MANUSCRIPTS], action="append",
                        help="build only this manuscript (repeatable)")
    parser.add_argument("--skip-figures", action="store_true", help="reuse figure files already on disk")
    args = parser.parse_args()
    selected = [m for m in MANUSCRIPTS if not args.only or m.name in args.only]
    for manuscript in selected:
        pdf = build(manuscript, skip_figures=args.skip_figures)
        print(f"Built {pdf.relative_to(REPO)}", flush=True)


if __name__ == "__main__":
    main()

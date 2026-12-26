"""
Elsevier Editorial Manager Submission Archive Builder for Paper 01 (`EC-PINN-UQ`).

Creates `manuscript/elsevier_submission_package.zip` with flattened figure paths
(`fig1_...pdf` alongside `main.tex` and `references.bib`), Graphical Abstract,
<=85-char Highlights (`highlights.txt`), Cover Letter (`cover_letter.pdf`),
and compiled reference manuscript (`main_compiled_proof.pdf`).

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import zipfile
from pathlib import Path


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    ms_dir = root / "manuscript"
    fig_dir = root / "figures"
    zip_path = ms_dir / "elsevier_submission_package.zip"

    main_tex = (ms_dir / "main.tex").read_text(encoding="utf-8")
    flat_tex = main_tex.replace("{../figures/", "{")

    figure_stems = [
        "fig1_electrochemical_ic_and_knee",
        "fig2_architecture_schematic",
        "fig3_nasa_loco_trajectories",
        "fig4_xjtu_knee_trajectories",
        "fig5_error_boxplots_and_ode",
        "fig6_uncertainty_calibration",
        "fig7_ablation_and_scarcity",
    ]

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("main.tex", flat_tex)
        zf.write(ms_dir / "references.bib", arcname="references.bib")
        zf.write(ms_dir / "highlights.txt", arcname="highlights.txt")
        zf.write(ms_dir / "cover_letter.pdf", arcname="cover_letter.pdf")
        zf.write(ms_dir / "cover_letter.tex", arcname="cover_letter.tex")
        zf.write(ms_dir / "main.pdf", arcname="main_compiled_proof.pdf")
        zf.write(fig_dir / "fig0_graphical_abstract.pdf", arcname="graphical_abstract.pdf")
        zf.write(fig_dir / "fig0_graphical_abstract.png", arcname="graphical_abstract.png")
        for stem in figure_stems:
            zf.write(fig_dir / f"{stem}.pdf", arcname=f"{stem}.pdf")

    size_kb = zip_path.stat().st_size / 1024.0
    print(f"Created Elsevier submission archive: {zip_path} ({size_kb:.1f} KB)")


if __name__ == "__main__":
    main()

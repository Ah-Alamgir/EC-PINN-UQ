"""
Publication-Grade 300-DPI Vector (.pdf) & Raster (.png) Figure Generator for Paper 01 (v2):
  Electrochemically Constrained Physics-Informed Residual Network with
  Locally-Weighted Split-Conformal Uncertainty Quantification (EC-PINN-UQ).

Generates Graphical Abstract + 7 comprehensive multi-panel Elsevier Q1 figures
directly from `results/`.

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 9.0,
    "axes.titlesize": 9.3,
    "legend.fontsize": 6.8,
    "xtick.labelsize": 7.6,
    "ytick.labelsize": 7.8,
    "axes.grid": True,
    "grid.alpha": 0.24,
    "grid.linestyle": "--",
    "lines.linewidth": 1.45,
})

# Colorblind-safe Okabe-Ito extended palette
COLORS = {
    "True": "#111111",
    "EC-PINN-UQ (Proposed)": "#D55E00",
    "Single-Regime PINN": "#0072B2",
    "BiLSTM": "#009E73",
    "HistGBR": "#8C564B",
    "GPR": "#CC79A7",
    "GPR (Split-CP)": "#984EA3",
    "SVR": "#E69F00",
    "SVR (Adaptive CP)": "#F0B940",
    "Ridge": "#7F7F7F",
    "w/o Adaptive Conformal": "#56B4E9",
}


def save_fig(fig: plt.Figure, fig_dir: Path, name: str) -> None:
    fig.savefig(fig_dir / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(fig_dir / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {name}.pdf & {name}.png")


def _draw_box(ax, x, y, w, h, title, body, fc="#F4F7FB", ec="#2B4C7E", title_col="#16325C", fontsize=7.0, linespacing=1.35):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle="round,pad=0.010,rounding_size=0.02",
        facecolor=fc, edgecolor=ec, linewidth=1.25,
    )
    ax.add_patch(box)
    ax.text(x + w / 2, y + h - 0.036, title, ha="center", va="top",
            fontsize=fontsize + 0.6, fontweight="bold", color=title_col, linespacing=1.18)
    ax.text(x + w / 2, y + (h - 0.095) / 2, body, ha="center", va="center",
            fontsize=fontsize, color="#1F2937", linespacing=linespacing)


def build_architecture_figure(fig_dir: Path) -> None:
    """Generate clean vector block schematic of the EC-PINN-UQ framework (Fig. 2)."""
    fig, ax = plt.subplots(figsize=(11.8, 4.7))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")

    _draw_box(
        ax, 0.012, 0.145, 0.194, 0.690,
        "1. Causal Partial-Charge\nFeature Extraction",
        "NASA LCO: [3.80, 4.15] V CC\n+ 4.20 V CV ($D=9$)\n"
        "• $P_{\\mathrm{IC}} = \\max(dQ/dV)$\n"
        "• $\\Delta Q_{\\mathrm{CC}}, \\Delta t_{\\mathrm{CC}}, Q_{\\mathrm{CV}}$\n\n"
        "XJTU NCM523 ($D=18$)\n"
        "• $P_{\\mathrm{IC}} = Q_{\\mathrm{CC}}/(Q_{\\mathrm{CC}}+Q_{\\mathrm{CV}})$\n"
        "• $V/I$ Moments & Entropy\n"
        "• Causal $\\tilde{n}=n/N_{\\mathrm{ref}}$\n"
        "• Source $\\tanh$ Scaling",
        fc="#EEF5FF", ec="#2B5B84", title_col="#143D59", fontsize=6.6, linespacing=1.34,
    )

    _draw_box(
        ax, 0.250, 0.520, 0.278, 0.375,
        "2A. Two-Regime SEI + Knee Prior",
        "Modulator $\\mathbf{m} = \\psi_{\\mathrm{ec}}(\\mathbf{g}_{\\mathrm{rel}} \\odot \\mathbf{z}_{\\mathrm{ec}})$\n"
        "SEI Basis: $\\psi_{\\mathrm{SEI}} = \\tilde{n}_+^\\beta - \\epsilon_0^\\beta$\n"
        "Coord.: $\\xi_{\\mathrm{knee}} = 0.45(-z_1) + 0.55\\tilde{n}_+ - \\tilde{n}_{\\mathrm{knee}}(\\mathbf{m})$\n"
        "Knee: $\\psi_{\\mathrm{knee}} = \\frac{1}{\\kappa}\\mathrm{softplus}(\\kappa\\xi_{\\mathrm{knee}})e^{\\gamma\\tanh(\\xi_{\\mathrm{knee}})}$\n"
        "Rate Prefit (70 Adam) + Non-Negative $\\mathbf{w}_{\\mathrm{phys}} \\geq 0$",
        fc="#FFF4EC", ec="#C85A17", title_col="#8C3803", fontsize=6.4, linespacing=1.48,
    )

    _draw_box(
        ax, 0.250, 0.065, 0.278, 0.375,
        "2B. Gated SiLU + Nyström RKHS",
        "Relevance Gate $\\mathbf{g}_{\\mathrm{rel}} = \\sigma(\\boldsymbol{\\eta})$ for $\\tilde{\\mathbf{z}}$\n"
        "RBF $\\boldsymbol{\\phi}_{\\mathrm{RBF}}(\\mathbf{z})$ + Gram $\\mathbf{w}_{\\mathrm{rbf}}^\\top \\mathbf{K}_{\\mathrm{CC}}\\mathbf{w}_{\\mathrm{rbf}}$\n"
        "6-Step Pseudo-Huber IRLS Warm-Start\n"
        "2x Pre-LN Gated SiLU Blocks $\\mathcal{N}_{\\boldsymbol{\\theta}}(\\tilde{\\mathbf{z}})$\n"
        "$\\mathcal{C}^\\infty$ Pseudo-Huber ($\\delta_h = 0.055$) & 2nd-Order AD",
        fc="#F2FBF6", ec="#1E7E5A", title_col="#0E4D34", fontsize=6.5, linespacing=1.46,
    )

    _draw_box(
        ax, 0.572, 0.520, 0.214, 0.375,
        "3A. Auto-Diff Physics Losses",
        "Reverse-Mode AD ($\\nabla_{\\mathbf{z}} \\hat{y}$):\n"
        "• Two-Regime ODE Residual\n"
        "  $\\|\\mathrm{d}\\hat{y}/\\mathrm{d}\\tilde{n} + \\mathcal{R}_{\\mathrm{ODE}}\\|_2^2$\n"
        "• Collocation $P_{\\mathrm{IC}}$ Monotonicity\n"
        "  $\\partial\\hat{y}/\\partial z_1 \\geq \\sigma_y \\tau_{\\mathrm{IC}}$ ($\\tau_{\\mathrm{IC}}=0.032$)",
        fc="#FDF2F8", ec="#9D3C72", title_col="#6B1D49", fontsize=6.5, linespacing=1.42,
    )

    _draw_box(
        ax, 0.572, 0.065, 0.214, 0.375,
        "3B. Zero-Leakage Adaptive CP-UQ",
        "Fixed-Budget CV+ ($\\mathcal{S}_k$ untouched)\n"
        "$\\hat{\\sigma}(\\mathbf{x}) = \\sigma_0 + c_r r_{\\boldsymbol{\\omega}} + c_g |\\mathrm{d}\\hat{y}/\\mathrm{d}\\tilde{n}|$\n"
        "$+ c_\\ell d_{\\mathrm{kNN}}(\\mathbf{z}; \\mathcal{Z}_{\\mathrm{ref}}^{(-k)})$\n"
        "Finite-Sample Quantile $\\hat{q}_{1-\\alpha}$",
        fc="#F5F3FF", ec="#5B4B8A", title_col="#372963", fontsize=6.5, linespacing=1.46,
    )

    _draw_box(
        ax, 0.828, 0.175, 0.160, 0.625,
        "4. Online BMS Outputs",
        "• Knee-Aware Point SOH\n"
        "  $\\hat{y}^\\star(\\mathbf{x}^\\ast)$ (%)\n\n"
        "• Calibrated $1-\\alpha$ Band\n"
        "  $[\\hat{y}^\\star \\pm \\hat{q}_{1-\\alpha}\\hat{\\sigma}(\\mathbf{x}^\\ast)]$\n\n"
        "• First-Passage EOL &\n"
        "  RUL Interval\n"
        "  $[\\mathrm{EOL}_{\\mathrm{lo}}, \\mathrm{EOL}_{\\mathrm{hi}}]$",
        fc="#FFFBEB", ec="#B45309", title_col="#78350F", fontsize=6.7, linespacing=1.32,
    )

    arrow_kw = dict(arrowstyle="-|>,head_width=0.35,head_length=0.55", lw=1.35, color="#334155")
    ax.annotate("", xy=(0.238, 0.71), xytext=(0.218, 0.56), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.238, 0.25), xytext=(0.218, 0.42), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.560, 0.71), xytext=(0.540, 0.71), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.560, 0.63), xytext=(0.540, 0.29), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.560, 0.24), xytext=(0.540, 0.24), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.560, 0.30), xytext=(0.540, 0.64), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.816, 0.58), xytext=(0.798, 0.70), arrowprops=arrow_kw)
    ax.annotate("", xy=(0.816, 0.39), xytext=(0.798, 0.26), arrowprops=arrow_kw)

    ax.text(
        0.50, 0.972,
        "Proposed EC-PINN-UQ Architecture: Electrochemically Constrained Residual Learning & Slope-Adaptive Conformal UQ",
        ha="center", va="top", fontsize=9.8, fontweight="bold", color="#0F172A",
    )
    fig.tight_layout()
    save_fig(fig, fig_dir, "fig2_architecture_schematic")


def build_graphical_abstract(fig_dir: Path, ic_npz, preds, metrics: dict) -> None:
    """Generate high-impact Elsevier Graphical Abstract (`fig0_graphical_abstract`)."""
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.40))

    ax = axes[0]
    v_grid = ic_npz["v_grid"]
    ic_cycs = ic_npz["cycles"]
    ic_sohs = ic_npz["sohs"]
    dqdv_mat = ic_npz["dqdv_curves"]
    cmap = plt.cm.viridis(np.linspace(0.10, 0.90, len(ic_cycs)))
    for i in range(len(ic_cycs)):
        ax.plot(v_grid, dqdv_mat[i], color=cmap[i], lw=1.6, label=f"Cyc {ic_cycs[i]} ({ic_sohs[i]:.0f}%)")
    ax.set_title("1. Partial-Charge $dQ/dV$ Physics Input", fontweight="bold")
    ax.set_xlabel("Charging Voltage $V$ (V)")
    ax.set_ylabel("$dQ/dV$ (Ah V$^{-1}$)")
    ax.legend(loc="upper left", fontsize=6.5, frameon=True)

    ax = axes[1]
    cyc = preds["2C_battery_4_cycles"]
    yt = preds["2C_battery_4_y_true"]
    y_ec = preds["2C_battery_4_pred_ec"]
    lo_ec = preds["2C_battery_4_lo95_ec"]
    hi_ec = preds["2C_battery_4_hi95_ec"]
    y_sr = preds["2C_battery_4_pred_sr"]
    ax.fill_between(cyc, lo_ec, hi_ec, color=COLORS["EC-PINN-UQ (Proposed)"], alpha=0.23, label="95% Adaptive CP-UQ")
    ax.plot(cyc, yt, color=COLORS["True"], lw=1.8, label="Measured SOH")
    ax.plot(cyc, y_sr, color=COLORS["Single-Regime PINN"], ls="--", lw=1.25, label="Single-Regime PINN")
    ax.plot(cyc, y_ec, color=COLORS["EC-PINN-UQ (Proposed)"], lw=1.7, label="EC-PINN-UQ (Ours)")
    ax.axhline(88.0, color="#555555", ls=":", lw=1.0, label="Knee Zone (88%)")
    ax.set_title("2. Two-Regime Knee Tracking & Conformal UQ", fontweight="bold")
    ax.set_xlabel("Fast-Charging Cycle Index")
    ax.set_ylabel("SOH (%)")
    ax.legend(loc="lower left", fontsize=6.5, frameon=True)

    ax = axes[2]
    ov = metrics["overall_27_cells"]
    m_keys = ["Ridge", "GPR", "SVR", "BiLSTM", "Single-Regime PINN", "HistGBR", "EC-PINN-UQ (Proposed)"]
    m_lbls = ["Ridge", "GPR", "SVR", "BiLSTM", "SR-PINN", "HistGBR", "EC-PINN\n-UQ"]
    vals = [ov[k]["RMSE_pct_mean"] for k in m_keys]
    k_vals = [ov[k]["Knee_RMSE_pct_mean"] for k in m_keys]
    x = np.arange(len(m_keys))
    ax.bar(x - 0.18, vals, width=0.34, color="#0072B2", alpha=0.85, edgecolor="black", lw=0.5, label="27-Cell RMSE (%)")
    ax.bar(x + 0.18, k_vals, width=0.34, color="#D55E00", alpha=0.85, edgecolor="black", lw=0.5, label="Knee RMSE (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=6.3)
    ax.set_ylabel("Out-of-Cell Error (% SOH)")
    ax.set_ylim(0, max(max(vals), max(k_vals)) * 1.32)
    ax.set_title("3. 27-Cell Out-of-Cell Benchmark", fontweight="bold")
    ax.legend(loc="upper right", fontsize=6.5, frameon=True)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig0_graphical_abstract")


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    fig_dir = root / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    metrics = json.loads((res_dir / "metrics.json").read_text(encoding="utf-8"))
    df_cells = pd.read_csv(res_dir / "cell_level_metrics.csv")
    df_feat = pd.read_csv(res_dir / "processed_battery_features.csv")
    df_scar = pd.read_csv(res_dir / "scarcity_sensitivity.csv")
    ic_npz = np.load(res_dir / "nasa_b0005_ic_curves.npz")
    preds = np.load(res_dir / "predictions_cache.npz")
    ov = metrics["overall_27_cells"]

    build_graphical_abstract(fig_dir, ic_npz, preds, metrics)
    build_architecture_figure(fig_dir)

    # =========================================================================
    # Fig 1: Electrochemical Signatures & Accessibility Monotonicity
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.18))

    ax = axes[0]
    v_grid = ic_npz["v_grid"]
    ic_cycs = ic_npz["cycles"]
    ic_sohs = ic_npz["sohs"]
    dqdv_mat = ic_npz["dqdv_curves"]
    cmap = plt.cm.viridis(np.linspace(0.08, 0.92, len(ic_cycs)))
    for i in range(len(ic_cycs)):
        ax.plot(v_grid, dqdv_mat[i], color=cmap[i], lw=1.6, label=f"Cyc {ic_cycs[i]} ({ic_sohs[i]:.1f}%)")
    ax.set_xlabel("Terminal Voltage $V$ (V)")
    ax.set_ylabel("Incremental Capacity $dQ/dV$ (Ah V$^{-1}$)")
    ax.set_title("(a) NASA B0005 Partial-Charge $dQ/dV$ Decay")
    ax.legend(loc="upper left", frameon=True, fontsize=6.6)

    ax = axes[1]
    for cid, col, lbl in [
        ("2C_battery-1", "#0072B2", "XJTU 2C Cell-1"),
        ("2C_battery-4", "#56B4E9", "XJTU 2C Cell-4"),
        ("3C_battery-2", "#D55E00", "XJTU 3C Cell-2"),
        ("3C_battery-6", "#E69F00", "XJTU 3C Cell-6"),
    ]:
        sub = df_feat[df_feat["cell_id"] == cid]
        ax.plot(sub["cycle"], sub["soh_pct"], color=col, lw=1.6, label=lbl)
    ax.axhline(88.0, color="#444444", ls=":", lw=1.1, label="Knee Zone ($\\leq$88% SOH)")
    ax.axhline(85.0, color="#AA0000", ls="--", lw=1.0, label="EOL Threshold (85%)")
    ax.set_xlabel("Cycle Index $n$")
    ax.set_ylabel("State of Health SOH (%)")
    ax.set_title("(b) Fast-Cycling NCM523 Knee Trajectories")
    ax.legend(loc="lower left", frameon=True, fontsize=6.6)

    ax = axes[2]
    for cohort, col, mk, lbl in [
        ("NASA_1C", "#009E73", "o", "NASA 1C ($\\max dQ/dV$)"),
        ("XJTU_2C", "#0072B2", "s", "XJTU 2C ($Q_{\\mathrm{CC}}$ ratio)"),
        ("XJTU_3C", "#D55E00", "^", "XJTU 3C ($Q_{\\mathrm{CC}}$ ratio)"),
    ]:
        sub = df_feat[df_feat["cohort"] == cohort]
        ynorm = (sub["ic_index"] - sub["ic_index"].min()) / (sub["ic_index"].max() - sub["ic_index"].min() + 1e-8)
        ax.scatter(ynorm, sub["soh_pct"], s=8, alpha=0.28, color=col, marker=mk, label=lbl, rasterized=True)
    ax.set_xlabel("Normalized Accessibility Index $\\tilde{P}_{\\mathrm{IC}}$ (-)")
    ax.set_ylabel("Measured SOH (%)")
    ax.set_title("(c) Monotonicity Trend $\\partial\\mathrm{SOH}/\\partial P_{\\mathrm{IC}} > 0$")
    ax.legend(loc="lower right", frameon=True, fontsize=6.2)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig1_electrochemical_ic_and_knee")

    # =========================================================================
    # Fig 3: Leave-One-Cell-Out SOH & 95% Conformal Bands on All 4 NASA Cells
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.2))
    nasa_ids = ["B0005", "B0006", "B0007", "B0018"]
    panel_tags = ["(a)", "(b)", "(c)", "(d)"]

    for idx, cid in enumerate(nasa_ids):
        ax = axes[idx // 2, idx % 2]
        cyc = preds[f"{cid}_cycles"]
        yt = preds[f"{cid}_y_true"]
        y_ec = preds[f"{cid}_pred_ec"]
        lo_ec = preds[f"{cid}_lo95_ec"]
        hi_ec = preds[f"{cid}_hi95_ec"]
        y_sr = preds[f"{cid}_pred_sr"]
        y_ls = preds[f"{cid}_pred_lstm"]
        y_gb = preds[f"{cid}_pred_gbr"]
        rmse_c = float(np.sqrt(np.mean((y_ec - yt) ** 2)))

        ax.fill_between(cyc, lo_ec, hi_ec, color=COLORS["EC-PINN-UQ (Proposed)"], alpha=0.20, label="95% Adaptive CP Band")
        ax.plot(cyc, yt, color=COLORS["True"], lw=1.8, label="Measured SOH")
        ax.plot(cyc, y_gb, color=COLORS["HistGBR"], ls=":", lw=1.25, label="HistGBR")
        ax.plot(cyc, y_ls, color=COLORS["BiLSTM"], ls="-.", lw=1.25, label="BiLSTM")
        ax.plot(cyc, y_sr, color=COLORS["Single-Regime PINN"], ls="--", lw=1.35, label="SR-PINN")
        ax.plot(cyc, y_ec, color=COLORS["EC-PINN-UQ (Proposed)"], lw=1.75, label="EC-PINN-UQ (Proposed)")
        ax.axhline(80.0, color="#888888", ls="--", lw=0.9)
        ax.set_title(f"{panel_tags[idx]} NASA {cid} (LOCO Test — RMSE = {rmse_c:.2f}%)")
        ax.set_xlabel("Discharge Cycle $n$")
        ax.set_ylabel("SOH (%)")
        if idx == 0:
            ax.set_ylim(top=max(float(np.max(hi_ec)), float(np.max(yt))) + 4.0)
            ax.legend(loc="upper right", ncol=2, fontsize=6.4, frameon=True)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig3_nasa_loco_trajectories")

    # =========================================================================
    # Fig 4: High-Rate XJTU 2C & 3C Knee-Point Trajectories
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(9.8, 6.1))
    xjtu_demo = [
        ("2C_battery_1", "XJTU 2C Cell-1"),
        ("2C_battery_4", "XJTU 2C Cell-4"),
        ("3C_battery_2", "XJTU 3C Cell-2"),
        ("3C_battery_6", "XJTU 3C Cell-6"),
    ]
    for idx, (key, title_lbl) in enumerate(xjtu_demo):
        ax = axes[idx // 2, idx % 2]
        cyc = preds[f"{key}_cycles"]
        yt = preds[f"{key}_y_true"]
        y_ec = preds[f"{key}_pred_ec"]
        lo_ec = preds[f"{key}_lo95_ec"]
        hi_ec = preds[f"{key}_hi95_ec"]
        y_sr = preds[f"{key}_pred_sr"]
        y_ls = preds[f"{key}_pred_lstm"]
        rmse_c = float(np.sqrt(np.mean((y_ec - yt) ** 2)))

        ax.fill_between(cyc, lo_ec, hi_ec, color=COLORS["EC-PINN-UQ (Proposed)"], alpha=0.22, label="95% Adaptive CP Band")
        ax.plot(cyc, yt, color=COLORS["True"], lw=1.8, label="Measured SOH")
        ax.plot(cyc, y_ls, color=COLORS["BiLSTM"], ls="-.", lw=1.25, label="BiLSTM")
        ax.plot(cyc, y_sr, color=COLORS["Single-Regime PINN"], ls="--", lw=1.25, label="SR-PINN")
        ax.plot(cyc, y_ec, color=COLORS["EC-PINN-UQ (Proposed)"], lw=1.75, label="EC-PINN-UQ (Proposed)")
        ax.axhline(88.0, color="#555555", ls=":", lw=0.9, label="Knee Zone (88%)")
        ax.axhline(85.0, color="#AA0000", ls="--", lw=0.9)
        ax.set_title(f"{panel_tags[idx]} {title_lbl} (RMSE = {rmse_c:.2f}%)")
        ax.set_xlabel("Cycle Index $n$")
        ax.set_ylabel("SOH (%)")
        if idx == 0:
            ax.legend(loc="lower left", fontsize=6.6, frameon=True)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig4_xjtu_knee_trajectories")

    # =========================================================================
    # Fig 5: 27-Cell Error Boxplots (incl. HistGBR) & ODE Parameters
    # =========================================================================
    main_models = ["Ridge", "GPR", "SVR", "HistGBR", "BiLSTM", "Single-Regime PINN", "EC-PINN-UQ (Proposed)"]
    short_lbls = ["Ridge", "GPR", "SVR", "HistGBR", "BiLSTM", "SR-PINN", "EC-PINN-UQ"]
    fig, axes = plt.subplots(1, 3, figsize=(11.6, 3.68))

    for p_i, (col_metric, ylabel, ptitle) in enumerate([
        ("RMSE_pct", "Cell-Level Full-Trajectory RMSE (%)", "(a) Overall SOH RMSE (27 Cells)"),
        ("Knee_RMSE_pct", "Knee-Zone (SOH $\\leq 88\\%$) RMSE (%)", "(b) Accelerated Knee-Zone RMSE"),
    ]):
        ax = axes[p_i]
        data_vecs = [df_cells[df_cells["model"] == m][col_metric].values for m in main_models]
        bp = ax.boxplot(
            data_vecs, tick_labels=short_lbls, patch_artist=True, widths=0.55, showmeans=True,
            meanprops={"marker": "D", "markerfacecolor": "white", "markeredgecolor": "black", "markersize": 4.0},
        )
        for patch, m in zip(bp["boxes"], main_models):
            patch.set_facecolor(COLORS[m])
            patch.set_alpha(0.68)
        ax.set_ylabel(ylabel)
        ax.set_title(ptitle)
        ax.tick_params(axis="x", labelsize=6.9)
        plt.setp(ax.get_xticklabels(), rotation=22, ha="right")

    ax = axes[2]
    ode_ch = metrics["learned_ode_summary_by_cohort"]
    ch_keys = ["NASA_1C", "XJTU_2C", "XJTU_3C"]
    ch_names = ["NASA 1C\n(LCO)", "XJTU 2C\n(NCM)", "XJTU 3C\n(NCM)"]
    xp = np.arange(len(ch_keys))
    w_bar = 0.20
    p_specs = [
        ("beta_sei", "$\\beta_{\\mathrm{SEI}}$ (-)", "#0072B2", 1.0),
        ("n_knee_mean", "$\\tilde{n}_{\\mathrm{knee}}$ (-)", "#009E73", 1.0),
        ("gamma_accel", "$\\gamma_{\\mathrm{accel}}$ (-)", "#E69F00", 1.0),
        ("kappa_knee", "$\\kappa_{\\mathrm{knee}} / 10$ (-)", "#D55E00", 0.1),
    ]
    max_ode_h = 0.0
    for j, (pk, plbl, pcol, scale) in enumerate(p_specs):
        means = [ode_ch[ck][pk]["mean"] * scale for ck in ch_keys]
        stds = [ode_ch[ck][pk]["std"] * scale for ck in ch_keys]
        max_ode_h = max(max_ode_h, max(m + s for m, s in zip(means, stds)))
        ax.bar(xp + (j - 1.5) * w_bar, means, yerr=stds, capsize=2.2, width=w_bar,
               color=pcol, alpha=0.84, edgecolor="black", lw=0.5, label=plbl)
    ax.set_xticks(xp)
    ax.set_xticklabels(ch_names)
    ax.set_ylabel("Identified Parameter Magnitude")
    ax.set_ylim(0, max_ode_h * 1.33)
    ax.set_title("(c) Learned Electrochemical ODE Parameters")
    ax.legend(loc="upper left", ncol=2, fontsize=6.4, frameon=True)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig5_error_boxplots_and_ode")

    # =========================================================================
    # Fig 6: Uncertainty Calibration (incl. GPR Split-CP & SVR Adaptive CP)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(11.8, 3.65))
    nom_pct = np.array([float(k) * 100.0 for k in ov["EC-PINN-UQ (Proposed)"]["calibration_curve_pct"].keys()])

    ax = axes[0]
    ax.plot([50, 100], [50, 100], "k--", lw=1.2, label="Ideal ($y=x$)")
    for m_name, col, mk, lbl in [
        ("GPR", COLORS["GPR"], "s", "GPR (Gaussian CI)"),
        ("GPR (Split-CP)", COLORS["GPR (Split-CP)"], "d", "GPR (Split-CP)"),
        ("w/o Adaptive Conformal", COLORS["w/o Adaptive Conformal"], "^", "EC-PINN (Homo. CP)"),
        ("EC-PINN-UQ (Proposed)", COLORS["EC-PINN-UQ (Proposed)"], "o", "EC-PINN-UQ (Adap. CP)"),
    ]:
        emp = np.array(list(ov[m_name]["calibration_curve_pct"].values()))
        ax.plot(nom_pct, emp, color=col, marker=mk, markersize=4.3, lw=1.55, label=lbl)
    ax.set_xlabel("Nominal Confidence Level $1 - \\alpha$ (%)")
    ax.set_ylabel("Empirical Coverage PICP (%)")
    ax.set_title("(a) Reliability Curve Across 27 Cells")
    ax.legend(loc="upper left", frameon=True, fontsize=6.4)

    ax = axes[1]
    uq_comp = ["GPR", "w/o Adaptive Conformal", "SVR (Adaptive CP)", "EC-PINN-UQ (Proposed)"]
    uq_lbls = ["GPR\n(Gaussian)", "EC-PINN\n(Homo-CP)", "SVR\n(Adap. CP)", "EC-PINN-UQ\n(Adap. CP)"]
    xu = np.arange(len(uq_comp))
    e_w = [ov[m]["MPIW_Early_pct_mean"] for m in uq_comp]
    k_w = [ov[m]["MPIW_Knee_pct_mean"] for m in uq_comp]
    ax.bar(xu - 0.17, e_w, width=0.32, color="#56B4E9", edgecolor="black", lw=0.6, label="Early-Life ($>92\\%$ SOH)")
    ax.bar(xu + 0.17, k_w, width=0.32, color="#D55E00", edgecolor="black", lw=0.6, label="Knee-Zone ($\\leq 88\\%$ SOH)")
    ax.set_xticks(xu)
    ax.set_xticklabels(uq_lbls, fontsize=6.8)
    ax.set_ylabel("95% Interval Width MPIW (% SOH)")
    ax.set_ylim(0, max(max(e_w), max(k_w)) * 1.28)
    ax.set_title("(b) Heteroscedastic Knee-Regime Expansion")
    ax.legend(loc="upper left", frameon=True, fontsize=6.5)

    ax = axes[2]
    is_models = [
        "Ridge", "GPR", "GPR (Split-CP)", "SVR", "SVR (Adaptive CP)",
        "BiLSTM", "Single-Regime PINN", "HistGBR", "w/o Adaptive Conformal", "EC-PINN-UQ (Proposed)"
    ]
    is_lbls = [
        "Ridge", "GPR\n(Gauss)", "GPR\n(CP)", "SVR\n(Homo)", "SVR\n(Adap)",
        "BiLSTM", "SR-PINN", "HistGBR", "Homo-CP", "EC-PINN\n-UQ"
    ]
    xi = np.arange(len(is_models))
    is_vals = [ov[m]["IS_95_pct_mean"] for m in is_models]
    picps = [ov[m]["PICP_95_pct_mean"] for m in is_models]
    b_cols = [COLORS.get(m, "#56B4E9") for m in is_models]
    bars = ax.bar(xi, is_vals, width=0.64, color=b_cols, alpha=0.84, edgecolor="black", lw=0.55)
    for b_rect, cv in zip(bars, picps):
        ax.text(b_rect.get_x() + b_rect.get_width() / 2.0, b_rect.get_height() + 0.22,
                f"{cv:.1f}%", ha="center", va="bottom", fontsize=5.6, rotation=0)
    ax.set_xticks(xi)
    ax.set_xticklabels(is_lbls, rotation=28, ha="right", fontsize=6.3)
    ax.set_ylabel("95% Winkler Interval Score $\\mathrm{IS}_{95}$ (% SOH $\\downarrow$)")
    ax.set_title("(c) Proper Interval Score (Annotated w/ PICP)")
    ax.set_ylim(0, max(is_vals) * 1.24)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig6_uncertainty_calibration")

    # =========================================================================
    # Fig 7: Full Component Ablation, Dual TVR/TVR_phys & All-Model Scarcity
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.85))

    ax = axes[0]
    abl_models = [
        "Single-Regime PINN",
        "w/o IRLS Warm-Start",
        "w/o Nystrom RBF",
        "w/o Two-Regime ODE",
        "w/o Gated SiLU",
        "w/o Knee-Regime ODE",
        "w/o IC-Physics Deriv.",
        "w/o Ensemble Blend",
        "EC-PINN-UQ (Proposed)",
    ]
    abl_labels = ["SR-PINN", "w/o\nIRLS", "w/o\nRBF", "w/o\nODE", "w/o\nSiLU", "w/o\nKnee", "w/o\nIC", "w/o\nEns.", "Full"]
    xa = np.arange(len(abl_models))
    full_vals = [ov[m]["RMSE_pct_mean"] for m in abl_models]
    knee_vals = [ov[m]["Knee_RMSE_pct_mean"] for m in abl_models]
    ax.bar(xa - 0.19, full_vals, width=0.36, color="#0072B2", alpha=0.86, edgecolor="black", lw=0.45, label="Overall RMSE")
    ax.bar(xa + 0.19, knee_vals, width=0.36, color="#D55E00", alpha=0.86, edgecolor="black", lw=0.45, label="Knee RMSE")
    ax.set_xticks(xa)
    ax.set_xticklabels(abl_labels, fontsize=6.0)
    ax.set_ylabel("SOH Estimation Error (%)")
    ax.set_ylim(0, max(max(full_vals), max(knee_vals)) * 1.24)
    ax.set_title("(a) Full Component Ablation (27 Cells)")
    ax.legend(loc="upper right", frameon=True, fontsize=6.2)

    ax = axes[1]
    tvr_models = ["Ridge", "GPR", "SVR", "Single-Regime PINN", "BiLSTM", "HistGBR", "w/o IC-Physics Deriv.", "EC-PINN-UQ (Proposed)"]
    tvr_lbls = ["Ridge", "GPR", "SVR", "SR-PINN", "BiLSTM", "HistGBR", "w/o IC", "EC-PINN\n-UQ"]
    xt = np.arange(len(tvr_models))
    tvr_col = [ov[m]["TVR_pct_mean"] for m in tvr_models]
    tvr_phy = [ov[m]["TVR_phys_pct_mean"] for m in tvr_models]
    ax.bar(xt - 0.19, tvr_col, width=0.36, color="#56B4E9", alpha=0.88, edgecolor="black", lw=0.45, label="$\\mathrm{TVR}$ (colloc.)")
    ax.bar(xt + 0.19, tvr_phy, width=0.36, color="#D55E00", alpha=0.86, edgecolor="black", lw=0.45, label="$\\mathrm{TVR}_{\\mathrm{phys}}$ (on-man.)")
    ax.set_xticks(xt)
    ax.set_xticklabels(tvr_lbls, rotation=24, ha="right", fontsize=6.2)
    ax.set_ylabel("Monotonicity Violation Rate (% $\\downarrow$)")
    ax.set_title("(b) Collocation vs. On-Manifold Violations")
    ax.set_ylim(0, max(max(tvr_col), max(tvr_phy)) * 1.25)
    ax.legend(loc="upper right", frameon=True, fontsize=6.0)

    ax = axes[2]
    y_min, y_max = float("inf"), float("-inf")
    scar_specs = [
        ("HistGBR", "P"),
        ("GPR", "s"),
        ("SVR", "v"),
        ("BiLSTM", "^"),
        ("Single-Regime PINN", "D"),
        ("EC-PINN-UQ (Proposed)", "o"),
    ]
    for m_name, mk in scar_specs:
        sub = df_scar[df_scar["model"] == m_name].sort_values("fraction")
        fx = sub["fraction"].values * 100.0
        ym = sub["RMSE_pct"].values
        ys = sub["RMSE_std_pct"].values
        short_leg = "SR-PINN" if m_name == "Single-Regime PINN" else ("EC-PINN-UQ" if m_name == "EC-PINN-UQ (Proposed)" else m_name)
        lw_v = 1.9 if m_name == "EC-PINN-UQ (Proposed)" else 1.35
        ax.plot(fx, ym, color=COLORS[m_name], marker=mk, lw=lw_v, markersize=4.4, label=short_leg)
        ax.fill_between(fx, np.maximum(0.0, ym - ys), ym + ys, color=COLORS[m_name], alpha=0.08)
        y_min = min(y_min, float(np.min(np.maximum(0.0, ym - ys))))
        y_max = max(y_max, float(np.max(ym + ys)))
    ax.set_xlabel("Available Source Cells (% of 12 XJTU-3C Cells)")
    ax.set_ylabel("Unseen Test RMSE (%)")
    ax.set_xticks([25, 50, 75, 100])
    ax.set_xticklabels(["25%\n(3 cells)", "50%\n(6 cells)", "75%\n(9 cells)", "100%\n(12 cells)"])
    ax.set_ylim(0.0, min(y_max * 1.12, 6.2))
    ax.set_title("(c) Multi-Subset Scarcity ($\\pm 1\\sigma$ All Models)")
    ax.legend(loc="upper right", ncol=2, frameon=True, fontsize=5.9)

    fig.tight_layout()
    save_fig(fig, fig_dir, "fig7_ablation_and_scarcity")


if __name__ == "__main__":
    main()

# EC-PINN-UQ: Electrochemically Constrained Physics-Informed Residual Network with Locally-Weighted Split-Conformal UQ

Official implementation, reproducible experimental logs, vector figures, and preprint manuscript for:

> **Electrochemically Constrained Physics-Informed Residual Network with Locally-Weighted Split-Conformal Uncertainty Quantification for Knee-Aware Lithium-Ion Battery State-of-Health Estimation**  
> Alamgir Md Abu Hanif (Independent Researcher, Republic of Korea) · ORCID: [`0009-0006-7802-0812`](https://orcid.org/0009-0006-7802-0812)  
> Target journal: *Journal of Energy Storage* (Elsevier)

---

## Overview

`EC-PINN-UQ` estimates lithium-ion battery State of Health (SOH) and calibrated Remaining Useful Life (RUL) bounds causally from partial CC–CV charging segments. It integrates:

1. **Two-Regime SEI–Knee ODE Prior & IRLS-RBF Backbone:** Combines diffusion-limited SEI growth ($\propto \tilde{n}^{\beta}$) and a polarization-modulated sigmoid-exponential knee branch with Nyström RKHS radial-basis features, a 6-step Pseudo-Huber IRLS warm-start, and pre-LayerNorm gated SiLU residual blocks.
2. **Collocation Accessibility Monotonicity & Dual Auditing:** Enforces $\partial \hat{y} / \partial z_{\mathrm{IC}} \ge \sigma_y \tau_{\mathrm{IC}} > 0$ ($\max(\mathrm{d}Q/\mathrm{d}V)$ for NASA LCO; $Q_{\mathrm{CC}}/(Q_{\mathrm{CC}}+Q_{\mathrm{CV}})$ for XJTU NCM523) and evaluates both collocation $\mathrm{TVR}$ and on-manifold $\mathrm{TVR}_{\mathrm{phys}}$.
3. **Zero-Leakage Locally-Weighted Split-Conformal UQ:** Uses fixed-budget `CosineAnnealingLR` cell-disjoint cross-fitting (no early-stopping peeking into calibration folds $\mathcal{S}_k$) uniting a detached residual-dispersion head, backward-causal fade slope $|\mathrm{d}\hat{y}/\mathrm{d}\tilde{n}|_{\mathrm{causal}}$, and $k$-nearest-neighbor leverage.

---

## Headline Results (27 Unseen Commercial 18650 Cells, 7,231 Valid Paired Cycles)

| Model | RMSE (%) | R² | Knee RMSE (%) | RUL AE (cyc) | TVR (% ↓) | TVR_phys (% ↓) | PICP₉₅ (%) | MPIW₉₅ (%) | IS₉₅ (% ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Ridge (`L₂`) | 1.382 | 0.882 | 1.805 | 15.79 | 59.26 | 51.62 | 93.08 | 6.389 | 9.083 |
| HistGBR (GBDT) | 1.035 | **0.944** | **1.391** | **7.53** | 12.38 | **13.26** | 96.31 | 5.869 | 7.378 |
| GPR (Gauss. / Split-CP) | 1.295 | 0.899 | 1.904 | 10.35 | 43.97 | 40.67 | 76.35 / 95.39 | 3.176 / 6.658 | 9.483 / 10.294 |
| SVR (Homo. / Adap. CP) | 1.302 | 0.914 | 1.798 | 20.37 | 33.73 | 44.61 | 94.33 / **94.94** | 7.673 / 7.716 | 12.228 / 11.936 |
| BiLSTM (MB-60 ep) | 1.331 | 0.895 | 1.893 | 11.92 | 15.84 | 51.84 | 94.23 | 7.076 | 11.276 |
| SR-PINN (MB-80 ep) | 1.712 | 0.835 | 2.178 | 15.51 | 22.81 | 51.83 | 95.69 | 7.294 | 8.729 |
| **EC-PINN-UQ (Proposed)** | **1.032** | 0.930 | 1.456 | 9.59 | **5.83** | 27.85 | 96.16 | 5.458 | **6.503** |

- **Multi-seed stability (`{42, 1024, 2026}`):** `1.038 ± 0.004%` RMSE vs. `1.676 ± 0.025%` (SR-PINN) and `1.322 ± 0.033%` (BiLSTM).
- **Extreme scarce-data regime (XJTU 3C, 3 training cells):** `1.55%` RMSE (`-54.8%` vs. HistGBR `3.43%`).
- **EOL RUL 95% coverage:** `96.3%` across the 27 cells.

---

## Repository Structure

```text
.
├── src/
│   ├── data_pipeline.py        # Causal feature extraction, Hampel filtering, XJTU-2C ffill, audit
│   ├── models.py               # EC-PINN-UQ, 8 unconfounded ablations, baselines, conformal UQ
│   ├── run_experiments.py      # Full out-of-cell CV, 3-seed stability, sensitivity & scarcity sweep
│   ├── generate_figures.py     # Publication vector PDF/PNG figures (fig0–fig7)
│   ├── build_manuscript.py     # Token-driven LaTeX builder & compiler
│   └── package_submission.py   # Flattened Elsevier Editorial Manager ZIP packager
├── results/                    # Audited JSON/CSV/NPZ experimental outputs
├── figures/                    # Generated vector PDF and PNG figures (fig0–fig7)
├── manuscript/                 # Preprint LaTeX source, bibliography, highlights & compiled PDF
├── requirements.txt
├── LICENSE                     # MIT License (code)
└── README.md
```

---

## Benchmark Datasets

Raw third-party datasets are **not redistributed** in this repository. Download them from their original public sources and place them as:

```text
data/
├── nasa_battery/   # B0005.mat, B0006.mat, B0007.mat, B0018.mat (NASA PCoE)
└── xjtu_battery/   # 2C_battery-1..8.csv, 3C_battery-1..15.csv (Wang et al., Nature Commun. 2024)
```

- **NASA PCoE Li-ion Battery Aging Dataset:** Saha & Goebel (2009), *IEEE Trans. Instrum. Meas.* `58(2):291–296` ([doi:10.1109/TIM.2008.2005965](https://doi.org/10.1109/TIM.2008.2005965)).
- **XJTU Fast-Charging NCM523 Dataset:** Wang *et al.* (2024), *Nature Communications* `15:4332` ([doi:10.1038/s41467-024-48779-z](https://doi.org/10.1038/s41467-024-48779-z)).

---

## Reproducing Results

```bash
pip install -r requirements.txt
python src/run_experiments.py
python src/generate_figures.py
python src/build_manuscript.py
python src/package_submission.py
```

`src/run_experiments.py` runs 4 parallel CPU workers (`OMP_NUM_THREADS=2`, `MKL_NUM_THREADS=2`, `torch.set_num_threads(2)` per worker).

---

## License

Code is released under the [MIT License](LICENSE). Raw benchmark datasets retain their original licenses and attributions.

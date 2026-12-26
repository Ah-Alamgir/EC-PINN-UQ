"""
Standalone, strictly causal data loading, missing-data audit, and electrochemical
feature extraction pipeline for NASA PCoE 18650 (LCO) and XJTU Fast-Cycled 18650
(NCM523 2C & 3C) lithium-ion battery aging cohorts.

All local file paths are resolved relative to `paper_01_ev_battery_pinn/data/`,
with automatic fallback retrieval from official public repositories if missing.
All feature extraction and Hampel despiking operations are strictly causal
(backward-looking only; zero future-cycle lookahead) for online BMS deployment.

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import json
from pathlib import Path
from urllib.parse import quote
import urllib.request
import numpy as np
import pandas as pd
import scipy.io as sio
from scipy.ndimage import gaussian_filter1d

ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
NASA_DIR = DATA_DIR / "nasa_battery"
XJTU_DIR = DATA_DIR / "xjtu_battery"

NASA_CELLS = ["B0005", "B0006", "B0007", "B0018"]
XJTU_2C_CELLS = [f"2C_battery-{i}" for i in range(1, 9)]
XJTU_3C_CELLS = [f"3C_battery-{i}" for i in range(1, 16)]

NASA_URLS = {
    cid: f"https://raw.githubusercontent.com/anirudhkhatry/SOH-prediction-using-NASA-Dataset/master/{cid}.mat"
    for cid in NASA_CELLS
}
XJTU_BASE_URL = "https://raw.githubusercontent.com/wang-fujin/PINN4SOH/main/data/XJTU%20data"

NASA_FEATURE_NAMES = [
    "ic_index",          # Primary IC peak height max(dQ/dV) in [3.80, 4.15] V (Ah/V)
    "v_peak",            # Terminal voltage at primary IC peak (V)
    "ic_area",           # Intercalation plateau capacity Delta Q_[3.92, 4.08] V (Ah)
    "q_cc_partial",      # Partial CC capacity Delta Q_[3.80, 4.10] V (Ah)
    "t_cc_partial",      # Partial CC charge duration Delta t_[3.80, 4.10] V (s)
    "v_slope",           # Mean polarization rate 300 / Delta t_[3.80, 4.10] (mV/s)
    "q_cv",              # Constant-voltage 4.20 V relaxation capacity (Ah)
    "cc_accessibility",  # Kinetic accessibility Q_CC_[3.80,4.15] / (Q_CC_[3.80,4.15] + Q_CV)
    "norm_cycle",        # Causal scaled cycle index n / N_ref (N_ref = 200)
]

XJTU_FEATURE_NAMES = [
    "ic_index",          # Upper-plateau CC intercalation accessibility Q_CC / (Q_CC + Q_CV)
    "voltage_mean",
    "voltage_std",
    "voltage_kurtosis",
    "voltage_skewness",
    "cc_q",
    "cc_charge_time",
    "voltage_slope",
    "voltage_entropy",
    "current_mean",
    "current_std",
    "current_kurtosis",
    "current_skewness",
    "cv_q",
    "cv_charge_time",
    "current_slope",
    "current_entropy",
    "norm_cycle",        # Causal scaled cycle index n / N_ref (N_ref = 400)
]


def ensure_datasets_present() -> None:
    """Verify local dataset files exist in `data/`; auto-download if absent."""
    NASA_DIR.mkdir(parents=True, exist_ok=True)
    XJTU_DIR.mkdir(parents=True, exist_ok=True)

    for cid, url in NASA_URLS.items():
        fpath = NASA_DIR / f"{cid}.mat"
        if not fpath.exists() or fpath.stat().st_size < 100_000:
            print(f"Downloading NASA {cid}.mat -> {fpath} ...")
            urllib.request.urlretrieve(url, str(fpath))

    for cid in XJTU_2C_CELLS + XJTU_3C_CELLS:
        fpath = XJTU_DIR / f"{cid}.csv"
        if not fpath.exists() or fpath.stat().st_size < 1_000:
            url = f"{XJTU_BASE_URL}/{quote(cid)}.csv"
            print(f"Downloading XJTU {cid}.csv -> {fpath} ...")
            urllib.request.urlretrieve(url, str(fpath))


def _causal_hampel_despike(df: pd.DataFrame, cols: list[str], window: int = 5, thresh: float = 7.5) -> int:
    """
    Strictly causal (backward-looking `center=False`) Hampel spike filter for
    isolated single-cycle DAQ glitches on input covariates only.
    Uses expanding causal dispersion floor so smooth aging ramps are never altered.
    Ground-truth capacity/SOH is never modified.
    """
    n_spiked = 0
    for col in cols:
        vals = df[col].values.astype(np.float64).copy()
        s = pd.Series(vals)
        med = s.rolling(window=window, center=False, min_periods=1).median().values
        diff = np.abs(vals - med)
        exp_std = s.expanding(min_periods=3).std().bfill().fillna(0.0).values
        exp_mad = pd.Series(diff).expanding(min_periods=3).median().bfill().fillna(0.0).values
        scale = np.maximum(1.4826 * exp_mad, 0.35 * exp_std) + 1e-6
        spike = (np.arange(len(vals)) >= 3) & (diff > thresh * scale)
        cnt = int(spike.sum())
        if cnt > 0:
            df.loc[spike, col] = med[spike]
            n_spiked += cnt
    return n_spiked


def extract_nasa_dataset(save_ic_curves_path: Path | None = None) -> tuple[dict, list[dict]]:
    """
    Extract strictly causal partial-charging & Incremental Capacity (dQ/dV) features
    and ground-truth discharge SOH (%) from NASA B0005, B0006, B0007, B0018.
    Nominal capacity = 2.0 Ah; EOL threshold = 80.0% SOH.
    """
    cells_data = {}
    audit_rows = []
    v_grid = np.linspace(3.80, 4.15, 141)
    b0005_ic_snapshots = []

    for cell_id in NASA_CELLS:
        mat_path = NASA_DIR / f"{cell_id}.mat"
        mat = sio.loadmat(str(mat_path))
        cycles = mat[cell_id][0, 0]["cycle"][0]

        last_valid_charge = None
        prev_charge_issue = "missing"
        records = []
        discharge_idx = 0
        raw_nonfinite_pts = 0
        skipped_discharges = 0
        unpaired_initial = 0
        invalid_prev_charge = 0
        empty_prev_charge = 0
        missing_prev_charge = 0
        nan_capacity = 0

        for op in cycles:
            op_type = str(op["type"][0])
            if op_type == "charge":
                d = op["data"][0, 0]
                v = d["Voltage_measured"][0].astype(np.float64)
                i = d["Current_measured"][0].astype(np.float64)
                tm = d["Time"][0].astype(np.float64)
                valid = np.isfinite(v) & np.isfinite(i) & np.isfinite(tm)
                raw_nonfinite_pts += int((~valid).sum())
                v, i, tm = v[valid], i[valid], tm[valid]
                cc_mask = (i > 1.20) & (v >= 3.70) & (v <= 4.21)
                # Allow polarization-shifted CC start up to 3.90 V on aged cells
                # so late-life cycles are never silently dropped/carried over.
                if cc_mask.sum() > 25 and np.min(v[cc_mask]) < 3.90 and np.max(v[cc_mask]) > 4.12:
                    last_valid_charge = (v, i, tm, cc_mask)
                    prev_charge_issue = None
                else:
                    last_valid_charge = None
                    prev_charge_issue = "empty_or_partial"

            elif op_type == "discharge":
                discharge_idx += 1
                cap_arr = op["data"][0, 0]["Capacity"][0]
                if len(cap_arr) == 0 or not np.isfinite(cap_arr[0]):
                    skipped_discharges += 1
                    nan_capacity += 1
                    last_valid_charge = None
                    prev_charge_issue = "missing"
                    continue
                cap_ah = float(cap_arr[0])
                if last_valid_charge is None:
                    skipped_discharges += 1
                    if discharge_idx == 1:
                        unpaired_initial += 1
                    else:
                        invalid_prev_charge += 1
                        if prev_charge_issue == "empty_or_partial":
                            empty_prev_charge += 1
                        else:
                            missing_prev_charge += 1
                    prev_charge_issue = "missing"
                    continue

                # Strict 1-to-1 immediately-preceding charge pairing (no stale carryover)
                v, i, tm, cc_mask = last_valid_charge
                last_valid_charge = None
                prev_charge_issue = "missing"
                v_cc, i_cc, tm_cc = v[cc_mask], i[cc_mask], tm[cc_mask]
                dt_cc = np.clip(np.diff(tm_cc, prepend=tm_cc[0]), 0.0, 60.0)
                q_cc_cum = np.cumsum(i_cc * dt_cc) / 3600.0

                v_mono = np.maximum.accumulate(v_cc)
                _, uidx = np.unique(v_mono, return_index=True)
                if len(uidx) < 10:
                    skipped_discharges += 1
                    continue

                q_grid = np.interp(v_grid, v_mono[uidx], q_cc_cum[uidx])
                dqdv = gaussian_filter1d(np.gradient(q_grid, v_grid), sigma=3.5)

                pk_pos = int(np.argmax(dqdv))
                ic_peak = float(dqdv[pk_pos])
                v_peak = float(v_grid[pk_pos])

                q_380 = float(np.interp(3.80, v_mono[uidx], q_cc_cum[uidx]))
                q_410 = float(np.interp(4.10, v_mono[uidx], q_cc_cum[uidx]))
                q_415 = float(np.interp(4.15, v_mono[uidx], q_cc_cum[uidx]))
                q_cc_partial = max(q_410 - q_380, 1e-4)
                q_cc_wide = max(q_415 - q_380, 1e-4)

                q_392 = float(np.interp(3.92, v_mono[uidx], q_cc_cum[uidx]))
                q_408 = float(np.interp(4.08, v_mono[uidx], q_cc_cum[uidx]))
                ic_area = max(q_408 - q_392, 1e-4)

                t_380 = float(np.interp(3.80, v_mono[uidx], tm_cc[uidx]))
                t_410 = float(np.interp(4.10, v_mono[uidx], tm_cc[uidx]))
                t_cc_partial = max(t_410 - t_380, 1.0)
                v_slope = 300.0 / t_cc_partial  # mV/s across [3.80, 4.10] V

                cv_mask = (v > 4.18) & (i <= 1.20) & (i > 0.02)
                dt_all = np.clip(np.diff(tm, prepend=tm[0]), 0.0, 60.0)
                q_cv = float(np.sum(i[cv_mask] * dt_all[cv_mask]) / 3600.0) if cv_mask.sum() > 2 else 0.0
                cc_access = q_cc_wide / (q_cc_wide + q_cv + 1e-6)

                soh_pct = (cap_ah / 2.0) * 100.0
                norm_cycle = discharge_idx / 200.0

                records.append({
                    "dataset": "NASA",
                    "cohort": "NASA_1C",
                    "cell_id": cell_id,
                    "cycle": discharge_idx,
                    "norm_cycle": norm_cycle,
                    "capacity_ah": cap_ah,
                    "soh_pct": soh_pct,
                    "ic_index": ic_peak,
                    "v_peak": v_peak,
                    "ic_area": ic_area,
                    "q_cc_partial": q_cc_partial,
                    "t_cc_partial": t_cc_partial,
                    "v_slope": v_slope,
                    "q_cv": q_cv,
                    "cc_accessibility": cc_access,
                })

                if cell_id == "B0005" and discharge_idx in [5, 35, 70, 105, 135, 165]:
                    b0005_ic_snapshots.append((discharge_idx, soh_pct, dqdv.copy()))

        df_cell = pd.DataFrame(records)
        despike_cols = ["ic_index", "v_peak", "ic_area", "q_cc_partial", "t_cc_partial", "q_cv"]
        n_spiked = _causal_hampel_despike(df_cell, despike_cols)

        X = df_cell[NASA_FEATURE_NAMES].values.astype(np.float64)
        y = df_cell["soh_pct"].values.astype(np.float64)
        cycles_arr = df_cell["cycle"].values.astype(np.int32)
        cells_data[cell_id] = {
            "cell_id": cell_id,
            "cohort": "NASA_1C",
            "df": df_cell,
            "X": X,
            "y": y,
            "cycles": cycles_arr,
            "eol_threshold": 80.0,
            "n_ref": 200.0,
        }
        audit_rows.append({
            "cohort": "NASA_1C",
            "cell_id": cell_id,
            "raw_cycles": int(discharge_idx),
            "valid_cycles": int(len(df_cell)),
            "dropped_nonfinite_or_unpaired": int(skipped_discharges),
            "unpaired_initial": int(unpaired_initial),
            "invalid_prev_charge": int(invalid_prev_charge),
            "empty_prev_charge": int(empty_prev_charge),
            "missing_prev_charge": int(missing_prev_charge),
            "nan_capacity": int(nan_capacity),
            "raw_sample_nonfinite_pts": int(raw_nonfinite_pts),
            "causal_hampel_spikes_replaced": int(n_spiked),
            "soh_initial_pct": round(float(y[0]), 3),
            "soh_final_pct": round(float(y[-1]), 3),
        })

    if save_ic_curves_path is not None and len(b0005_ic_snapshots) > 0:
        np.savez(
            str(save_ic_curves_path),
            v_grid=v_grid,
            cycles=np.array([s[0] for s in b0005_ic_snapshots]),
            sohs=np.array([s[1] for s in b0005_ic_snapshots]),
            dqdv_curves=np.stack([s[2] for s in b0005_ic_snapshots], axis=0),
        )

    return cells_data, audit_rows


def _load_xjtu_cohort(
    cell_names: list[str],
    cohort_label: str,
    drop_inf_rows: bool = False,
) -> tuple[dict, list[dict]]:
    """
    Load XJTU 2C or 3C fast-cycled NCM523 18650 cells (nominal capacity 2.0 Ah).
    Preserves true physical cycle index. By default (`drop_inf_rows=False`), handles
    isolated non-finite `voltage entropy` (-Inf) entries strictly causally via
    backward-looking last-valid-observation carryover (forward-fill) so 100% of
    valid capacity & knee-zone cycles (including the 68 XJTU-2C knee-zone cycles
    with SOH <= 88%) are retained. Setting `drop_inf_rows=True` enables a
    listwise-deletion sensitivity check.
    EOL threshold = 85.0% SOH (crossed by all 23 2C and 3C cells).
    """
    cells_data = {}
    audit_rows = []
    raw_feature_map = {
        "voltage mean": "voltage_mean",
        "voltage std": "voltage_std",
        "voltage kurtosis": "voltage_kurtosis",
        "voltage skewness": "voltage_skewness",
        "CC Q": "cc_q",
        "CC charge time": "cc_charge_time",
        "voltage slope": "voltage_slope",
        "voltage entropy": "voltage_entropy",
        "current mean": "current_mean",
        "current std": "current_std",
        "current kurtosis": "current_kurtosis",
        "current skewness": "current_skewness",
        "CV Q": "cv_q",
        "CV charge time": "cv_charge_time",
        "current slope": "current_slope",
        "current entropy": "current_entropy",
    }

    for cell_id in cell_names:
        csv_path = XJTU_DIR / f"{cell_id}.csv"
        df_raw = pd.read_csv(csv_path)
        n_raw = len(df_raw)
        num_df = df_raw.select_dtypes(include=[np.number])
        n_nan_rows = int(num_df.isna().any(axis=1).sum())
        inf_mask_rows = np.isinf(num_df).any(axis=1).values
        n_inf_rows = int(inf_mask_rows.sum())
        soh_raw = (df_raw["capacity"].values / 2.0) * 100.0
        n_inf_knee = int((inf_mask_rows & (soh_raw <= 88.0)).sum())
        df_raw["cycle"] = np.arange(1, n_raw + 1, dtype=np.int32)

        if drop_inf_rows:
            df_clean = df_raw.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
            n_dropped = n_raw - len(df_clean)
            n_ffilled = 0
        else:
            # Drop only rows where capacity or non-entropy features are NaN/Inf;
            # causally forward-fill isolated non-finite `voltage entropy` (-Inf) entries.
            df_clean = df_raw.copy()
            ve_inf_mask = np.isinf(df_clean["voltage entropy"].values) | np.isnan(df_clean["voltage entropy"].values)
            df_clean["voltage entropy"] = (
                df_clean["voltage entropy"].replace([np.inf, -np.inf], np.nan).ffill()
            )
            # Only fill leading non-finite entries if present (verified 0 in XJTU data)
            if df_clean["voltage entropy"].isna().any():
                df_clean["voltage entropy"] = df_clean["voltage entropy"].fillna(0.0)
            df_clean = df_clean.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
            n_dropped = n_raw - len(df_clean)
            n_ffilled = int(ve_inf_mask.sum())

        df_clean = df_clean.rename(columns=raw_feature_map)

        n_spiked = _causal_hampel_despike(df_clean, list(raw_feature_map.values()))

        cc_q_pos = np.clip(df_clean["cc_q"].values, 1e-4, None)
        cv_q_pos = np.clip(df_clean["cv_q"].values, 0.0, None)
        df_clean["ic_index"] = cc_q_pos / (cc_q_pos + cv_q_pos + 1e-6)
        df_clean["norm_cycle"] = df_clean["cycle"].values / 400.0
        df_clean["capacity_ah"] = df_clean["capacity"].values
        df_clean["soh_pct"] = (df_clean["capacity_ah"].values / 2.0) * 100.0
        df_clean["dataset"] = "XJTU"
        df_clean["cohort"] = cohort_label
        df_clean["cell_id"] = cell_id

        X = df_clean[XJTU_FEATURE_NAMES].values.astype(np.float64)
        y = df_clean["soh_pct"].values.astype(np.float64)
        cycles_arr = df_clean["cycle"].values.astype(np.int32)

        cells_data[cell_id] = {
            "cell_id": cell_id,
            "cohort": cohort_label,
            "df": df_clean,
            "X": X,
            "y": y,
            "cycles": cycles_arr,
            "eol_threshold": 85.0,
            "n_ref": 400.0,
        }
        audit_rows.append({
            "cohort": cohort_label,
            "cell_id": cell_id,
            "raw_cycles": int(n_raw),
            "valid_cycles": int(len(df_clean)),
            "dropped_nonfinite_or_unpaired": int(n_dropped),
            "nan_rows": int(n_nan_rows),
            "inf_rows": int(n_inf_rows),
            "inf_in_knee_zone": int(n_inf_knee),
            "inf_causally_ffilled": int(n_ffilled),
            "raw_sample_nonfinite_pts": int(n_inf_rows + n_nan_rows),
            "causal_hampel_spikes_replaced": int(n_spiked),
            "soh_initial_pct": round(float(y[0]), 3),
            "soh_final_pct": round(float(y[-1]), 3),
        })

    return cells_data, audit_rows


def load_all_datasets(
    results_dir: str | Path,
    drop_xjtu_inf: bool = False,
    export_audit: bool = True,
) -> tuple[dict, dict, dict]:
    """
    Ensure raw datasets are locally cached under `data/`, extract causal features
    for NASA (1C LCO), XJTU-2C (NCM523), and XJTU-3C (NCM523), and export both
    `results/processed_battery_features.csv` and `results/data_quality_audit.json`.
    """
    ensure_datasets_present()
    res_path = Path(results_dir)
    res_path.mkdir(parents=True, exist_ok=True)

    ic_npz_path = (res_path / "nasa_b0005_ic_curves.npz") if export_audit else None
    nasa, audit_nasa = extract_nasa_dataset(save_ic_curves_path=ic_npz_path)
    xjtu_2c, audit_2c = _load_xjtu_cohort(XJTU_2C_CELLS, "XJTU_2C", drop_inf_rows=drop_xjtu_inf)
    xjtu_3c, audit_3c = _load_xjtu_cohort(XJTU_3C_CELLS, "XJTU_3C", drop_inf_rows=drop_xjtu_inf)

    if not export_audit:
        return nasa, xjtu_2c, xjtu_3c

    all_audits = audit_nasa + audit_2c + audit_3c
    audit_summary = {
        "total_cells": len(all_audits),
        "total_raw_cycles": int(sum(r["raw_cycles"] for r in all_audits)),
        "total_valid_cycles": int(sum(r["valid_cycles"] for r in all_audits)),
        "total_dropped_nonfinite_cycles": int(sum(r["dropped_nonfinite_or_unpaired"] for r in all_audits)),
        "total_unpaired_initial": int(sum(r.get("unpaired_initial", 0) for r in all_audits)),
        "total_invalid_prev_charge": int(sum(r.get("invalid_prev_charge", 0) for r in all_audits)),
        "total_empty_prev_charge": int(sum(r.get("empty_prev_charge", 0) for r in all_audits)),
        "total_missing_prev_charge": int(sum(r.get("missing_prev_charge", 0) for r in all_audits)),
        "total_nan_capacity": int(sum(r.get("nan_capacity", 0) for r in all_audits)),
        "total_xjtu_nan_rows": int(sum(r.get("nan_rows", 0) for r in all_audits)),
        "total_xjtu_inf_rows": int(sum(r.get("inf_rows", 0) for r in all_audits)),
        "total_xjtu_inf_in_knee_zone": int(sum(r.get("inf_in_knee_zone", 0) for r in all_audits)),
        "total_xjtu_inf_causally_ffilled": int(sum(r.get("inf_causally_ffilled", 0) for r in all_audits)),
        "xjtu_inf_handling": "listwise_drop" if drop_xjtu_inf else "causal_ffill_voltage_entropy",
        "total_causal_hampel_spikes_replaced": int(sum(r["causal_hampel_spikes_replaced"] for r in all_audits)),
        "per_cell_audit": all_audits,
    }
    (res_path / "data_quality_audit.json").write_text(json.dumps(audit_summary, indent=2), encoding="utf-8")

    compact_rows = []
    for cohort_dict in (nasa, xjtu_2c, xjtu_3c):
        for cell_id, d in cohort_dict.items():
            df = d["df"]
            for idx in range(len(df)):
                row = df.iloc[idx]
                if row["dataset"] == "NASA":
                    compact_rows.append({
                        "dataset": "NASA",
                        "cohort": row["cohort"],
                        "cell_id": cell_id,
                        "cycle": int(row["cycle"]),
                        "norm_cycle": round(float(row["norm_cycle"]), 5),
                        "ic_index": round(float(row["ic_index"]), 5),
                        "q_cc": round(float(row["q_cc_partial"]), 5),
                        "t_cc_s": round(float(row["t_cc_partial"]), 3),
                        "v_slope": round(float(row["v_slope"]), 6),
                        "q_cv": round(float(row["q_cv"]), 5),
                        "aux_1_vpeak_or_vmean": round(float(row["v_peak"]), 5),
                        "aux_2_icarea_or_icurr": round(float(row["ic_area"]), 5),
                        "capacity_ah": round(float(row["capacity_ah"]), 5),
                        "soh_pct": round(float(row["soh_pct"]), 4),
                    })
                else:
                    compact_rows.append({
                        "dataset": "XJTU",
                        "cohort": row["cohort"],
                        "cell_id": cell_id,
                        "cycle": int(row["cycle"]),
                        "norm_cycle": round(float(row["norm_cycle"]), 5),
                        "ic_index": round(float(row["ic_index"]), 5),
                        "q_cc": round(float(row["cc_q"]), 5),
                        "t_cc_s": round(float(row["cc_charge_time"]), 3),
                        "v_slope": round(float(row["voltage_slope"]), 6),
                        "q_cv": round(float(row["cv_q"]), 5),
                        "aux_1_vpeak_or_vmean": round(float(row["voltage_mean"]), 5),
                        "aux_2_icarea_or_icurr": round(float(row["current_mean"]), 5),
                        "capacity_ah": round(float(row["capacity_ah"]), 5),
                        "soh_pct": round(float(row["soh_pct"]), 4),
                    })

    pd.DataFrame(compact_rows).to_csv(res_path / "processed_battery_features.csv", index=False)
    return nasa, xjtu_2c, xjtu_3c


if __name__ == "__main__":
    n_d, x2_d, x3_d = load_all_datasets(ROOT_DIR / "results")
    tot_c = sum(len(v["y"]) for d in (n_d, x2_d, x3_d) for v in d.values())
    print(f"Verified standalone datasets: NASA={len(n_d)} cells, XJTU_2C={len(x2_d)} cells, XJTU_3C={len(x3_d)} cells ({tot_c} cycles).")

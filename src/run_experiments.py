"""
Master Experimental Benchmark (v2), Comprehensive Unconfounded Ablations,
Multi-Seed Stability Check, XJTU-2C Inf-Handling Sensitivity Audit,
Multi-Subset Scarcity Sweep, and Statistical Significance Runner for Paper 01:
  Electrochemically Constrained Physics-Informed Residual Network with
  Locally-Weighted Split-Conformal Uncertainty Quantification (EC-PINN-UQ).

Author: Alamgir Md Abu Hanif
"""

from __future__ import annotations
import concurrent.futures as cf
import json
import os
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

os.environ["OMP_NUM_THREADS"] = "2"
os.environ["MKL_NUM_THREADS"] = "2"

from data_pipeline import load_all_datasets
from models import (
    CONF_LEVELS,
    ECPINNTrainer,
    HistGBRTrainer,
    SingleRegimePINNTrainer,
    BiLSTMTrainer,
    GPRTrainer,
    SVRTrainer,
    RidgeTrainer,
)

PRIMARY_SEED = 42
STABILITY_SEEDS = (42, 1024, 2026)


def first_crossing_cycle(cycles: np.ndarray, soh: np.ndarray, eol_thr: float) -> float:
    """Interpolate exact cycle where SOH trajectory first crosses `eol_thr`."""
    below = np.where(soh <= eol_thr)[0]
    if len(below) == 0:
        span_idx = max(0, len(soh) - 12)
        slope = min(-0.02, (soh[-1] - soh[span_idx]) / max(1.0, cycles[-1] - cycles[span_idx]))
        return float(cycles[-1] + (eol_thr - soh[-1]) / slope)
    idx = int(below[0])
    if idx == 0:
        return float(cycles[0])
    y0, y1 = float(soh[idx - 1]), float(soh[idx])
    c0, c1 = float(cycles[idx - 1]), float(cycles[idx])
    if abs(y1 - y0) < 1e-8:
        return c1
    frac = np.clip((eol_thr - y0) / (y1 - y0), 0.0, 1.0)
    return float(c0 + frac * (c1 - c0))


def compute_cell_metrics(
    cycles: np.ndarray,
    y_true: np.ndarray,
    y_pred: np.ndarray,
    iv_dict: dict[float, tuple[np.ndarray, np.ndarray]],
    eol_thr: float,
    tvr_pct: float = 0.0,
    tvr_phys_pct: float = 0.0,
) -> dict[str, float]:
    err = y_pred - y_true
    abs_err = np.abs(err)
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(abs_err))
    mape = float(np.mean(abs_err / np.maximum(y_true, 1.0)) * 100.0)
    ss_tot = float(np.sum((y_true - np.mean(y_true)) ** 2))
    r2 = float(1.0 - np.sum(err ** 2) / max(ss_tot, 1e-8))

    knee_mask = y_true <= 88.0
    if np.sum(knee_mask) >= 3:
        knee_rmse = float(np.sqrt(np.mean(err[knee_mask] ** 2)))
    else:
        tail = max(3, len(y_true) // 4)
        knee_rmse = float(np.sqrt(np.mean(err[-tail:] ** 2)))

    eol_true = first_crossing_cycle(cycles, y_true, eol_thr)
    eol_pred = first_crossing_cycle(cycles, y_pred, eol_thr)
    rul_ae = float(abs(eol_pred - eol_true))

    lo95, hi95 = iv_dict[0.95]
    width95 = np.maximum(hi95 - lo95, 0.0)
    picp95 = float(np.mean((y_true >= lo95) & (y_true <= hi95)) * 100.0)
    mpiw95 = float(np.mean(width95))

    early_mask = y_true > 92.0
    mpiw_early = float(np.mean(width95[early_mask])) if np.sum(early_mask) >= 3 else float(np.mean(width95[: max(3, len(width95) // 4)]))
    mpiw_knee = float(np.mean(width95[knee_mask])) if np.sum(knee_mask) >= 3 else float(np.mean(width95[-max(3, len(width95) // 4) :]))

    alpha = 0.05
    under_pen = (2.0 / alpha) * np.maximum(lo95 - y_true, 0.0)
    over_pen = (2.0 / alpha) * np.maximum(y_true - hi95, 0.0)
    is95 = float(np.mean(width95 + under_pen + over_pen))

    eol_lo = first_crossing_cycle(cycles, lo95, eol_thr)
    eol_hi = first_crossing_cycle(cycles, hi95, eol_thr)
    rul_covered_95 = float(1.0 if (min(eol_lo, eol_hi) <= eol_true <= max(eol_lo, eol_hi)) else 0.0)

    out = {
        "RMSE_pct": rmse,
        "MAE_pct": mae,
        "MAPE_pct": mape,
        "R2": r2,
        "Knee_RMSE_pct": knee_rmse,
        "RUL_AE_cycles": rul_ae,
        "TVR_pct": float(tvr_pct),
        "TVR_phys_pct": float(tvr_phys_pct),
        "PICP_95_pct": picp95,
        "MPIW_95_pct": mpiw95,
        "MPIW_Early_pct": mpiw_early,
        "MPIW_Knee_pct": mpiw_knee,
        "IS_95_pct": is95,
        "RUL_95_Covered": rul_covered_95,
    }
    for conf in CONF_LEVELS:
        lo_c, hi_c = iv_dict[conf]
        out[f"cov_{int(round(conf * 100))}"] = float(np.mean((y_true >= lo_c) & (y_true <= hi_c)) * 100.0)
    return out


def bootstrap_ci95(values: np.ndarray, n_boot: int = 10_000, seed: int = 2026) -> tuple[float, float]:
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(values), size=(n_boot, len(values)))
    means = np.mean(values[idx], axis=1)
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


def holm_bonferroni(p_dict: dict[str, float]) -> dict[str, float]:
    sorted_items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(sorted_items)
    adj = {}
    running_max = 0.0
    for rank, (k, p) in enumerate(sorted_items):
        p_corr = min(1.0, p * (m - rank))
        running_max = max(running_max, p_corr)
        adj[k] = float(running_max)
    return {k: adj[k] for k in p_dict.keys()}


def safe_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    if np.allclose(a, b, atol=1e-12):
        return 1.0
    try:
        return float(wilcoxon(a, b)[1])
    except ValueError:
        return 1.0


def build_folds(cohort_dict: dict, n_folds: int) -> list[tuple[list[str], list[str]]]:
    keys = list(cohort_dict.keys())
    splits = np.array_split(np.arange(len(keys)), n_folds)
    folds = []
    for sp in splits:
        test_ids = [keys[i] for i in sp]
        train_ids = [keys[i] for i in range(len(keys)) if i not in sp]
        folds.append((train_ids, test_ids))
    return folds


def _run_one_fold(args: tuple) -> dict:
    """Worker executing all models, ablations, and multi-seed checks on a single CV fold."""
    import torch
    torch.set_num_threads(2)

    cohort_name, f_idx, te_ids, src_cells, tst_cells = args
    n_te = len(tst_cells)
    rows = []
    seed_rows = []
    traj = {}

    def _rec(m_name, seed_val, out_list, dt_s, iv_key="intervals"):
        for i_c, cid in enumerate(te_ids):
            tc = tst_cells[i_c]
            iv_dict = out_list[i_c][iv_key]
            m_res = compute_cell_metrics(
                tc["cycles"], tc["y"], out_list[i_c]["y_pred"], iv_dict, tc["eol_threshold"],
                tvr_pct=out_list[i_c]["tvr_pct"],
                tvr_phys_pct=out_list[i_c]["tvr_phys_pct"],
            )
            rec = {
                "cohort": cohort_name,
                "cell_id": cid,
                "model": m_name,
                "seed": seed_val,
                "train_time_s": round(dt_s, 3),
                **m_res,
            }
            if seed_val == PRIMARY_SEED:
                rows.append(rec)
            if m_name in ("EC-PINN-UQ (Proposed)", "Single-Regime PINN", "BiLSTM"):
                seed_rows.append(rec)

    # 1. Proposed EC-PINN-UQ (3 seeds; primary seed=42 also emits Homo-CP ablation & trajectories)
    out_ec_primary = None
    learned_p = None
    for sd in STABILITY_SEEDS:
        t0 = time.perf_counter()
        ec_mdl = ECPINNTrainer(seed=sd + f_idx)
        out_ec = ec_mdl.fit_and_predict_fold(src_cells, tst_cells)
        dt_ec = (time.perf_counter() - t0) / n_te
        _rec("EC-PINN-UQ (Proposed)", sd, out_ec, dt_ec, iv_key="intervals_adaptive")
        if sd == PRIMARY_SEED:
            out_ec_primary = out_ec
            learned_p = out_ec[0]["learned_params"]
            _rec("w/o Adaptive Conformal", sd, out_ec, dt_ec, iv_key="intervals_homo")

    # 2. Comprehensive Unconfounded Ablations of EC-PINN-UQ (strictly identical hyperparameters)
    ablation_specs = [
        ("w/o Two-Regime ODE", dict(use_ode_prior=False, use_knee_ode=False)),
        ("w/o Knee-Regime ODE", dict(use_knee_ode=False)),
        ("w/o IC-Physics Deriv.", dict(use_ic_deriv=False)),
        ("w/o Nystrom RBF", dict(use_rbf=False)),
        ("w/o IRLS Warm-Start", dict(use_irls=False)),
        ("w/o Gated SiLU", dict(use_silu=False)),
        ("w/o Ensemble Blend", dict(use_ensemble=False)),
    ]
    for abl_name, kw in ablation_specs:
        t0 = time.perf_counter()
        mdl = ECPINNTrainer(seed=PRIMARY_SEED + f_idx, **kw)
        out_a = mdl.fit_and_predict_fold(src_cells, tst_cells)
        dt_a = (time.perf_counter() - t0) / n_te
        _rec(abl_name, PRIMARY_SEED, out_a, dt_a, iv_key="intervals_adaptive")

    # 3. Single-Regime PINN (minibatch AdamW, 80 epochs, total derivative; 3 seeds)
    out_sr_primary = None
    for sd in STABILITY_SEEDS:
        t0 = time.perf_counter()
        sr_mdl = SingleRegimePINNTrainer(epochs=80, batch_size=128, lr=3.0e-3, seed=sd + f_idx)
        out_sr = sr_mdl.fit_and_predict_fold(src_cells, tst_cells)
        dt_sr = (time.perf_counter() - t0) / n_te
        _rec("Single-Regime PINN", sd, out_sr, dt_sr, iv_key="intervals")
        if sd == PRIMARY_SEED:
            out_sr_primary = out_sr

    # 4. BiLSTM (minibatch AdamW, 60 epochs; 3 seeds)
    out_lstm_primary = None
    for sd in STABILITY_SEEDS:
        t0 = time.perf_counter()
        lstm_mdl = BiLSTMTrainer(window=8, epochs=60, batch_size=128, lr=3.0e-3, seed=sd + f_idx)
        out_lstm = lstm_mdl.fit_and_predict_fold(src_cells, tst_cells)
        dt_lstm = (time.perf_counter() - t0) / n_te
        _rec("BiLSTM", sd, out_lstm, dt_lstm, iv_key="intervals")
        if sd == PRIMARY_SEED:
            out_lstm_primary = out_lstm

    # 5. Deterministic/Kernel/Tree Baselines (primary seed)
    t0 = time.perf_counter()
    gpr_mdl = GPRTrainer(max_train_samples=600, max_cal_samples=400, seed=PRIMARY_SEED + f_idx)
    out_gpr = gpr_mdl.fit_and_predict_fold(src_cells, tst_cells, compute_split_cp=True)
    dt_gpr = (time.perf_counter() - t0) / n_te
    _rec("GPR", PRIMARY_SEED, out_gpr, dt_gpr, iv_key="intervals")
    _rec("GPR (Split-CP)", PRIMARY_SEED, out_gpr, dt_gpr, iv_key="intervals_cp")

    t0 = time.perf_counter()
    svr_mdl = SVRTrainer(C=5.0, epsilon=0.20)
    out_svr = svr_mdl.fit_and_predict_fold(src_cells, tst_cells)
    dt_svr = (time.perf_counter() - t0) / n_te
    _rec("SVR", PRIMARY_SEED, out_svr, dt_svr, iv_key="intervals")
    _rec("SVR (Adaptive CP)", PRIMARY_SEED, out_svr, dt_svr, iv_key="intervals_adaptive")

    t0 = time.perf_counter()
    gbr_mdl = HistGBRTrainer(max_iter=250, learning_rate=0.05, max_depth=4, seed=PRIMARY_SEED + f_idx)
    out_gbr = gbr_mdl.fit_and_predict_fold(src_cells, tst_cells)
    dt_gbr = (time.perf_counter() - t0) / n_te
    _rec("HistGBR", PRIMARY_SEED, out_gbr, dt_gbr, iv_key="intervals")

    t0 = time.perf_counter()
    ridge_mdl = RidgeTrainer(alpha=2.0)
    out_ridge = ridge_mdl.fit_and_predict_fold(src_cells, tst_cells)
    dt_ridge = (time.perf_counter() - t0) / n_te
    _rec("Ridge", PRIMARY_SEED, out_ridge, dt_ridge, iv_key="intervals")

    for i_c, cid in enumerate(te_ids):
        if cohort_name == "NASA_1C" or cid in ("2C_battery-1", "2C_battery-4", "3C_battery-2", "3C_battery-6"):
            safe_id = cid.replace("-", "_")
            tc = tst_cells[i_c]
            traj[f"{safe_id}_cycles"] = tc["cycles"]
            traj[f"{safe_id}_y_true"] = tc["y"]
            traj[f"{safe_id}_ic_index"] = tc["X"][:, 0]
            traj[f"{safe_id}_pred_ec"] = out_ec_primary[i_c]["y_pred"]
            traj[f"{safe_id}_lo95_ec"] = out_ec_primary[i_c]["intervals_adaptive"][0.95][0]
            traj[f"{safe_id}_hi95_ec"] = out_ec_primary[i_c]["intervals_adaptive"][0.95][1]
            traj[f"{safe_id}_lo95_homo"] = out_ec_primary[i_c]["intervals_homo"][0.95][0]
            traj[f"{safe_id}_hi95_homo"] = out_ec_primary[i_c]["intervals_homo"][0.95][1]
            traj[f"{safe_id}_pred_sr"] = out_sr_primary[i_c]["y_pred"]
            traj[f"{safe_id}_pred_lstm"] = out_lstm_primary[i_c]["y_pred"]
            traj[f"{safe_id}_pred_gpr"] = out_gpr[i_c]["y_pred"]
            traj[f"{safe_id}_lo95_gpr"] = out_gpr[i_c]["intervals"][0.95][0]
            traj[f"{safe_id}_hi95_gpr"] = out_gpr[i_c]["intervals"][0.95][1]
            traj[f"{safe_id}_pred_svr"] = out_svr[i_c]["y_pred"]
            traj[f"{safe_id}_pred_gbr"] = out_gbr[i_c]["y_pred"]

    return {
        "cohort_name": cohort_name,
        "f_idx": f_idx,
        "te_ids": te_ids,
        "rows": rows,
        "seed_rows": seed_rows,
        "traj": traj,
        "learned_params": learned_p,
    }


def _run_scarcity_task(args: tuple) -> dict:
    import torch
    torch.set_num_threads(2)
    frac, n_src, m_name, subset_lists, heldout_test_cells = args
    rep_rmses, rep_knees = [], []
    for r_idx, sub_src in enumerate(subset_lists):
        sd = 77 + r_idx
        if m_name == "EC-PINN-UQ (Proposed)":
            trainer = ECPINNTrainer(seed=sd)
        elif m_name == "Single-Regime PINN":
            trainer = SingleRegimePINNTrainer(epochs=80, batch_size=128, lr=3.0e-3, seed=sd)
        elif m_name == "BiLSTM":
            trainer = BiLSTMTrainer(window=8, epochs=60, batch_size=128, lr=3.0e-3, seed=sd)
        elif m_name == "SVR":
            trainer = SVRTrainer(C=5.0, epsilon=0.20)
        elif m_name == "GPR":
            trainer = GPRTrainer(max_train_samples=600, max_cal_samples=400, seed=sd)
        elif m_name == "HistGBR":
            trainer = HistGBRTrainer(max_iter=250, learning_rate=0.05, max_depth=4, seed=sd)
        else:
            raise ValueError(m_name)
        outs = trainer.fit_and_predict_fold(sub_src, heldout_test_cells)
        c_rmses, c_knees = [], []
        for ic_idx, tc in enumerate(heldout_test_cells):
            ivs = outs[ic_idx].get("intervals_adaptive", outs[ic_idx].get("intervals"))
            cm = compute_cell_metrics(tc["cycles"], tc["y"], outs[ic_idx]["y_pred"], ivs, tc["eol_threshold"])
            c_rmses.append(cm["RMSE_pct"])
            c_knees.append(cm["Knee_RMSE_pct"])
        rep_rmses.append(float(np.mean(c_rmses)))
        rep_knees.append(float(np.mean(c_knees)))
    return {
        "fraction": frac,
        "n_source_cells": n_src,
        "n_subsets": len(subset_lists),
        "model": m_name,
        "RMSE_pct": float(np.mean(rep_rmses)),
        "RMSE_std_pct": float(np.std(rep_rmses, ddof=0)),
        "Knee_RMSE_pct": float(np.mean(rep_knees)),
        "Knee_RMSE_std_pct": float(np.std(rep_knees, ddof=0)),
    }


def _run_x2c_drop_fold(args: tuple) -> list[dict]:
    import torch
    torch.set_num_threads(2)
    f_idx, te_ids, src_cells, tst_cells = args
    mdl = ECPINNTrainer(seed=PRIMARY_SEED + f_idx)
    outs = mdl.fit_and_predict_fold(src_cells, tst_cells)
    res = []
    for i_c, cid in enumerate(te_ids):
        tc = tst_cells[i_c]
        cm = compute_cell_metrics(
            tc["cycles"], tc["y"], outs[i_c]["y_pred"], outs[i_c]["intervals_adaptive"], tc["eol_threshold"],
            tvr_pct=outs[i_c]["tvr_pct"], tvr_phys_pct=outs[i_c]["tvr_phys_pct"],
        )
        res.append({"cell_id": cid, **cm})
    return res


def main() -> None:
    t_start = time.perf_counter()
    root = Path(__file__).resolve().parent.parent
    res_dir = root / "results"
    res_dir.mkdir(parents=True, exist_ok=True)

    print("=== 1. Loading Standalone Causal NASA PCoE & XJTU (2C, 3C) Datasets (causal ffill for -Inf voltage entropy) ===", flush=True)
    nasa, xjtu_2c, xjtu_3c = load_all_datasets(res_dir, drop_xjtu_inf=False, export_audit=True)
    tot_c = sum(len(v["y"]) for d in (nasa, xjtu_2c, xjtu_3c) for v in d.values())
    print(f"Loaded NASA ({len(nasa)} cells, {sum(len(v['y']) for v in nasa.values())} cyc), "
          f"XJTU-2C ({len(xjtu_2c)} cells, {sum(len(v['y']) for v in xjtu_2c.values())} cyc), "
          f"XJTU-3C ({len(xjtu_3c)} cells, {sum(len(v['y']) for v in xjtu_3c.values())} cyc) -> Total {tot_c} cycles.", flush=True)

    cohorts = [
        ("NASA_1C", nasa, 4),
        ("XJTU_2C", xjtu_2c, 4),
        ("XJTU_3C", xjtu_3c, 5),
    ]
    fold_tasks = []
    for cohort_name, cdict, n_folds in cohorts:
        for f_idx, (tr_ids, te_ids) in enumerate(build_folds(cdict, n_folds)):
            fold_tasks.append((cohort_name, f_idx, te_ids, [cdict[cid] for cid in tr_ids], [cdict[cid] for cid in te_ids]))

    print(f"\n=== 2. Running {len(fold_tasks)} Cross-Cell Folds (4 parallel workers) ===", flush=True)
    fold_outputs = []
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        futs = [ex.submit(_run_one_fold, task) for task in fold_tasks]
        for fut in cf.as_completed(futs):
            out = fut.result()
            fold_outputs.append(out)
            print(f"  Completed {out['cohort_name']} fold {out['f_idx'] + 1} ({out['te_ids']}) [elapsed {time.perf_counter()-t_start:.1f}s]", flush=True)

    fold_outputs.sort(key=lambda d: (["NASA_1C", "XJTU_2C", "XJTU_3C"].index(d["cohort_name"]), d["f_idx"]))
    cell_rows = []
    seed_rows = []
    traj_store: dict[str, np.ndarray] = {}
    learned_ode_params: dict[str, list[dict[str, float]]] = {"NASA_1C": [], "XJTU_2C": [], "XJTU_3C": []}
    for fo in fold_outputs:
        cell_rows.extend(fo["rows"])
        seed_rows.extend(fo["seed_rows"])
        traj_store.update(fo["traj"])
        learned_ode_params[fo["cohort_name"]].append(fo["learned_params"])

    df_cells = pd.DataFrame(cell_rows)
    df_cells.to_csv(res_dir / "cell_level_metrics.csv", index=False)
    df_seeds = pd.DataFrame(seed_rows)
    df_seeds.to_csv(res_dir / "multi_seed_metrics.csv", index=False)

    # === 3. Sensitivity Check: XJTU_2C listwise-drop (2,969 cyc) vs causal ffill (3,120 cyc) ===
    print("\n=== 3. Running XJTU-2C -Inf Handling Sensitivity Check (listwise drop vs causal ffill) ===", flush=True)
    _, xjtu_2c_drop, _ = load_all_datasets(res_dir, drop_xjtu_inf=True, export_audit=False)
    drop_tasks = [
        (f_idx, te_ids, [xjtu_2c_drop[cid] for cid in tr_ids], [xjtu_2c_drop[cid] for cid in te_ids])
        for f_idx, (tr_ids, te_ids) in enumerate(build_folds(xjtu_2c_drop, 4))
    ]
    drop_rows = []
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_run_x2c_drop_fold, drop_tasks):
            drop_rows.extend(res)
    df_drop = pd.DataFrame(drop_rows)
    df_ffill_2c = df_cells[(df_cells["cohort"] == "XJTU_2C") & (df_cells["model"] == "EC-PINN-UQ (Proposed)")]
    x2c_inf_sensitivity = {
        "causal_ffill_3120_cyc": {
            "n_cycles": int(sum(len(v["y"]) for v in xjtu_2c.values())),
            "RMSE_pct_mean": round(float(df_ffill_2c["RMSE_pct"].mean()), 4),
            "Knee_RMSE_pct_mean": round(float(df_ffill_2c["Knee_RMSE_pct"].mean()), 4),
            "RUL_AE_cycles_mean": round(float(df_ffill_2c["RUL_AE_cycles"].mean()), 4),
            "PICP_95_pct_mean": round(float(df_ffill_2c["PICP_95_pct"].mean()), 4),
            "IS_95_pct_mean": round(float(df_ffill_2c["IS_95_pct"].mean()), 4),
        },
        "listwise_drop_2969_cyc": {
            "n_cycles": int(sum(len(v["y"]) for v in xjtu_2c_drop.values())),
            "RMSE_pct_mean": round(float(df_drop["RMSE_pct"].mean()), 4),
            "Knee_RMSE_pct_mean": round(float(df_drop["Knee_RMSE_pct"].mean()), 4),
            "RUL_AE_cycles_mean": round(float(df_drop["RUL_AE_cycles"].mean()), 4),
            "PICP_95_pct_mean": round(float(df_drop["PICP_95_pct"].mean()), 4),
            "IS_95_pct_mean": round(float(df_drop["IS_95_pct"].mean()), 4),
        },
    }
    print("  Sensitivity:", x2c_inf_sensitivity, flush=True)

    # === 4. Multi-Subset Stratified Small-Sample Scarcity Sweep on XJTU_3C ===
    print("\n=== 4. Running Multi-Subset Small-Sample Scarcity Sweep on XJTU_3C ===", flush=True)
    all_3c_keys = list(xjtu_3c.keys())
    src_pool_keys = all_3c_keys[:12]
    heldout_test_cells = [xjtu_3c[k] for k in all_3c_keys[12:]]
    fractions = [(0.25, 3), (0.50, 6), (0.75, 9), (1.00, 12)]
    scarcity_models = ["EC-PINN-UQ (Proposed)", "Single-Regime PINN", "BiLSTM", "HistGBR", "SVR", "GPR"]
    scarcity_tasks = []
    for frac, n_src in fractions:
        n_repeats = 4 if n_src < 12 else 1
        subset_lists = []
        for r_idx in range(n_repeats):
            shifted = np.roll(np.arange(12), -3 * r_idx)[:n_src]
            subset_lists.append([xjtu_3c[src_pool_keys[i]] for i in shifted])
        for m_name in scarcity_models:
            scarcity_tasks.append((frac, n_src, m_name, subset_lists, heldout_test_cells))

    scarcity_results = []
    with cf.ProcessPoolExecutor(max_workers=4) as ex:
        for res in ex.map(_run_scarcity_task, scarcity_tasks):
            scarcity_results.append(res)
            print(
                f"  Frac={int(res['fraction']*100):3d}% ({res['n_source_cells']:2d} cells, R={res['n_subsets']}) | "
                f"{res['model']:24s} | RMSE={res['RMSE_pct']:.3f}+/-{res['RMSE_std_pct']:.3f}% | Knee={res['Knee_RMSE_pct']:.3f}%",
                flush=True,
            )
    pd.DataFrame(scarcity_results).to_csv(res_dir / "scarcity_sensitivity.csv", index=False)

    # === 5. Aggregate Summaries, Multi-Seed Stability, Bootstrap CIs & Holm-Wilcoxon ===
    metric_cols = [
        "RMSE_pct", "MAE_pct", "MAPE_pct", "R2", "Knee_RMSE_pct", "RUL_AE_cycles",
        "TVR_pct", "TVR_phys_pct", "PICP_95_pct", "MPIW_95_pct", "MPIW_Early_pct",
        "MPIW_Knee_pct", "IS_95_pct", "RUL_95_Covered", "train_time_s",
    ]
    summary_by_cohort = {}
    for cohort_name in ["NASA_1C", "XJTU_2C", "XJTU_3C"]:
        sub = df_cells[df_cells["cohort"] == cohort_name]
        summary_by_cohort[cohort_name] = {}
        for m_name, grp in sub.groupby("model", sort=False):
            entry = {}
            for mc in metric_cols:
                entry[f"{mc}_mean"] = round(float(grp[mc].mean()), 4)
                entry[f"{mc}_std"] = round(float(grp[mc].std(ddof=0)), 4)
            summary_by_cohort[cohort_name][m_name] = entry

    overall_summary = {}
    for m_name, grp in df_cells.groupby("model", sort=False):
        entry = {}
        for mc in metric_cols:
            vals = grp[mc].values.astype(np.float64)
            entry[f"{mc}_mean"] = round(float(np.mean(vals)), 4)
            entry[f"{mc}_std"] = round(float(np.std(vals, ddof=0)), 4)
        entry["RMSE_ci95"] = list(bootstrap_ci95(grp["RMSE_pct"].values))
        entry["Knee_RMSE_ci95"] = list(bootstrap_ci95(grp["Knee_RMSE_pct"].values))
        entry["IS_95_ci95"] = list(bootstrap_ci95(grp["IS_95_pct"].values))
        entry["calibration_curve_pct"] = {
            f"{conf:.2f}": round(float(grp[f"cov_{int(round(conf * 100))}"].mean()), 3)
            for conf in CONF_LEVELS
        }
        overall_summary[m_name] = entry

    # Multi-seed stability summary (mean and std across 3 seeds of the 27-cell mean)
    multi_seed_summary = {}
    for m_name, grp in df_seeds.groupby("model", sort=False):
        per_seed = grp.groupby("seed")[["RMSE_pct", "Knee_RMSE_pct", "RUL_AE_cycles", "TVR_pct", "TVR_phys_pct", "PICP_95_pct", "MPIW_95_pct", "IS_95_pct"]].mean()
        multi_seed_summary[m_name] = {
            col: {
                "mean": round(float(per_seed[col].mean()), 4),
                "std": round(float(per_seed[col].std(ddof=0)), 4),
                "per_seed": {str(int(s)): round(float(v), 4) for s, v in per_seed[col].items()},
            }
            for col in per_seed.columns
        }

    # Paired Wilcoxon signed-rank tests vs EC-PINN-UQ across all 27 cells
    ec_df = df_cells[df_cells["model"] == "EC-PINN-UQ (Proposed)"].sort_values("cell_id")
    ec_rmse = ec_df["RMSE_pct"].values
    ec_knee = ec_df["Knee_RMSE_pct"].values
    ec_is95 = ec_df["IS_95_pct"].values
    ec_tvr = ec_df["TVR_pct"].values
    ec_tvr_p = ec_df["TVR_phys_pct"].values

    comp_models = [
        "Ridge", "HistGBR", "GPR", "SVR", "BiLSTM", "Single-Regime PINN",
        "w/o Two-Regime ODE", "w/o Knee-Regime ODE", "w/o IC-Physics Deriv.",
        "w/o Nystrom RBF", "w/o IRLS Warm-Start", "w/o Gated SiLU", "w/o Ensemble Blend",
    ]
    w_rmse, w_knee, w_is95, w_tvr, w_tvrp = {}, {}, {}, {}, {}
    for b_name in comp_models:
        b_df = df_cells[df_cells["model"] == b_name].sort_values("cell_id")
        w_rmse[b_name] = safe_wilcoxon(ec_rmse, b_df["RMSE_pct"].values)
        w_knee[b_name] = safe_wilcoxon(ec_knee, b_df["Knee_RMSE_pct"].values)
        w_is95[b_name] = safe_wilcoxon(ec_is95, b_df["IS_95_pct"].values)
        w_tvr[b_name] = safe_wilcoxon(ec_tvr, b_df["TVR_pct"].values)
        w_tvrp[b_name] = safe_wilcoxon(ec_tvr_p, b_df["TVR_phys_pct"].values)

    for uq_comp in ("w/o Adaptive Conformal", "GPR (Split-CP)", "SVR (Adaptive CP)"):
        u_df = df_cells[df_cells["model"] == uq_comp].sort_values("cell_id")
        w_is95[uq_comp] = safe_wilcoxon(ec_is95, u_df["IS_95_pct"].values)

    # Cohort-aggregated learned ODE parameters
    ode_summary_by_cohort = {
        ch_key: {
            k: {
                "mean": round(float(np.mean([p[k] for p in plist])), 4),
                "std": round(float(np.std([p[k] for p in plist], ddof=0)), 4),
            }
            for k in plist[0].keys()
        }
        for ch_key, plist in learned_ode_params.items()
    }

    # Complexity & latency profile (D=18, K_oof=4)
    import torch
    from models import ECPINNNet
    torch.set_num_threads(4)
    bench_net = ECPINNNet(input_dim=18, y_mu=90.0, y_sd=4.0, hidden_dim=48, num_blocks=2, use_knee=True, n_rbf=280).eval()
    sub_nets = [ECPINNNet(input_dim=18, y_mu=90.0, y_sd=4.0, hidden_dim=48, num_blocks=2, use_knee=True, n_rbf=280).eval() for _ in range(4)]
    all_params = int(sum(p.numel() for p in bench_net.parameters()))
    unc_params = int(sum(p.numel() for p in bench_net.unc_head.parameters()))
    pt_params = all_params - unc_params
    rbf_centers_floats = int(bench_net.rbf_centers.numel())
    kcc_floats = int(bench_net.K_cc.numel())
    scalar_buf_floats = 5
    single_pt_floats = pt_params + rbf_centers_floats + scalar_buf_floats
    single_total_floats = all_params + rbf_centers_floats + scalar_buf_floats
    k_oof_ncm = 4
    z_ref_floats_per_sub = 160 * 18
    ens_pt_floats = (1 + k_oof_ncm) * single_pt_floats
    ens_uq_floats = ens_pt_floats + k_oof_ncm * (unc_params + z_ref_floats_per_sub)

    z1 = torch.randn(1, 18)
    z256 = torch.randn(256, 18)
    with torch.no_grad():
        for _ in range(20):
            _ = bench_net(z1)
            _ = bench_net(z256)
        t0 = time.perf_counter()
        for _ in range(200):
            _ = bench_net(z1)
        single_b1_ms = (time.perf_counter() - t0) / 200.0 * 1000.0
        t0 = time.perf_counter()
        for _ in range(50):
            _ = bench_net(z256)
        single_b256_per_cycle_ms = (time.perf_counter() - t0) / (50.0 * 256.0) * 1000.0
        for _ in range(10):
            _ = bench_net(z1)
            for sn in sub_nets:
                _ = sn(z1)
        t0 = time.perf_counter()
        for _ in range(100):
            _ = bench_net(z1)
            for sn in sub_nets:
                _ = sn(z1)
        ens_b1_ms = (time.perf_counter() - t0) / 100.0 * 1000.0
        t0 = time.perf_counter()
        for _ in range(30):
            _ = bench_net(z256)
            for sn in sub_nets:
                _ = sn(z256)
        ens_b256_per_cycle_ms = (time.perf_counter() - t0) / (30.0 * 256.0) * 1000.0

    complexity_profile = {
        "input_dim": 18,
        "k_oof_ncm": k_oof_ncm,
        "single_net_pt_params": pt_params,
        "single_net_unc_params": unc_params,
        "single_net_rbf_centers_floats": rbf_centers_floats,
        "single_net_scalar_buf_floats": scalar_buf_floats,
        "single_net_train_only_kcc_floats": kcc_floats,
        "single_net_pt_floats": single_pt_floats,
        "single_net_pt_kb": round(single_pt_floats * 4 / 1000.0, 2),
        "single_net_total_floats": single_total_floats,
        "single_net_total_kb": round(single_total_floats * 4 / 1000.0, 2),
        "z_ref_floats_per_sub": z_ref_floats_per_sub,
        "ensemble_pt_floats": ens_pt_floats,
        "ensemble_pt_kb": round(ens_pt_floats * 4 / 1000.0, 2),
        "ensemble_uq_floats": ens_uq_floats,
        "ensemble_uq_kb": round(ens_uq_floats * 4 / 1000.0, 2),
        "single_b1_ms": round(single_b1_ms, 3),
        "single_b256_per_cycle_ms": round(single_b256_per_cycle_ms, 4),
        "ensemble_pt_b1_ms": round(ens_b1_ms, 3),
        "ensemble_pt_b256_per_cycle_ms": round(ens_b256_per_cycle_ms, 4),
    }

    total_wall_s = time.perf_counter() - t_start
    metrics_json = {
        "author": "Alamgir Md Abu Hanif",
        "version": "v2_rigorous_audit_upgrade",
        "primary_seed": PRIMARY_SEED,
        "stability_seeds": list(STABILITY_SEEDS),
        "total_cells_evaluated": int(df_cells["cell_id"].nunique()),
        "cohorts": {"NASA_1C": 4, "XJTU_2C": 8, "XJTU_3C": 15},
        "benchmark_wall_time_s": round(total_wall_s, 2),
        "summary_by_cohort": summary_by_cohort,
        "overall_27_cells": overall_summary,
        "multi_seed_stability": multi_seed_summary,
        "xjtu_2c_inf_sensitivity": x2c_inf_sensitivity,
        "wilcoxon_p_values_vs_proposed": w_rmse,
        "wilcoxon_holm_adjusted_rmse": holm_bonferroni(w_rmse),
        "wilcoxon_knee_p_values": w_knee,
        "wilcoxon_holm_adjusted_knee": holm_bonferroni(w_knee),
        "wilcoxon_is95_p_values": w_is95,
        "wilcoxon_holm_adjusted_is95": holm_bonferroni(w_is95),
        "wilcoxon_tvr_p_values": w_tvr,
        "wilcoxon_holm_adjusted_tvr": holm_bonferroni(w_tvr),
        "wilcoxon_tvr_phys_p_values": w_tvrp,
        "wilcoxon_holm_adjusted_tvr_phys": holm_bonferroni(w_tvrp),
        "learned_ode_parameters": learned_ode_params,
        "learned_ode_summary_by_cohort": ode_summary_by_cohort,
        "small_sample_scarcity_xjtu3c": scarcity_results,
        "complexity_profile": complexity_profile,
    }

    (res_dir / "metrics.json").write_text(json.dumps(metrics_json, indent=2), encoding="utf-8")
    np.savez_compressed(res_dir / "predictions_cache.npz", **traj_store)

    print(f"\nALL PAPER 01 v2 EXPERIMENTS COMPLETED in {total_wall_s:.1f} s.", flush=True)
    for m_name, st in overall_summary.items():
        print(
            f"  [27-Cell] {m_name:24s} | RMSE={st['RMSE_pct_mean']:.3f}% | "
            f"Knee={st['Knee_RMSE_pct_mean']:.3f}% | RUL={st['RUL_AE_cycles_mean']:.1f} | "
            f"TVR={st['TVR_pct_mean']:.1f}% (phys={st['TVR_phys_pct_mean']:.1f}%) | "
            f"PICP={st['PICP_95_pct_mean']:.1f}% MPIW={st['MPIW_95_pct_mean']:.2f}% IS95={st['IS_95_pct_mean']:.2f}%",
            flush=True,
        )
    print("\n=== Multi-Seed Stability (mean +/- std across seeds 42, 1024, 2026) ===", flush=True)
    for m_name, d in multi_seed_summary.items():
        print(f"  {m_name:24s} | RMSE={d['RMSE_pct']['mean']:.3f}+/-{d['RMSE_pct']['std']:.3f}% | "
              f"Knee={d['Knee_RMSE_pct']['mean']:.3f}+/-{d['Knee_RMSE_pct']['std']:.3f}% | "
              f"TVR={d['TVR_pct']['mean']:.1f}+/-{d['TVR_pct']['std']:.1f}% | "
              f"IS95={d['IS_95_pct']['mean']:.2f}+/-{d['IS_95_pct']['std']:.2f}%", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
AL efficiency summary script for HMNIST project.

Saves: FinalNotebooks/AL_efficiency_results/AL_efficiency_summary_detailed.csv
"""

import os
import pandas as pd
import numpy as np
from glob import glob

ROOT = os.getcwd()  # run from repo root (the folder that contains 'Graphs' and 'FinalNotebooks')
GRAPHS = os.path.join(ROOT, "Graphs")
OUTPUT_DIR = os.path.join(ROOT, "FinalNotebooks", "AL_efficiency_results")
os.makedirs(OUTPUT_DIR, exist_ok=True)
OUTPUT_CSV = os.path.join(OUTPUT_DIR, "AL_efficiency_summary_detailed.csv")

# configuration: datasets and models mapping to candidate file locations (relative to GRAPHS)
# We'll try these candidates in order and take the first that exists.
CANDIDATES = {
    "Kaggle": {
        "baseline": [
            "Kaggle/orig_all_metrics/seed_38/training_progress.csv",
            "Kaggle/orig_all_metrics/seed_38/training_progress.csv",
            "Kaggle/orig_all_metrics/seed_38/training_progress.csv",
            "Kaggle/merged_all_metrics/seed_38/training_progress.csv",
            "Kaggle/merged_all_seed/seed_38/training_progress.csv",
            "Kaggle/merged_all_metrics/seed_38/training_progress.csv",
            "Kaggle/merged_all_seed/seed_38/training_progress.csv",
        ],
        # AL comes from Xana (user: Xana is AL for Kaggle)
        "al_original": [
            "Xana/orig_dataset/all_metrics/seed_38/active_learning_progress.csv",
            "Xana/orig_dataset/all_metrics/seed_38/active_learning_progress.csv",
            "Xana/orig_dataset/50_50_images_first/final_results.csv",
            "Xana/orig_dataset/all_metrics/seed_38/results.csv",
            "Xana/orig_dataset/all_metrics/seed_38/active_learning_progress.csv"
        ],
        "al_merged": [
            "Xana/merged_all_metrics/seed_38/active_learning_progress.csv",
            "Xana/merged_all_metrics/seed_38/progress.csv",
            "Xana/merged_all_metrics/seed_38/active_learning_progress.csv",
            "Xana/merged_all_metrics/seed_38/results.csv"
        ],
        # Cross validation lives in João -> we will collect folds
        "cv_original_glob": "João/original_dataset/all_metrics/active_learning_progress_*.csv",
        "cv_merged_glob": "João/merged_datasets/noval/active_learning_progress_*.csv"
    },
    "EfficientNet": {
        "baseline_original": [
            "EficientNet/orig_all_metrics/baseline/seed_38/training_progress.csv",
            "EficientNet/orig_all_metrics/baseline/seed_38/training_progress.csv"
        ],
        "al_original": [
            "EficientNet/orig_all_metrics/active_learning/seed_38/active_learning_progress.csv",
            "EficientNet/orig_all_metrics/active_learning/seed_38/active_learning_progress.csv"
        ],
        "baseline_merged": [
            "EficientNet/merged_all_metrics/baseline/seed_38/training_progress.csv",
            "EficientNet/merged_all_metrics/baseline/seed_38/training_progress.csv"
        ],
        "al_merged": [
            "EficientNet/merged_all_metrics/active_learning/seed_38/active_learning_progress.csv",
            "EficientNet/merged_all_metrics/active_learning/seed_38/active_learning_progress.csv"
        ]
    },
    "RandomForest": {
        # use Natalia instead
        "baseline_original": ["Natalia/original_dataset/rf_baseline_epochs.csv"],
        "al_original": ["Natalia/original_dataset/active_learning_progress.csv"],
        "baseline_merged": ["Natalia/merged_dataset/rf_baseline_epochs.csv"],
        "al_merged": ["Natalia/merged_dataset/active_learning_progress.csv"]
    }
}

# Column name candidates
F1_COLS = ["F1-score", "F1_score", "F1", "f1", "f1-score", "F1 score"]
PERCENT_COLS = ["% Training Data", "%TrainingData", "% Training", "percent_images", "Percent Images",
                "% Images", "%_Training_Data", "percent_labeled", "percent", "Percent", "% Labelled",
                "percent_labeled", "Percent_Images", "Images_pct"]
IMAGES_COLS = ["Images_Labeled", "#Images", "n_labeled", "images_labelled", "Images", "images", "n_images"]
ITER_COLS = ["Iteration", "iteration", "iter", "epoch", "Epoch"]

# thresholds relative to baseline
THRESHOLDS = [0.80, 0.90]

def pick_first_existing(candidates, base=GRAPHS):
    """
    Given a list of candidate relative paths, return the first that exists (full path),
    or None if none exist.
    """
    if isinstance(candidates, str):
        # treat as glob pattern
        path = os.path.join(GRAPHS, candidates)
        matches = glob(path)
        return matches if matches else None
    for rel in candidates:
        p = os.path.join(GRAPHS, rel)
        if os.path.exists(p):
            return p
    return None

def read_df(path):
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"Failed reading {path}: {e}")
        return None
    # normalize column names (strip)
    df.columns = [c.strip() for c in df.columns]
    return df

def get_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def compute_percent_column(df):
    """
    Return a (possibly new) column name in df that gives percent images (0-100).
    If an explicit percent column exists, return that name.
    If only absolute images column exists, derive percent based on last value = total.
    If none, attempt to compute a simple linear percent by index (fallback).
    """
    # try percent cols
    for c in PERCENT_COLS:
        if c in df.columns:
            return c
    # try images cols and derive percent
    for c in IMAGES_COLS:
        if c in df.columns:
            total = df[c].max()
            if total and total > 0:
                df["_derived_percent_images"] = df[c] / total * 100.0
                return "_derived_percent_images"
    # fallback: use index -> evenly spaced 0..100
    n = len(df)
    if n > 0:
        df["_index_percent_images"] = np.linspace( (100.0/n), 100.0, n)  # start >0 to avoid zeros
        return "_index_percent_images"
    return None

def find_threshold_percent(df, f1_col, percent_col, baseline_f1, threshold):
    """
    Given df, column names, baseline_f1 and relative threshold (0-1),
    return percent images required to reach threshold*baseline_f1 (first occurrence),
    or None if never reached.
    """
    if f1_col not in df.columns or percent_col not in df.columns:
        return None
    target = threshold * baseline_f1
    # ensure sorted by percent_col ascending
    try:
        df_sorted = df.sort_values(percent_col).reset_index(drop=True)
    except Exception:
        df_sorted = df.reset_index(drop=True)
    reached = df_sorted[df_sorted[f1_col] >= target]
    if reached.empty:
        return None
    # return the percent at first reach
    return float(reached.iloc[0][percent_col])

def average_cv_folds(paths, f1_col_candidates=F1_COLS, percent_col_candidates=PERCENT_COLS + IMAGES_COLS):
    """
    Given list of fold CSV paths, read them and average F1 & percent per iteration/percent.
    Returns a DataFrame with averaged columns and chosen f1_col name and percent_col name.
    """
    dfs = []
    for p in paths:
        df = read_df(p)
        if df is None:
            continue
        # filter seed 38 if present
        if "seed" in df.columns:
            df = df[df["seed"] == 38]
        # pick f1 col
        f1_col = get_column(df, f1_col_candidates)
        if f1_col is None:
            continue
        # ensure percent col exists or derive
        percent_col = compute_percent_column(df)
        if percent_col is None:
            continue
        # keep only percent and f1 (and iteration if present)
        keep = [percent_col, f1_col]
        for c in ITER_COLS:
            if c in df.columns:
                keep.append(c)
                break
        dfs.append(df[keep].rename(columns={f1_col: "f1", percent_col: "pct"}))
    if not dfs:
        return None
    # align by pct: we will merge by nearest pct using interpolation
    # create common pct grid using mean length
    lengths = [len(d) for d in dfs]
    L = int(np.median(lengths))
    common_pct = np.linspace(0, 100, L+1)[1:]  # skip 0
    interp_f1s = []
    for d in dfs:
        pct = d["pct"].values
        f1 = d["f1"].values
        # ensure monotonic pct for interpolation
        # if duplicates, replace by small incremental
        if np.any(np.diff(pct) <= 0):
            # enforce increasing by sorting unique
            dfu = d.groupby("pct").mean().reset_index()
            pct = dfu["pct"].values
            f1 = dfu["f1"].values
        try:
            f1i = np.interp(common_pct, pct, f1, left=np.nan, right=np.nan)
        except Exception:
            f1i = np.full_like(common_pct, np.nan, dtype=float)
        interp_f1s.append(f1i)
    # stack and average ignoring nan
    arr = np.vstack(interp_f1s)
    mean_f1 = np.nanmean(arr, axis=0)
    df_mean = pd.DataFrame({"pct": common_pct, "f1": mean_f1})
    return df_mean

# ---------- main processing ----------

rows = []
# helper to extract baseline f1 from baseline CSV path with heuristics
def extract_baseline_f1(baseline_path):
    dfb = read_df(baseline_path)
    if dfb is None:
        return None
    # filter seed 38 if present
    if "seed" in dfb.columns:
        dfb = dfb[dfb["seed"] == 38]
    f1col = get_column(dfb, F1_COLS)
    if f1col is None:
        # fallback: try last columns that look like "F1" ignoring case
        candidates = [c for c in dfb.columns if "f" in c.lower() and "1" in c]
        if candidates:
            f1col = candidates[-1]
        else:
            return None
    # choose last available value in that column as baseline final F1
    try:
        val = float(dfb[f1col].dropna().iloc[-1])
        return val
    except Exception:
        return None

# iterate datasets and models
DATASET_PAIRS = [
    ("original", "orig_all_metrics"),
    ("merged", "merged_all_metrics"),
]

for ds_tag, ds_folder in DATASET_PAIRS:
    # KAGGLE baseline path candidates - try both orig and merged locations for baseline training_progress
    # For Kaggle baseline, there are multiple possible locations; check plausible ones:
    # original baseline
    kaggle_baseline_candidates = [
        os.path.join("Kaggle", "orig_all_metrics", "seed_38", "training_progress.csv"),
        os.path.join("Kaggle", "orig_all_metrics", "seed_38", "training_progress.csv"),
        os.path.join("Kaggle", "orig_all_metrics", "seed_38", "training_progress.csv"),
        os.path.join("Kaggle", "orig_all_metrics", "training_progress.csv"),
        os.path.join("Kaggle", "merged_all_metrics", "seed_38", "training_progress.csv"),
        os.path.join("Kaggle", "merged_all_metrics", "training_progress.csv"),
    ]
    # EfficientNet baseline/AL candidates are in EficientNet/...
    # Natalia paths for RF are explicit.

    # --- KAGGLE block ---
    # baseline path depending on ds_tag
    if ds_tag == "original":
        # baseline
        baseline_path = pick_first_existing([os.path.join("Kaggle","orig_all_metrics","seed_38","training_progress.csv"),
                                             os.path.join("Kaggle","orig_all_metrics","training_progress.csv"),
                                             os.path.join("Kaggle","orig_all_metrics_2","training_progress.csv")])
        # AL from Xana original
        al_candidates = [os.path.join("Xana","orig_dataset","all_metrics","seed_38","active_learning_progress.csv"),
                         os.path.join("Xana","orig_dataset","all_metrics","seed_38","active_learning_progress.csv"),
                         os.path.join("Xana","orig_dataset","all_metrics","seed_38","results.csv")]
        cv_glob = os.path.join(GRAPHS, "João", "original_dataset", "all_metrics", "active_learning_progress_*.csv")
    else:
        # merged
        baseline_path = pick_first_existing([os.path.join("Kaggle","merged_all_metrics","seed_38","training_progress.csv"),
                                             os.path.join("Kaggle","merged_all_seed","seed_38","training_progress.csv"),
                                             os.path.join("Kaggle","merged_all_metrics_no_seed","training_progress.csv"),
                                             os.path.join("Kaggle","merged_all_metrics","training_progress.csv")])
        al_candidates = [os.path.join("Xana","merged_all_metrics","seed_38","active_learning_progress.csv"),
                         os.path.join("Xana","merged_dataset","all_metrics","seed_38","active_learning_progress.csv"),
                         os.path.join("Xana","merged_all_metrics","seed_38","progress.csv")]
        cv_glob = os.path.join(GRAPHS, "João", "merged_datasets", "noval", "active_learning_progress_*.csv")

    baseline_path_full = pick_first_existing([baseline_path]) if baseline_path else None
    if baseline_path_full is None:
        print(f"[Kaggle][{ds_tag}] baseline not found in expected locations.")
        baseline_f1 = None
    else:
        baseline_f1 = extract_baseline_f1(baseline_path_full)
    # record baseline as approach (percent images = 100)
    rows.append({
        "Dataset": ds_tag,
        "Model": "Kaggle",
        "Approach": "Baseline",
        "Baseline_F1": baseline_f1,
        "Thresh_80_pct": 100.0 if baseline_f1 is not None else None,
        "Thresh_90_pct": 100.0 if baseline_f1 is not None else None,
    })

    # process Kaggle AL 
    al_path = pick_first_existing(al_candidates)
    if al_path is None:
        print(f"[Kaggle][{ds_tag}] AL CSV not found among candidates.")
    else:
        df_al = read_df(al_path)
        if df_al is None:
            print(f"[Kaggle][{ds_tag}] failed to read AL CSV: {al_path}")
        else:
            # filter seed 38 if column exists or directory is seed_38 already
            if "seed" in df_al.columns:
                df_al = df_al[df_al["seed"] == 38]
            # detect f1 col & percent col or derive
            f1_col = get_column(df_al, F1_COLS)
            pct_col = compute_percent_column(df_al)
            if f1_col is None or pct_col is None:
                print(f"[Kaggle][{ds_tag}] couldn't find F1 or percent column in AL CSV: {al_path}")
            else:
                val80 = find_threshold_percent(df_al, f1_col, pct_col, baseline_f1, 0.80) if baseline_f1 else None
                val90 = find_threshold_percent(df_al, f1_col, pct_col, baseline_f1, 0.90) if baseline_f1 else None
                rows.append({
                    "Dataset": ds_tag,
                    "Model": "Kaggle",
                    "Approach": "Active Learning",
                    "Baseline_F1": baseline_f1,
                    "Thresh_80_pct": val80,
                    "Thresh_90_pct": val90,
                })

    # process Kaggle CV (João folds)
    cv_paths = glob(cv_glob)
    if not cv_paths:
        print(f"[Kaggle][{ds_tag}] CV fold CSVs not found with glob: {cv_glob}")
    else:
        df_mean = average_cv_folds(cv_paths)
        if df_mean is None:
            print(f"[Kaggle][{ds_tag}] failed to build mean CV DataFrame from folds.")
        else:
            # baseline_f1 remains from baseline_path_full
            val80 = find_threshold_percent(df_mean, "f1", "pct", baseline_f1, 0.80) if baseline_f1 else None
            val90 = find_threshold_percent(df_mean, "f1", "pct", baseline_f1, 0.90) if baseline_f1 else None
            rows.append({
                "Dataset": ds_tag,
                "Model": "Kaggle",
                "Approach": "Cross Validation (mean)",
                "Baseline_F1": baseline_f1,
                "Thresh_80_pct": val80,
                "Thresh_90_pct": val90,
            })

    # --- EfficientNet block ---
    if ds_tag == "original":
        enf_baseline_cands = [os.path.join("EficientNet","orig_all_metrics","baseline","seed_38","training_progress.csv"),
                              os.path.join("EficientNet","orig_all_metrics","baseline","training_progress.csv")]
        enf_al_cands = [os.path.join("EficientNet","orig_all_metrics","active_learning","seed_38","active_learning_progress.csv"),
                        os.path.join("EficientNet","orig_all_metrics","active_learning","seed_38","active_learning_progress.csv")]
    else:
        enf_baseline_cands = [os.path.join("EficientNet","merged_all_metrics","baseline","seed_38","training_progress.csv"),
                              os.path.join("EficientNet","merged_all_metrics","baseline","training_progress.csv")]
        enf_al_cands = [os.path.join("EficientNet","merged_all_metrics","active_learning","seed_38","active_learning_progress.csv"),
                        os.path.join("EficientNet","merged_all_metrics","active_learning","seed_38","active_learning_progress.csv")]

    enf_baseline_path = pick_first_existing(enf_baseline_cands)
    if enf_baseline_path is None:
        print(f"[EfficientNet][{ds_tag}] baseline not found.")
        enf_baseline_f1 = None
    else:
        enf_baseline_f1 = extract_baseline_f1(enf_baseline_path)

    rows.append({
        "Dataset": ds_tag,
        "Model": "EfficientNet",
        "Approach": "Baseline",
        "Baseline_F1": enf_baseline_f1,
        "Thresh_80_pct": 100.0 if enf_baseline_f1 is not None else None,
        "Thresh_90_pct": 100.0 if enf_baseline_f1 is not None else None,
    })

    enf_al_path = pick_first_existing(enf_al_cands)
    if enf_al_path is None:
        print(f"[EfficientNet][{ds_tag}] AL CSV not found among candidates.")
    else:
        df_en_al = read_df(enf_al_path)
        if df_en_al is None:
            print(f"[EfficientNet][{ds_tag}] failed to read AL CSV: {enf_al_path}")
        else:
            if "seed" in df_en_al.columns:
                df_en_al = df_en_al[df_en_al["seed"] == 38]
            f1_col = get_column(df_en_al, F1_COLS)
            pct_col = compute_percent_column(df_en_al)
            if f1_col is None or pct_col is None:
                print(f"[EfficientNet][{ds_tag}] couldn't find F1 or percent column in AL CSV: {enf_al_path}")
            else:
                val80 = find_threshold_percent(df_en_al, f1_col, pct_col, enf_baseline_f1, 0.80) if enf_baseline_f1 else None
                val90 = find_threshold_percent(df_en_al, f1_col, pct_col, enf_baseline_f1, 0.90) if enf_baseline_f1 else None
                rows.append({
                    "Dataset": ds_tag,
                    "Model": "EfficientNet",
                    "Approach": "Active Learning",
                    "Baseline_F1": enf_baseline_f1,
                    "Thresh_80_pct": val80,
                    "Thresh_90_pct": val90,
                })

    # --- Random Forest (Natalia) block ---
    if ds_tag == "original":
        rf_baseline_candidates = [os.path.join("Natalia","original_dataset","rf_baseline_epochs.csv")]
        rf_al_candidates = [os.path.join("Natalia","original_dataset","active_learning_progress.csv")]
    else:
        rf_baseline_candidates = [os.path.join("Natalia","merged_dataset","rf_baseline_epochs.csv")]
        rf_al_candidates = [os.path.join("Natalia","merged_dataset","active_learning_progress.csv")]

    rf_baseline_path = pick_first_existing(rf_baseline_candidates)
    if rf_baseline_path is None:
        print(f"[RandomForest - Natalia][{ds_tag}] baseline not found.")
        rf_baseline_f1 = None
    else:
        rf_baseline_f1 = extract_baseline_f1(rf_baseline_path)

    rows.append({
        "Dataset": ds_tag,
        "Model": "RandomForest",
        "Approach": "Baseline",
        "Baseline_F1": rf_baseline_f1,
        "Thresh_80_pct": 100.0 if rf_baseline_f1 is not None else None,
        "Thresh_90_pct": 100.0 if rf_baseline_f1 is not None else None,
    })

    rf_al_path = pick_first_existing(rf_al_candidates)
    if rf_al_path is None:
        print(f"[RandomForest][{ds_tag}] AL CSV not found.")
    else:
        df_rf_al = read_df(rf_al_path)
        if df_rf_al is None:
            print(f"[RandomForest][{ds_tag}] failed to read AL CSV: {rf_al_path}")
        else:
            if "seed" in df_rf_al.columns:
                df_rf_al = df_rf_al[df_rf_al["seed"] == 38]
            f1_col = get_column(df_rf_al, F1_COLS)
            pct_col = compute_percent_column(df_rf_al)
            if f1_col is None or pct_col is None:
                print(f"[RandomFores][{ds_tag}] couldn't find F1 or percent column in AL CSV: {rf_al_path}")
            else:
                val80 = find_threshold_percent(df_rf_al, f1_col, pct_col, rf_baseline_f1, 0.80) if rf_baseline_f1 else None
                val90 = find_threshold_percent(df_rf_al, f1_col, pct_col, rf_baseline_f1, 0.90) if rf_baseline_f1 else None
                rows.append({
                    "Dataset": ds_tag,
                    "Model": "RandomForest",
                    "Approach": "Active Learning",
                    "Baseline_F1": rf_baseline_f1,
                    "Thresh_80_pct": val80,
                    "Thresh_90_pct": val90,
                })

# create DataFrame and save
df_out = pd.DataFrame(rows, columns=["Dataset","Model","Approach","Baseline_F1","Thresh_80_pct","Thresh_90_pct"])
df_out.to_csv(OUTPUT_CSV, index=False)
print("\nSaved:", OUTPUT_CSV)
print(df_out.to_string(index=False))

#!/usr/bin/env python3
"""
AL efficiency summary script for HMNIST project.

Saves:
    Comparisons/images_percentage_values.csv
"""
import os
import pandas as pd
import numpy as np
from glob import glob

# --------------- paths ---------------
ROOT = os.getcwd()  # run from comparisons/
GRAPHS = os.path.join(ROOT, "..", "graphs")  # graphs is sibling to comparisons
OUTPUT_CSV = os.path.join(ROOT, "images_percentage_values.csv")

# --------------- constants ---------------
SEED = 38

F1_COLS = ["F1-score", "F1_score", "F1", "f1", "f1-score", "F1 score"]
PERCENT_COLS = ["% Training Data", "%TrainingData", "% Training", "percent_images", "Percent Images",
                "% Images", "%_Training_Data", "percent_labeled", "percent", "Percent", "% Labelled",
                "percent_labeled", "Percent_Images", "Images_pct"]
IMAGES_COLS = ["Images_Labeled", "#Images", "n_labeled", "images_labelled", "Images", "images", "n_images"]
ITER_COLS = ["Iteration", "iteration", "iter", "epoch", "Epoch"]

THRESHOLDS = [0.80, 0.90]

# --------------- helper functions ---------------

def pick_first_existing(candidates):
    if isinstance(candidates, str):
        # treat as glob
        matches = glob(candidates)
        return matches if matches else None
    for c in candidates:
        if os.path.exists(c):
            return c
    return None

def read_df(path):
    try:
        df = pd.read_csv(path)
        df.columns = [c.strip() for c in df.columns]
        return df
    except Exception as e:
        print(f"Failed reading {path}: {e}")
        return None

def get_column(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def compute_percent_column(df):
    # try percent cols
    for c in PERCENT_COLS:
        if c in df.columns:
            return c
    # try images cols
    for c in IMAGES_COLS:
        if c in df.columns:
            total = df[c].max()
            if total > 0:
                df["_derived_percent_images"] = df[c] / total * 100.0
                return "_derived_percent_images"
    # fallback: linear percent by index
    n = len(df)
    if n > 0:
        df["_index_percent_images"] = np.linspace((100.0/n), 100.0, n)
        return "_index_percent_images"
    return None

def find_threshold_percent(df, f1_col, percent_col, baseline_f1, threshold):
    if f1_col not in df.columns or percent_col not in df.columns:
        return None
    target = threshold * baseline_f1
    try:
        df_sorted = df.sort_values(percent_col).reset_index(drop=True)
    except Exception:
        df_sorted = df.reset_index(drop=True)
    reached = df_sorted[df_sorted[f1_col] >= target]
    if reached.empty:
        return None
    return float(reached.iloc[0][percent_col])

def average_cv_folds(paths, f1_col_candidates=F1_COLS):
    dfs = []
    for p in paths:
        df = read_df(p)
        if df is None:
            continue
        if "seed" in df.columns:
            df = df[df["seed"] == SEED]
        f1_col = get_column(df, f1_col_candidates)
        if f1_col is None:
            continue
        percent_col = compute_percent_column(df)
        if percent_col is None:
            continue
        keep = [percent_col, f1_col]
        for c in ITER_COLS:
            if c in df.columns:
                keep.append(c)
                break
        dfs.append(df[keep].rename(columns={f1_col:"f1", percent_col:"pct"}))
    if not dfs:
        return None
    # align by common percent grid
    lengths = [len(d) for d in dfs]
    L = int(np.median(lengths))
    common_pct = np.linspace(0, 100, L+1)[1:]
    interp_f1s = []
    for d in dfs:
        pct = d["pct"].values
        f1 = d["f1"].values
        if np.any(np.diff(pct) <= 0):
            dfu = d.groupby("pct").mean().reset_index()
            pct = dfu["pct"].values
            f1 = dfu["f1"].values
        f1i = np.interp(common_pct, pct, f1, left=np.nan, right=np.nan)
        interp_f1s.append(f1i)
    arr = np.vstack(interp_f1s)
    mean_f1 = np.nanmean(arr, axis=0)
    return pd.DataFrame({"pct": common_pct, "f1": mean_f1})

def extract_baseline_f1(baseline_path):
    dfb = read_df(baseline_path)
    if dfb is None:
        return None
    if "seed" in dfb.columns:
        dfb = dfb[dfb["seed"] == SEED]
    f1col = get_column(dfb, F1_COLS)
    if f1col is None:
        candidates = [c for c in dfb.columns if "f" in c.lower() and "1" in c]
        f1col = candidates[-1] if candidates else None
    if f1col is None:
        return None
    try:
        val = float(dfb[f1col].dropna().iloc[-1])
        return val
    except Exception:
        return None

# --------------- main processing ---------------
rows = []

DATASET_PAIRS = [
    ("original", "orig_all_metrics"),
    ("merged", "merged_all_metrics"),
]

for ds_tag, ds_folder in DATASET_PAIRS:
    # ---------- KAGGLE ----------
    if ds_tag == "original":
        baseline_candidates = [os.path.join(GRAPHS,"Kaggle","orig_all_metrics","Baseline","seed_38","training_progress.csv")]
        al_candidates = [os.path.join(GRAPHS,"Kaggle","orig_all_metrics","ActiveLearning","seed_38","active_learning_progress.csv")]
        cv_glob = os.path.join(GRAPHS,"Kaggle","orig_all_metrics","CrossValidation","active_learning_progress_*.csv")
    else:
        baseline_candidates = [os.path.join(GRAPHS,"Kaggle","merged_all_seed","Baseline","seed_38","training_progress.csv")]
        al_candidates = [os.path.join(GRAPHS,"Kaggle","merged_all_seed","ActiveLearning","seed_38","active_learning_progress.csv")]
        cv_glob = os.path.join(GRAPHS,"Kaggle","merged_all_seed","CrossValidation","active_learning_progress_*.csv")
    
    baseline_path = pick_first_existing(baseline_candidates)
    baseline_f1 = extract_baseline_f1(baseline_path) if baseline_path else None
    # record baseline
    rows.append({"Dataset": ds_tag, "Model": "Kaggle", "Approach": "Baseline",
                 "Baseline_F1": baseline_f1,
                 "Thresh_80_pct": 100.0 if baseline_f1 else None,
                 "Thresh_90_pct": 100.0 if baseline_f1 else None})
    
    # process AL
    al_path = pick_first_existing(al_candidates)
    if al_path:
        df_al = read_df(al_path)
        if df_al is not None:
            if "seed" in df_al.columns:
                df_al = df_al[df_al["seed"]==SEED]
            f1_col = get_column(df_al,F1_COLS)
            pct_col = compute_percent_column(df_al)
            if f1_col and pct_col:
                val80 = find_threshold_percent(df_al,f1_col,pct_col,baseline_f1,0.80) if baseline_f1 else None
                val90 = find_threshold_percent(df_al,f1_col,pct_col,baseline_f1,0.90) if baseline_f1 else None
                rows.append({"Dataset": ds_tag, "Model":"Kaggle","Approach":"Active Learning",
                             "Baseline_F1": baseline_f1, "Thresh_80_pct":val80,"Thresh_90_pct":val90})
    
    # process CV
    cv_paths = glob(cv_glob)
    if cv_paths:
        df_mean = average_cv_folds(cv_paths)
        if df_mean is not None:
            val80 = find_threshold_percent(df_mean,"f1","pct",baseline_f1,0.80) if baseline_f1 else None
            val90 = find_threshold_percent(df_mean,"f1","pct",baseline_f1,0.90) if baseline_f1 else None
            rows.append({"Dataset": ds_tag, "Model":"Kaggle","Approach":"Cross Validation (mean)",
                         "Baseline_F1": baseline_f1, "Thresh_80_pct":val80,"Thresh_90_pct":val90})

    # ---------- EfficientNet ----------
    if ds_tag == "original":
        enf_baseline_candidates = [os.path.join(GRAPHS,"EfficientNet","orig_all_metrics","baseline","seed_38","training_progress.csv")]
        enf_al_candidates = [os.path.join(GRAPHS,"EfficientNet","orig_all_metrics","active_learning","seed_38","active_learning_progress.csv")]
    else:
        enf_baseline_candidates = [os.path.join(GRAPHS,"EfficientNet","merged_all_metrics","baseline","seed_38","training_progress.csv")]
        enf_al_candidates = [os.path.join(GRAPHS,"EfficientNet","merged_all_metrics","active_learning","seed_38","active_learning_progress.csv")]
    
    enf_baseline_path = pick_first_existing(enf_baseline_candidates)
    enf_baseline_f1 = extract_baseline_f1(enf_baseline_path) if enf_baseline_path else None
    rows.append({"Dataset": ds_tag,"Model":"EfficientNet","Approach":"Baseline",
                 "Baseline_F1": enf_baseline_f1,
                 "Thresh_80_pct": 100.0 if enf_baseline_f1 else None,
                 "Thresh_90_pct": 100.0 if enf_baseline_f1 else None})
    
    enf_al_path = pick_first_existing(enf_al_candidates)
    if enf_al_path:
        df_en_al = read_df(enf_al_path)
        if df_en_al is not None:
            if "seed" in df_en_al.columns:
                df_en_al = df_en_al[df_en_al["seed"]==SEED]
            f1_col = get_column(df_en_al,F1_COLS)
            pct_col = compute_percent_column(df_en_al)
            if f1_col and pct_col:
                val80 = find_threshold_percent(df_en_al,f1_col,pct_col,enf_baseline_f1,0.80) if enf_baseline_f1 else None
                val90 = find_threshold_percent(df_en_al,f1_col,pct_col,enf_baseline_f1,0.90) if enf_baseline_f1 else None
                rows.append({"Dataset": ds_tag,"Model":"EfficientNet","Approach":"Active Learning",
                             "Baseline_F1": enf_baseline_f1, "Thresh_80_pct":val80,"Thresh_90_pct":val90})
    
    # ---------- Random Forest ----------
    if ds_tag == "original":
        rf_baseline_candidates = [os.path.join(GRAPHS,"RandomForest","original_dataset","rf_baseline_epochs.csv")]
        rf_al_candidates = [os.path.join(GRAPHS,"RandomForest","original_dataset","active_learning_progress.csv")]
    else:
        rf_baseline_candidates = [os.path.join(GRAPHS,"RandomForest","merged_dataset","rf_baseline_epochs.csv")]
        rf_al_candidates = [os.path.join(GRAPHS,"RandomForest","merged_dataset","active_learning_progress.csv")]
    
    rf_baseline_path = pick_first_existing(rf_baseline_candidates)
    rf_baseline_f1 = extract_baseline_f1(rf_baseline_path) if rf_baseline_path else None
    rows.append({"Dataset": ds_tag,"Model":"Random Forest","Approach":"Baseline",
                 "Baseline_F1": rf_baseline_f1,
                 "Thresh_80_pct": 100.0 if rf_baseline_f1 else None,
                 "Thresh_90_pct": 100.0 if rf_baseline_f1 else None})
    
    rf_al_path = pick_first_existing(rf_al_candidates)
    if rf_al_path:
        df_rf_al = read_df(rf_al_path)
        if df_rf_al is not None:
            if "seed" in df_rf_al.columns:
                df_rf_al = df_rf_al[df_rf_al["seed"]==SEED]
            f1_col = get_column(df_rf_al,F1_COLS)
            pct_col = compute_percent_column(df_rf_al)
            if f1_col and pct_col:
                val80 = find_threshold_percent(df_rf_al,f1_col,pct_col,rf_baseline_f1,0.80) if rf_baseline_f1 else None
                val90 = find_threshold_percent(df_rf_al,f1_col,pct_col,rf_baseline_f1,0.90) if rf_baseline_f1 else None
                rows.append({"Dataset": ds_tag,"Model":"Random Forest","Approach":"Active Learning",
                             "Baseline_F1": rf_baseline_f1, "Thresh_80_pct":val80,"Thresh_90_pct":val90})

# --------------- save output ---------------
df_out = pd.DataFrame(rows, columns=["Dataset","Model","Approach","Baseline_F1","Thresh_80_pct","Thresh_90_pct"])
df_out.to_csv(OUTPUT_CSV,index=False)
print(f"✅ Saved: {OUTPUT_CSV}")
print(df_out.to_string(index=False))

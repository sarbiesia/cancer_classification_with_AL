import pandas as pd
import os
import numpy as np

SEED = 38
metrics = ["Test Accuracy", "Precision", "Recall", "F1-score"]

# --- Helper functions ---

def read_last_metrics(csv_path, metrics):
    """Reads the last row of a CSV and returns the metrics values"""
    if not os.path.exists(csv_path):
        print(f"⚠️ CSV not found: {csv_path}")
        return [None]*len(metrics)
    df = pd.read_csv(csv_path)
    df.rename(columns={c: c.strip() for c in df.columns}, inplace=True)
    last_row = df.iloc[-1]
    return [last_row[m] if m in df.columns else None for m in metrics]

def read_cv_metrics(folder_path, metrics):
    """
    Reads all folds of Cross Validation in the folder and returns the mean of metrics.
    Assumes files are named active_learning_progress_0.csv to active_learning_progress_4.csv
    """
    fold_values = []
    for i in range(5):
        csv_file = os.path.join(folder_path, f"active_learning_progress_{i}.csv")
        fold_values.append(read_last_metrics(csv_file, metrics))
    
    fold_array = np.array(fold_values, dtype=float)
    mean_values = np.nanmean(fold_array, axis=0)
    return mean_values.tolist()

# --- Define corrected relative paths ---

csv_paths = {
    "Original Dataset": {
        # Kaggle
        "Kaggle Baseline": f"./Kaggle/orig_all_metrics/Baseline/seed_{SEED}/training_progress.csv",
        "Kaggle AL": f"./Kaggle/orig_all_metrics/ActiveLearning/seed_{SEED}/active_learning_progress.csv",
        "Kaggle CV": f"./Kaggle/orig_all_metrics/CrossValidation",  # folder with 5 folds
        # EfficientNet
        "EfficientNet Baseline": f"./EfficientNet/orig_all_metrics/baseline/seed_{SEED}/training_progress.csv",
        "EfficientNet AL": f"./EfficientNet/orig_all_metrics/active_learning/seed_{SEED}/active_learning_progress.csv",
        # Random Forest
        "RF Baseline": f"./RandomForest/original_dataset/rf_baseline_epochs.csv",
        "RF AL": f"./RandomForest/original_dataset/active_learning_progress.csv"
    },
    "Merged Dataset": {
        # Kaggle
        "Kaggle Baseline": f"./Kaggle/merged_all_seed/Baseline/seed_{SEED}/training_progress.csv",
        "Kaggle AL": f"./Kaggle/merged_all_seed/ActiveLearning/seed_{SEED}/active_learning_progress.csv",
        "Kaggle CV": f"./Kaggle/merged_all_seed/CrossValidation",  # folder with 5 folds
        # EfficientNet
        "EfficientNet Baseline": f"./EfficientNet/merged_all_metrics/baseline/seed_{SEED}/training_progress.csv",
        "EfficientNet AL": f"./EfficientNet/merged_all_metrics/active_learning/seed_{SEED}/active_learning_progress.csv",
        # Random Forest
        "RF Baseline": f"./RandomForest/merged_dataset/rf_baseline_epochs.csv",
        "RF AL": f"./RandomForest/merged_dataset/active_learning_progress.csv"
    }
}

# --- Build the final table ---

final_table = []

for dataset_name, models in csv_paths.items():
    for model_method, path in models.items():
        # Determine model name
        if "Kaggle" in model_method:
            model = "Kaggle"
        elif "EfficientNet" in model_method:
            model = "EfficientNet"
        elif "RF" in model_method:
            model = "Random Forest"
        else:
            model = model_method
        
        # Determine method type: Baseline, Active Learning, or Cross Validation
        if "Baseline" in model_method:
            method = "Baseline"
        elif "AL" in model_method:
            method = "Active Learning"
        elif "CV" in model_method:
            method = "Cross Validation"
        else:
            method = model_method

        # Read metrics
        if "CV" in model_method:
            # path is a folder with 5 folds
            row_metrics = read_cv_metrics(path, metrics)
        else:
            row_metrics = read_last_metrics(path, metrics)

        row_values = [dataset_name, model, method] + row_metrics
        final_table.append(row_values)

# --- Create DataFrame and save ---
columns = ["Dataset", "Model", "Method"] + metrics
final_df = pd.DataFrame(final_table, columns=columns)

final_df.to_csv("final_metrics_table.csv", index=False)
print("✅ Final metrics table saved to 'final_metrics_table.csv' and 'final_metrics_table.txt'")
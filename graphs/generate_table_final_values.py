import pandas as pd
import os

SEED = 38

# Definir caminhos relativos
csv_paths = {
    "Original Dataset": {
        # Kaggle
        "Kaggle Baseline": f"Kaggle/orig_all_metrics/Baseline/seed_{SEED}/training_progress.csv",
        "Kaggle AL": f"Kaggle/orig_all_metrics/ActiveLearning/seed_{SEED}/active_learning_progress.csv",
        "Kaggle CV": f"Kaggle/orig_all_metrics/CrossValidation/active_learning_progress_0.csv",  # fold 0
        # EfficientNet
        "EfficientNet Baseline": "EficientNet/orig_all_metrics/baseline/seed_38/training_progress.csv",
        "EfficientNet AL": "EficientNet/orig_all_metrics/active_learning/seed_38/active_learning_progress.csv",
        # Random Forest
        "RF Baseline": "Natalia/original_dataset/rf_baseline_epochs.csv",
        "RF AL": "Natalia/original_dataset/active_learning_progress.csv"
    },
    "Merged Dataset": {
        # Kaggle
        "Kaggle Baseline": "EficientNet/merged_all_metrics/baseline/seed_38/training_progress.csv",
        "Kaggle AL": "Xana/merged_all_metrics/seed_38/active_learning_progress.csv",
        "Kaggle CV": "João/merged_datasets/noval/active_learning_progress_0.csv",
        # EfficientNet
        "EfficientNet Baseline": "EficientNet/merged_all_metrics/baseline/seed_38/training_progress.csv",
        "EfficientNet AL": "EficientNet/merged_all_metrics/active_learning/seed_38/active_learning_progress.csv",
        # Random Forest
        "RF Baseline": "Natalia/merged_dataset/rf_baseline_epochs.csv",
        "RF AL": "Natalia/merged_dataset/active_learning_progress.csv"
    }
}

metrics = ["Test Accuracy", "Precision", "Recall", "F1-score"]
final_table = []

# Função auxiliar para ler última linha de CSV
def read_last_metrics(csv_path, metrics):
    if not os.path.exists(csv_path):
        print(f"⚠️ CSV not found: {csv_path}")
        return [None]*len(metrics)
    df = pd.read_csv(csv_path)
    df.rename(columns={c: c.strip() for c in df.columns}, inplace=True)
    last_row = df.iloc[-1]
    return [last_row[m] if m in df.columns else None for m in metrics]

# Construir tabela
for dataset_name, models in csv_paths.items():
    for model_method, path in models.items():
        # Nome final para tabela
        if "Kaggle" in model_method:
            model = "Kaggle"
        elif "EfficientNet" in model_method:
            model = "EfficientNet"
        elif "RF" in model_method:
            model = "Random Forest"
        else:
            model = model_method
        
        # Método: Baseline, AL, CV
        if "Baseline" in model_method:
            method = "Baseline"
        elif "AL" in model_method:
            method = "Active Learning"
        elif "CV" in model_method:
            method = "Cross Validation"
        else:
            method = model_method
        
        row_values = [dataset_name, model, method] + read_last_metrics(path, metrics)
        final_table.append(row_values)

# Criar DataFrame
columns = ["Dataset", "Model", "Method"] + metrics
final_df = pd.DataFrame(final_table, columns=columns)

# Guardar CSV e TXT
final_df.to_csv("final_metrics_table.csv", index=False)
final_df.to_csv("final_metrics_table.txt", index=False, sep="\t")
print("✅ Final metrics table saved to 'final_metrics_table.csv' and 'final_metrics_table.txt'")

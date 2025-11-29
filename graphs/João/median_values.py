import pandas as pd
import numpy as np
import os

def extract_metrics_fixed(prefix):
    """
    Lê 5 CSVs numerados prefix0.csv ... prefix4.csv
    e devolve a média dos valores finais e máximos de cada métrica.
    """
    final_values = {}
    max_values = {}

    for i in range(5):
        filename = f"{prefix}{i}.csv"

        if not os.path.exists(filename):
            raise FileNotFoundError(f"Ficheiro não encontrado: {filename}")

        df = pd.read_csv(filename)

        for col in df.columns:
            if col.lower() == "iteration":
                continue

            final_values.setdefault(col, []).append(df[col].iloc[-1])
            max_values.setdefault(col, []).append(df[col].max())

    summary = {
        "final_mean": {metric: np.mean(vals) for metric, vals in final_values.items()},
        "max_mean":   {metric: np.mean(vals) for metric, vals in max_values.items()},
    }

    return summary


# =============================
# Exemplos de utilização
# =============================

##############################################
# ORIGINAL DATASET
print("ORIGINAL DATASET\n")

prefix = "./original_dataset/all_metrics/active_learning_progress_"
results = extract_metrics_fixed(prefix)

print("=== MÉDIA DOS VALORES FINAIS ===")
for metric, val in results["final_mean"].items():
    print(f"{metric}: {val:.4f}")

print("\n=== MÉDIA DOS VALORES MÁXIMOS ===")
for metric, val in results["max_mean"].items():
    print(f"{metric}: {val:.4f}")

##############################################
# MERGED DATASET
print("\n\nMERGED DATASET\n")

prefix = "./merged_datasets/noval/active_learning_progress_"
results = extract_metrics_fixed(prefix)

print("=== MÉDIA DOS VALORES FINAIS ===")
for metric, val in results["final_mean"].items():
    print(f"{metric}: {val:.4f}")

print("\n=== MÉDIA DOS VALORES MÁXIMOS ===")
for metric, val in results["max_mean"].items():
    print(f"{metric}: {val:.4f}")

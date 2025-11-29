import os
import pandas as pd
import matplotlib.pyplot as plt

# Pastas a percorrer
base_dirs = [
    "./merged_all_metrics/active_learning",
    "./orig_all_metrics/active_learning"
]

# Métricas a desenhar
metrics = [
    ("Train Accuracy", "Train Accuracy"),
    ("Validation Accuracy", "Validation Accuracy"),
    ("Test Accuracy", "Test Accuracy"),
    ("Precision", "Precision"),
    ("Recall", "Recall"),
    ("F1-score", "F1-score"),
]

for base in base_dirs:

    for root, dirs, files in os.walk(base):
        for file in files:
            if file == "active_learning_progress.csv":

                csv_path = os.path.join(root, file)
                print(f"📄 Found CSV: {csv_path}")

                df = pd.read_csv(csv_path)

                # Criar figura
                plt.figure(figsize=(10, 6))

                for col, label in metrics:
                    if col in df.columns:
                        plt.plot(df["Iteration"], df[col], linewidth=2, label=label)

                plt.title(f"Active Learning Metrics – {root}")
                plt.xlabel("Iteration")
                plt.ylabel("Metric Value")
                plt.ylim(0, 1)
                plt.grid(True)
                plt.legend()

                # Nome do ficheiro de output
                out_path = os.path.join(root, "active_learning_plot.png")

                plt.savefig(out_path, dpi=300, bbox_inches="tight")
                plt.close()

                print(f"✅ Saved plot to: {out_path}\n")

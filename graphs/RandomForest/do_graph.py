import pandas as pd
import matplotlib.pyplot as plt
import os

# Paths dos ficheiros
paths = {
    "original_dataset": "./original_dataset/rf_baseline_epochs.csv",
    "merged_dataset": "./merged_dataset/rf_baseline_epochs.csv"
}

# Métricas a plotar
metrics = [
    ("Train Accuracy", "Train Accuracy"),
    ("Validation Accuracy", "Validation Accuracy"),
    ("Test Accuracy", "Test Accuracy"),
    ("Precision", "Precision"),
    ("Recall", "Recall"),
    ("F1-score", "F1-score"),
]

# Criar gráficos
for name, path in paths.items():
    if not os.path.exists(path):
        print(f"⚠️ File not found: {path}")
        continue

    # Load CSV
    df = pd.read_csv(path)

    # Create figure
    plt.figure(figsize=(10, 6))

    # Plot metrics (sem pontos → linewidth apenas)
    for col, label in metrics:
        plt.plot(df["Epoch"], df[col], linewidth=2, label=label)

    # Title + labels
    plt.title(f"RF Baseline Metrics per Epoch – {name}")
    plt.xlabel("Epoch")
    plt.ylabel("Metric Value")
    plt.ylim(0, 1)
    plt.grid(True)
    plt.legend()

    # Output path: mesma pasta onde está o CSV
    folder = os.path.dirname(path)
    out_path = os.path.join(folder, "rf_baseline_plot.png")

    # Save figure
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()

    print(f"✅ Saved: {out_path}")
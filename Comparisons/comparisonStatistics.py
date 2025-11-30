import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# ===============================================================
# Helper: garantir que o diretório existe
# ===============================================================
def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


# ===============================================================
# Carregar baseline
# ===============================================================
def load_baseline(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df["Epoch"].values, df["F1-score"].values


# ===============================================================
# Carregar Active Learning
# ===============================================================
def load_active_learning(path):
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df["Iteration"].values, df["F1-score"].values, df["% Training Data"].values


# ===============================================================
# Carregar Cross-Validation (média dos 5 folds)
# ===============================================================
def load_cross_val(pattern_path):
    dfs = []
    for i in range(5):  # 5 folds
        df = pd.read_csv(pattern_path.format(i))
        df.columns = df.columns.str.strip()
        dfs.append(df)

    min_len = min(len(df) for df in dfs)
    dfs = [df.iloc[:min_len] for df in dfs]

    f1_mean = np.mean([df["F1-score"].values for df in dfs], axis=0)
    data_pct_mean = np.mean([df["% Training Data"].values for df in dfs], axis=0)
    iters = dfs[0]["Iteration"].values

    return iters, f1_mean, data_pct_mean


# ===============================================================
# Plot A — F1 vs Iteration/Epoch
# ===============================================================
def plot_f1_vs_iterations(baseline_x, baseline_f1,
                          al_x, al_f1,
                          cv_x, cv_f1,
                          save_path):

    plt.figure(figsize=(8, 5))
    plt.plot(baseline_x, baseline_f1, label="Baseline", linewidth=2)
    plt.plot(al_x, al_f1, label="Active Learning", linewidth=2)
    if cv_x is not None:
        plt.plot(cv_x, cv_f1, label="Cross Validation (média)", linewidth=2)

    plt.xlabel("Iteração / Época")
    plt.ylabel("F1-score")
    plt.grid()
    plt.legend()
    plt.title("F1-score: Baseline vs Active Learning" if cv_x is None
              else "F1-score: Baseline vs Active Learning vs Cross-Validation")

    plt.savefig(save_path)
    plt.close()


# ===============================================================
# Plot B — %F1 baseline vs % imagens
# ===============================================================
def plot_efficiency(baseline_f1,
                    al_f1, al_pct,
                    cv_f1, cv_pct,
                    save_path):

    baseline_max = baseline_f1.max()
    al_relative = (al_f1 / baseline_max) * 100

    plt.figure(figsize=(8, 5))
    plt.plot(al_relative, al_pct, linewidth=2, label="Active Learning")

    if cv_f1 is not None:
        cv_relative = (cv_f1 / baseline_max) * 100
        plt.plot(cv_relative, cv_pct, linewidth=2, label="Cross Validation (média)")

    plt.xlabel("% do F1-score do baseline atingido")
    plt.ylabel("% das imagens usadas")
    plt.title("Eficiência do Active Learning")
    plt.grid()
    plt.legend()

    plt.savefig(save_path)
    plt.close()


# ===============================================================
# Função principal
# ===============================================================
def run_comparison(baseline_path,
                   al_path,
                   cv_pattern,
                   output_folder):

    ensure_dir(output_folder)

    print(f"→ Loading baseline: {baseline_path}")
    base_x, base_f1 = load_baseline(baseline_path)

    print(f"→ Loading Active Learning: {al_path}")
    al_x, al_f1, al_pct = load_active_learning(al_path)

    if cv_pattern is not None:
        print(f"→ Loading Cross-Validation: {cv_pattern}")
        cv_x, cv_f1, cv_pct = load_cross_val(cv_pattern)
    else:
        cv_x, cv_f1, cv_pct = None, None, None

    print("→ Generating grafics...")

    plot_f1_vs_iterations(
        base_x, base_f1,
        al_x, al_f1,
        cv_x, cv_f1,
        save_path=os.path.join(output_folder, "A_f1_vs_iteracoes.png")
    )

    plot_efficiency(
        baseline_f1=base_f1,
        al_f1=al_f1, al_pct=al_pct,
        cv_f1=cv_f1, cv_pct=cv_pct,
        save_path=os.path.join(output_folder, "B_eficiencia.png")
    )

    print(f"✔️ Gráficos guardados em: {output_folder}\n")


# ===============================================================
# EXECUÇÃO — ALL PATHS NOW MATCH EXACTLY YOUR FOLDER TREE
# ===============================================================
if __name__ == "__main__":

    # ============================================================
    # KAGGLE (ORIGINAL)
    # ============================================================
    run_comparison(
        baseline_path="../graphs/Kaggle/orig_all_metrics/Baseline/seed_38/training_progress.csv",
        al_path="../graphs/Kaggle/orig_all_metrics/ActiveLearning/seed_38/active_learning_progress.csv",
        cv_pattern="../graphs/Kaggle/orig_all_metrics/CrossValidation/active_learning_progress_{}.csv",
        output_folder="./plots/Kaggle/original/"
    )

    # ============================================================
    # KAGGLE (MERGED)
    # ============================================================
    run_comparison(
        baseline_path="../graphs/Kaggle/merged_all_seed/Baseline/seed_38/training_progress.csv",
        al_path="../graphs/Kaggle/merged_all_seed/ActiveLearning/seed_38/active_learning_progress.csv",
        cv_pattern="../graphs/Kaggle/merged_all_seed/CrossValidation/active_learning_progress_{}.csv",
        output_folder="./plots/Kaggle/merged/"
    )

    # ============================================================
    # RANDOM FOREST (ORIGINAL)
    # ============================================================
    run_comparison(
        baseline_path="../graphs/RandomForest/original_dataset/rf_baseline_epochs.csv",
        al_path="../graphs/RandomForest/original_dataset/active_learning_progress.csv",
        cv_pattern=None,
        output_folder="./plots/RandomForest/original/"
    )

    # ============================================================
    # RANDOM FOREST (MERGED)
    # ============================================================
    run_comparison(
        baseline_path="../graphs/RandomForest/merged_dataset/rf_baseline_epochs.csv",
        al_path="../graphs/RandomForest/merged_dataset/active_learning_progress.csv",
        cv_pattern=None,
        output_folder="./plots/RandomForest/merged/"
    )

    # ============================================================
    # EFFICIENTNET (ORIGINAL)
    # ============================================================
    run_comparison(
        baseline_path="../graphs/EfficientNet/orig_all_metrics/baseline/seed_38/training_progress.csv",
        al_path="../graphs/EfficientNet/orig_all_metrics/active_learning/seed_38/active_learning_progress.csv",
        cv_pattern=None,
        output_folder="./plots/EfficientNet/original/"
    )

    # ============================================================
    # EFFICIENTNET (MERGED)
    # ============================================================
    run_comparison(
        baseline_path="../graphs/EfficientNet/merged_all_metrics/baseline/seed_38/training_progress.csv",
        al_path="../graphs/EfficientNet/merged_all_metrics/active_learning/seed_38/active_learning_progress.csv",
        cv_pattern=None,
        output_folder="./plots/EfficientNet/merged/"
    )

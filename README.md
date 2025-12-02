# Index
1. Project Overview
2. Installation & Environment Setup
3. Folder Structure

---
 
# 1. Project Overview

This repository contains all code, notebooks, and scripts used to train, evaluate, and compare machine-learning models (Kaggle CNN, EfficientNet, Random Forest) on the HAM10000 dataset and a merged dataset. It includes baseline training, Active Learning experiments, Cross-Validation procedures, and final comparison analyses.

The project is structured into several folders, each with a specific purpose: dataset preparation, model training, metric computation, graph generation, and comparative statistical analysis.

---

# 2. Installation & Environment Setup

This project can be run using either Conda or a standard Python virtual environment.
TensorFlow and modAL require **Python 3.11**.

---

## 🔧 **Conda Environment Setup**

```bash
conda create -n HCAI_env python=3.11 -y
conda activate HCAI_env

# Install packages
conda install jupyter ipykernel
conda install numpy pandas matplotlib scikit-learn
conda install tensorflow modAL==0.4.2
# If TensorFlow causes issues
pip install tensorflow

# Register kernel
python -m ipykernel install --user --name=HCAI_env --display-name "Python (HCAI_env)"
```

---

## 🔧 **Python venv Setup**

```bash
python -m venv HCAI_env

# Windows
HCAI_env\Scripts\activate

# macOS/Linux
source HCAI_env/bin/activate

# Install packages
pip install jupyter ipykernel numpy pandas matplotlib scikit-learn tensorflow modAL==0.4.2

# Register kernel
python -m ipykernel install --user --name=HCAI_env --display-name "Python (HCAI_env)"
```

---

## 📌 After Installing

In Jupyter:

* Open any notebook (e.g., `code.ipynb`)
* **Top-right menu → Select Kernel → `Python (HCAI_env)`**

To launch Jupyter Notebook:

```bash
jupyter notebook
```

---
# 3. Folder Structure

Below is a detailed explanation of each folder and key files.

## 📁 **Root Notebooks**

* **code_hmnist_dataset.ipynb** – Notebook used to train models on the original HAM10000 dataset.
* **code_merged_dataset.ipynb** – Notebook to merge datasets and for the merged dataset training.

---

## 📁 **input**
* **hmnist_28_28_L.csv** - HMNIST dataset containing images in table form (28x28 - greyscale)
* **Train** - Dataset with images used to transform into table numbers in grey scale

---

## 📁 **HAM10000_statistics**

* **statistics.ipynb** – Computes basic statistics of the HAM10000 dataset. Note that we used hmnist version of HAM10000 that has a diferent distribution of classes. But maintained this statistics for this dataset.

---

## 📁 **Graphs**

Contains all results produced by the training procedures for each model.

### 📁 *Kaggle*

* **Baseline/** – Metrics and results from the baseline CNN model.
* **ActiveLearning/** – Results from the Active Learning strategy.
* **CrossValidation/** – All 5-fold cross-validation results.

  * **kfolds/** – Contains per-fold results.

    * **kfold_statistics.ipynb** – Creates the median values of the 5 folds - plots.
    * **median_values.py** – Script used to compute fold medians.

### 📁 *RandomForest*

* **Baseline/** – Baseline Random Forest metrics.
* **ActiveLearning/** – Random Forest Active Learning results.

### 📁 *EfficientNet*

* **Baseline/** – EfficientNet baseline metrics.
* **ActiveLearning/** – Active Learning results.
* **do_graph.py** – Script used only to save graphs as PNG. This could be incorporated into the notebook, but is kept for now.

### Additional Scripts

* **generate_table_final_values.py** – Generates the final metrics table summarizing the performance of each model.
* **final_metrics_table.csv** – Output table containing the final performance metrics.

---

## 📁 **Comparisons**

Contains the notebooks and plots used for final report figures.

* **comparisonStatistics.ipynb** – Builds the two graphs included in the results section comparing image percentage vs F1 score.
* **images_percentages_values.ipynb** – Computes how much data each Active Learning setup requires to achieve 80% and 90% of the baseline F1-score.
* **image_percentages_values.csv** – Resulting CSV from the above.

### 📁 *plots*

Contains sub-folders with model-specific comparison figures:

* **Kaggle/**
* **RandomForest/**
* **EfficientNet/**

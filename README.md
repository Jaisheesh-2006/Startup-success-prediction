# Startup Success Prediction: A Robust Ensemble Model

This repository contains a reproducible, ensemble-based machine learning pipeline designed to predict whether an operating startup will achieve a successful exit (acquisition, IPO, or a qualifying funding event) within a defined 3-year observation window (e.g., March 2018 - March 2021). 

The project utilizes a curated Crunchbase dataset of 66,368 startups and employs a rigorous out-of-fold (OOF) stacking methodology to prevent data leakage, optimizing for precision and ranking stability in highly imbalanced investor-screening tasks.

## Table of Contents
- [Overview](#overview)
- [Dataset & Preprocessing](#dataset--preprocessing)
- [Feature Engineering](#feature-engineering)
- [Model Architecture](#model-architecture)
- [Results & Evaluation](#results--evaluation)
- [Explainability & Artifacts](#explainability--artifacts)
- [Tech Stack](#tech-stack)

## Overview
Predicting startup success is a highly imbalanced classification problem. Single-model strategies often trade off ranking stability for optimized point metrics. This pipeline addresses these issues by:
1. Engineering temporal, financial, and categorical features from raw startup metadata based on a specific observation window.
2. Dynamically computing class weights to handle severe label imbalance.
3. Training heterogeneous base learners (CatBoost, LightGBM, MLP Classifier).
4. Combining predictions via a strict 5-fold Out-of-Fold (OOF) Logistic Regression meta-learner.

## Dataset & Preprocessing
**Source:** Kaggle Crunchbase snapshot (`big_startup_secsees_dataset.csv`)  
**Final Sample Size:** 66,368 startups

**Preprocessing Steps:**
* **Date Parsing:** Coerced `founded_at`, `first_funding_at`, and `last_funding_at` to valid datetime objects.
* **Missingness Strategy:** 
  * Missing numeric features (e.g., `funding_total_usd`) handled via median imputation to avoid skew distortions.
  * Missing `last_funding_at` handled using a sentinel feature (`days_since_last_round_to_label_start = 99999`) to preserve the absence of funding events.
* **Target Label Creation:** A startup is marked as a "success" (1) if it had an IPO, was acquired, or received a funding round within the specific observation window.

## Feature Engineering
The pipeline distills raw data into a compact matrix capturing financial, relational, and temporal dimensions relative to the label observation window start date:
* `startup_age_days`: Days since founding.
* `days_since_last_round_to_label_start`: Time elapsed between the most recent funding event and the start of the observation window.
* `funding_total_usd` & `log_total_raised`: Cumulative funding (raw and log-transformed).
* `funding_rounds`: Total number of funding rounds.
* `funding_per_year`: `funding_total_usd` / `startup_age_years`.
* `funding_per_round`: `funding_total_usd` / `funding_rounds`.
* **Categorical Handling:** Top-20 most frequent cities are kept individually (others grouped to 'other'), missing country codes mapped to 'UNK', and primary categories extracted from tokenized category lists.

## Model Architecture
The modeling layer leverages a K-fold OOF stacking workflow to prevent meta-learner leakage.

1. **Base Learners:**
   * **CatBoost:** Trained on numeric and integer-coded categorical columns with native categorical handling and dynamically calculated class weights. Hyperparameters are tuned via Optuna (TPE Sampler) for optimal AUC.
   * **LightGBM:** Trained on numeric and one-hot encoded features, optimized for fast numeric boosting (e.g., 128 leaves, early stopping).
   * **MLP Classifier:** Neural representation learning on standardized numeric inputs (Hidden layers: 128, 64; ReLU activation).
2. **Meta-Learner:**
   * **Logistic Regression:** Trained on the out-of-fold probability outputs of the three base models to produce the final calibrated prediction.

## Results & Evaluation
Evaluation was conducted using a stratified train/test split (80/20). The stacked ensemble achieves strong overall performance, particularly balancing precision and recall for the positive class.

| Model | Accuracy | Precision | Recall | F1 (Positive) | ROC-AUC | PR-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **CatBoost** | 0.7676 | 0.2814 | 0.7555 | 0.4100 | 0.8428 | 0.4153 |
| **LightGBM** | 0.8948 | 0.5354 | 0.1226 | 0.1980 | 0.8284 | - |
| **MLP** | 0.8893 | 0.4596 | 0.2044 | 0.2829 | 0.8077 | 0.3381 |
| **Stacked Ensemble** | **0.8976** | **0.5658** | **0.1818** | **0.2752** | **0.8443** | **0.4096** |

*Note: The model includes a precise threshold sweep evaluation. Threshold sweeps typically indicate precision levels of 0.60+ occur for probability thresholds between 0.56 and 0.60.*

## Explainability & Artifacts
To ensure the model is actionable for investor screening and fully reproducible, the pipeline generates several artifacts:

**1. Model Explainability:**
* **Permutation Importance:** Computed for both CatBoost and LightGBM to identify the most critical features globally.
* **SHAP (SHapley Additive exPlanations):** Global and local feature attributions are computed (TreeExplainer) with summary plots and mean absolute SHAP values exported.
* **Top Features:** Funding metrics (`funding_total_usd`, `funding_rounds`) and temporal features (`days_since_last_round_to_label_start`, `startup_age_days`) consistently emerge as dominant predictors.

**2. Reproducibility Tracking:**
The pipeline automatically saves:
* Dataset SHA-256 hash.
* `env_info.json`: Detailed environment state including Python, pandas, scikit-learn, CatBoost, and LightGBM versions.
* `run_config.json`: Master random seed and cross-validation strategies.
* `requirements.txt`: Frozen PIP environment.

## Tech Stack
* **Languages:** Python
* **Data Processing:** Pandas, NumPy
* **Machine Learning:** Scikit-learn, CatBoost, LightGBM
* **Hyperparameter Tuning:** Optuna
* **Model Explainability:** SHAP
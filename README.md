# Customer Churn Prediction

**Type:** Binary Classification (Imbalanced)
**Status:** ✅ Done

## Problem
Predict which telecom customers will churn, using demographic, account, and service-usage features.

## Dataset
Kaggle Telco Customer Churn — https://www.kaggle.com/datasets/blastchar/telco-customer-churn
(`WA_Fn-UseC_-Telco-Customer-Churn.csv` — not included in this repo; download separately and place in the project folder to run the notebook)

## Models Tried
Logistic Regression, Random Forest (default + tuned), XGBoost, Neural Network (Keras)

## Approach
1. EDA + manual encoding of binary Yes/No columns; one-hot encoding for nominal categoricals (`InternetService`, `Contract`, `PaymentMethod`) — avoids implying false ordinal relationships that plain `LabelEncoder` would introduce.
2. Caught a hidden data issue: `TotalCharges` is stored as a string with ~11 blank rows (new customers, 0 tenure) — dropped these rows and explicitly cast the column to numeric.
3. Stratified train/test split (`stratify=y`) — Churn is imbalanced (~27% positive).
4. Trained Logistic Regression, Random Forest, XGBoost, and a Keras Neural Network on the identical split, all with class-imbalance handling (`class_weight="balanced"` / `scale_pos_weight`).
5. Evaluated all four with Accuracy, Precision, Recall, F1, and ROC-AUC — not just accuracy, since accuracy is misleading on imbalanced targets.
6. Tuned Random Forest with `RandomizedSearchCV`, explicitly optimizing for **Recall** (not a generic score) since missing a real churner is costlier than a false alarm in this business context.

## Key Concepts I Can Explain
Bagging vs boosting, OOB error, class imbalance handling (`class_weight`, `scale_pos_weight`), why accuracy is misleading on imbalanced data, precision-recall tradeoff, ROC-AUC vs F1 vs Recall (and when each is the right metric to optimize for), one-hot encoding vs label encoding for nominal features, RandomizedSearchCV vs GridSearchCV, early stopping for neural networks

## Results

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.7619 | 0.5344 | 0.8102 | **0.6440** | **0.8493** |
| Random Forest (tuned for Recall) | 0.7377 | 0.5040 | **0.8342** | 0.6284 | 0.8392 |
| Neural Network | 0.7512 | 0.5218 | 0.7674 | 0.6212 | 0.8418 |
| XGBoost | 0.7576 | 0.5333 | 0.7059 | 0.6076 | 0.8366 |
| Random Forest (default) | 0.7626 | 0.5463 | 0.6310 | 0.5856 | 0.8290 |

**Key finding:** Logistic Regression — the simplest model tested — achieves the best overall balance (highest F1 and ROC-AUC), beating Random Forest, XGBoost, and a Neural Network. Random Forest, when explicitly tuned to maximize Recall (`max_depth=3`, `min_samples_leaf=3` — notably *shallower* trees than default), can exceed Logistic Regression's Recall (0.834 vs 0.810), but only by sacrificing Precision and Accuracy, both dropping to the lowest values across all five models. **Which model "wins" depends on the business objective:** minimizing missed churners favors the tuned Random Forest; best overall balance favors Logistic Regression.

## Debugging Findings

1. **Classification report heatmap bug:** originally plotted `df` (the raw dataset) instead of `rep` (the actual classification report) — ran without error, produced a meaningless heatmap. Same "right intention, wrong variable a few cells later" pattern as bugs found in the House Price and Titanic projects.
2. **False ordinality from `LabelEncoder`:** `InternetService`, `Contract`, and `PaymentMethod` are nominal categories, but `LabelEncoder` assigned arbitrary integer order, silently implying relationships like "Fiber optic > DSL" that don't exist. Fixed with one-hot encoding.
3. **Missing `stratify=y`** on an imbalanced target — added, consistent with the Titanic project's lesson.
4. **Implicit dtype casting:** `TotalCharges` remained `object` dtype after filtering blank rows; `MinMaxScaler` happened to work anyway via sklearn's internal casting, but this was fragile, undocumented behavior — made explicit.
5. **Neural network had no reproducibility, no imbalance handling, and no overfitting visibility:** no random seed, no `class_weight`, no validation tracking, no early stopping across 100 fixed epochs. Fixed by adding all four.
6. **Bias-variance tradeoff observed directly in tree depth:** `RandomizedSearchCV` optimizing for Recall selected the *shallowest* available `max_depth` (3) — deeper/default trees were overfitting the majority class, suppressing Recall on the minority (churn) class. Same underlying mechanism as Ridge's `alpha` in the House Price project, just expressed through tree depth instead of a regularization penalty.
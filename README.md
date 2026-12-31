# 🏦 Bank Term Deposit Subscription Predictor

## Live Demo
[![Run on Streamlit](https://img.shields.io/badge/Run%20on-Streamlit-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://bank-pred-tender.streamlit.app/)
---

## a. Project Description

### Background

Direct marketing campaigns (such as phone calls) are a primary method for banks to promote term deposit subscriptions. However, contacting customers indiscriminately is resource-intensive and yields low conversion rates—in this dataset, only **\~11.3%** of contacted clients subscribe to a term deposit.

### Objectives

This project aims to build and compare machine learning classification models capable of predicting whether a client will subscribe to a bank term deposit (`y`: `yes` = 1, `no` = 0) based on demographic, economic, and campaign-related features. By accurately identifying high-likelihood prospects, banking institutions can:

* **Optimize marketing spend** by reducing calls to uninterested clients.

* **Increase conversion rates** by prioritizing high-probability leads.

* **Avoid data leakage** by excluding post-call information (such as call `duration`).

## b. Installation Steps

Follow these steps to set up the project locally and run the web application or training notebook.

### 1. Clone the Repository

```
git clone https://github.com/BaskaraPR/bank-pred.git
cd bank-pred

```

### 2. Create a Virtual Environment (Recommended)

```
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate

```

### 3. Install Dependencies

```
pip install -r requirements.txt

```

*(Core dependencies include `pandas`, `numpy`, `scikit-learn`, `xgboost`, `matplotlib`, `seaborn`, and `joblib`, plus `streamlit` or your chosen web framework for deployment.)*

### 4. Run the Application / Notebook

* **To launch the web application** (e.g., Streamlit):

  ```
  streamlit run app.py
  
  ```

* **To retrain the models**:
  Open and run `uap_ml.ipynb` in Jupyter Notebook or Google Colab with `bank-additional-full.csv` in the project directory. This will export:

  * `random_forest_model.pkl`

  * `xgboost_model.pkl`

## c. Model Description

Both models are wrapped in a **Scikit-Learn `Pipeline`** with a `ColumnTransformer` that applies `OneHotEncoder(handle_unknown='ignore', drop='first')` to categorical features while passing numerical features through directly. To handle the severe class imbalance (\~88.7% `no` vs. \~11.3% `yes`), both models apply class-imbalance weighting.

### Data Preprocessing & Feature Engineering

* Removed missing values and duplicate records.

* Dropped `duration` to prevent data leakage (call length is only known after a call ends).

* Engineered `was_previously_contacted` (`1` if `pdays != 999`, else `0`).

* Performed a stratified 80/20 train-test split (`random_state=42`).

### 1. Random Forest Classifier (`random_forest_model.pkl`)

An ensemble **bagging** algorithm that constructs multiple independent decision trees in parallel and aggregates their predictions.

* `n_estimators=200`: Uses 200 trees to stabilize predictions and reduce variance.

* `max_depth=12`: Caps tree depth to prevent overfitting.

* `min_samples_leaf=5`: Ensures each leaf contains at least 5 samples for better generalization.

* `class_weight='balanced'`: Penalizes errors on the minority class (`1`) proportionally to class frequency.

### 2. XGBoost Classifier (`xgboost_model.pkl`)

An ensemble **boosting** algorithm that builds shallow decision trees sequentially, where each new tree corrects the residual errors of the previous ensemble.

* `n_estimators=200`: Trains 200 sequential boosting rounds.

* `learning_rate=0.05`: Shrinks each tree's contribution to improve generalization.

* `max_depth=5`: Uses shallow "weak learners" to minimize overfitting.

* `subsample=0.8` & `colsample_bytree=0.8`: Introduces row and feature subsampling per tree for robustness.

* `scale_pos_weight`: Set dynamically to `(train_y == 0).sum() / (train_y == 1).sum()` to balance the positive class gradient.

## d. Results and Analysis

Because the dataset is heavily imbalanced, **accuracy alone is misleading** (a naive model predicting only `0` would achieve \~88.7% accuracy). Therefore, evaluation focuses heavily on **Recall**, **Precision**, and **F1-Score** for the positive class (`1` — subscribed).

### Evaluation Metrics Comparison (Test Set: 8,236 Samples)

| Metric | Random Forest | XGBoost | Winner | 
| ----- | ----- | ----- | ----- | 
| **Overall Accuracy** | **86.10%** | 84.71% | Random Forest | 
| **Class `1` Precision** *(Correct positive predictions)* | **0.42** | 0.39 | Random Forest | 
| **Class `1` Recall** *(Actual subscribers identified)* | 0.63 | **0.65** | XGBoost | 
| **Class `1` F1-Score** *(Harmonic mean)* | **0.51** | 0.49 | Random Forest | 
| **Class `0` F1-Score** | **0.92** | 0.91 | Random Forest | 
| **Macro Avg F1-Score** | **0.71** | 0.70 | Random Forest | 
| **Weighted Avg F1-Score** | **0.87** | 0.86 | Random Forest | 

### Confusion Matrix Breakdown

| Prediction Outcome | Random Forest | XGBoost | 
| ----- | ----- | ----- | 
| **True Negatives (TN)** *(Actual `0`, Predicted `0`)* | **6,502** | 6,370 | 
| **False Positives (FP)** *(Actual `0`, Predicted `1`)* | **806** | 938 | 
| **False Negatives (FN)** *(Actual `1`, Predicted `0`)* | 339 | **321** | 
| **True Positives (TP)** *(Actual `1`, Predicted `1`)* | 589 | **607** | 

### Confusion Matrices
| Random Forest | XGBoost |
| :---: | :---: |
| ![Random Forest Confusion Matrix](assets/random_forest_cm.png) | ![XGBoost Confusion Matrix](assets/xgboost_cm.png) |

### Learning Curves
| Model | Log Loss | Accuracy |
| :--- | :---: | :---: |
| **Random Forest** | ![Random Forest Log Loss](assets/random_forest_loss.png) | ![Random Forest Accuracy](assets/random_forest_acc.png) |
| **XGBoost** | ![XGBoost Log Loss](assets/xgboost_loss.png) | ![XGBoost Accuracy](assets/xgboost_acc.png) |

### Key Takeaways

* **Random Forest** achieves better overall balance: it yields higher overall accuracy (**86.10%**), higher precision (**0.42**), a higher F1-score (**0.51**) for class `1`, and **132 fewer false positives** than XGBoost.

* **XGBoost** is slightly more aggressive at capturing potential subscribers: it achieves higher recall (**0.65** vs. **0.63**), successfully identifying **18 more actual subscribers**, at the cost of more false alarms.

* **Recommendation:** Choose **Random Forest** when call-center bandwidth is limited and precision matters most; choose **XGBoost** when maximizing total subscriber capture is the top priority.

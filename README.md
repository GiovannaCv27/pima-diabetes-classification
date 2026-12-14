# pima-diabetes-classification
Predicting diabetes from 8 clinical measurements: Logistic Regression, Decision Tree, and Random Forest, with threshold tuning that raised recall from 50% to 80%.

# Predicting Diabetes in Pima Indian Women

**Question:** How well can eight routine measurements predict the recorded diabetes outcome, and how does lowering the decision threshold change how many positive cases we detect?
A model like this could help decide who needs confirmatory testing. It does not replace a doctor.

> Final project for Applied Machine Learning (Dec 2026). Analysis, modeling, and presentation led by Giovanna Calabrese Villanueva, with Zion Bennett and Maria Saldarriaga.

## Data
- Pima Indians Diabetes Database (NIDDK; Smith et al., 1988), via UCI / Kaggle
- 768 women of Pima Indian heritage, aged 21+; 8 numeric measurements + outcome
- 34.9% positive (268 of 768); predicting "no diabetes" for everyone gives 65% accuracy and 0% recall

## Data preparation
- Pandas reported no missing values, but **49% of rows had impossible zeros** (e.g., glucose or BMI of 0). Treated them as missing.
- Median imputation inside each model's pipeline, so values are learned from training data only (no leakage)
- IQR check flagged 84 rows; kept them, since extreme values are not proof of a recording error
- Standardized predictors for Logistic Regression only

## Approach
1. Exploratory analysis: distributions, glucose vs. BMI, correlation matrix
2. 80/20 stratified train/test split
3. Three models: Logistic Regression, Decision Tree (depth 4), Random Forest (100 trees)
4. Stratified 5-fold cross-validation on the training set; test set reserved for final evaluation
5. **Threshold tuning:** chose the highest threshold reaching ≥75% recall on cross-validated training predictions
6. Implemented the sigmoid by hand to verify scikit-learn's probabilities (z = −2.96 → P = 0.05)

## Results (held-out test set, 154 patients, 54 positive)
| Model | Accuracy | Precision | Recall | F1 | ROC AUC |
|---|---|---|---|---|---|
| Logistic Regression | 0.708 | 0.600 | 0.500 | 0.545 | 0.813 |
| Decision Tree | **0.786** | **0.698** | **0.685** | **0.692** | 0.789 |
| Random Forest | 0.766 | 0.696 | 0.593 | 0.640 | **0.821** |

**Lowering the threshold from 0.50 to 0.30 (Logistic Regression):**
| Threshold | Detected | Missed | False positives | Recall |
|---|---|---|---|---|
| 0.50 | 27 | 27 | 18 | 50% |
| 0.30 | **43** | **11** | 29 | **80%** |

- **Glucose** was the strongest predictor (r ≈ 0.49), followed by BMI (0.31)
- The lower threshold caught **16 more positive cases** at the cost of 11 more false positives

## Extra: K-Means clustering
With the outcome hidden, K-Means (k = 2) on standardized measurements produced one cluster with a much higher share of positive cases, but neither cluster separated the outcomes cleanly. Visualized with PCA (two components explain about 47% of variance).

## Limitations and next steps
- Nearly half of insulin values were imputed; next step is to compare with a method that also tracks which values were missing
- Small test set (54 positive cases) from one specific population; results need validation on independent data
- The right threshold depends on the real cost of a missed case vs. a false alarm

## Tools
Python · pandas · NumPy · scikit-learn · Matplotlib · seaborn · Google Colab

## References
- Smith, J. W., et al. (1988). Using the ADAP learning algorithm to forecast the onset of diabetes mellitus. *Proc. Symposium on Computer Applications and Medical Care*, 261–265.
- Pedregosa, F., et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.

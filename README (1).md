# 🏠 Predictive Analytics — House Price Forecasting

> A complete end-to-end machine learning project that predicts house sale prices using regression models, built on the Kaggle House Prices dataset.

---

## 📌 Project Overview

This project demonstrates a full supervised machine learning pipeline — from raw messy data to a deployed prediction model. The goal is to predict the final sale price of residential homes in Ames, Iowa, based on 79 features describing every aspect of the property.

**Type:** Supervised Regression  
**Dataset:** [House Prices — Advanced Regression Techniques (Kaggle)](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)  
**Target Variable:** `SalePrice` (continuous, in USD)

---

## 🎯 Learning Objectives

- Understand the full ML pipeline from raw data to predictions
- Practice data cleaning, imputation, and outlier handling
- Learn feature engineering and encoding techniques
- Train and compare multiple regression models
- Evaluate model accuracy using RMSE, MAE, and R²
- Visualize predictions and feature importances

---

## 📁 Project Structure

```
house-price-prediction/
│
├── data/
│   ├── train.csv              # Training data (1460 rows, 81 columns)
│   └── test.csv               # Test data for final predictions (1459 rows)
│
├── notebooks/
│   └── house_price_model.ipynb   # Main Jupyter notebook (all steps)
│
├── outputs/
│   └── submission.csv         # Final predictions for Kaggle submission
│
├── requirements.txt           # Python dependencies
└── README.md                  # This file
```

---

## ⚙️ Setup & Installation

### 1. Clone or download this project

```bash
git clone https://github.com/your-username/house-price-prediction.git
cd house-price-prediction
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the dataset

Go to [Kaggle](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data), download `train.csv` and `test.csv`, and place them in the `data/` folder.

### 4. Launch Jupyter Notebook

```bash
jupyter notebook notebooks/house_price_model.ipynb
```

---

## 📦 Requirements

```
pandas>=1.5.0
numpy>=1.23.0
matplotlib>=3.6.0
seaborn>=0.12.0
scikit-learn>=1.2.0
xgboost>=1.7.0
jupyter>=1.0.0
```

Or install all at once:

```bash
pip install pandas numpy matplotlib seaborn scikit-learn xgboost jupyter
```

---

## 🔄 Pipeline Steps

| Step | Description |
|------|-------------|
| **1. Load Data** | Import train/test CSVs, inspect shape and data types |
| **2. EDA** | Analyze missing values, distributions, and correlations |
| **3. Clean Data** | Impute missing values, remove outliers, fix data types |
| **4. Feature Engineering** | Create `TotalSF`, `TotalBaths`, `HouseAge`, encode categoricals |
| **5. Train/Test Split** | 80/20 split, apply StandardScaler for linear models |
| **6. Model Training** | Train 5 models: Linear, Ridge, Lasso, Random Forest, XGBoost |
| **7. Evaluation** | Compare RMSE, R², MAE; run 5-fold cross-validation |
| **8. Visualization** | Actual vs predicted, residuals, feature importance plots |
| **9. Submission** | Retrain on full data, reverse log transform, export CSV |

---

## 🧠 Models Used

| Model | Type | Key Strength |
|-------|------|--------------|
| `LinearRegression` | Linear | Baseline, fully interpretable |
| `Ridge (L2)` | Regularized Linear | Handles multicollinear features |
| `Lasso (L1)` | Regularized Linear | Automatic feature selection |
| `RandomForestRegressor` | Ensemble (bagging) | Robust, handles non-linearity |
| `XGBRegressor` | Ensemble (boosting) | Best accuracy on tabular data |

---

## 📊 Key Features Engineered

| Feature | Formula | Why it helps |
|---------|---------|--------------|
| `TotalSF` | `TotalBsmtSF + 1stFlrSF + 2ndFlrSF` | Total living space is the #1 price driver |
| `TotalBaths` | `FullBath + 0.5×HalfBath + BsmtFullBath + ...` | Consolidated bathroom count |
| `HouseAge` | `YrSold - YearBuilt` | Newer houses command higher prices |
| `IsRemodeled` | `1 if YearRemodAdd != YearBuilt` | Remodeled homes have a price premium |
| `HasPool` | `1 if PoolArea > 0` | Binary flag for luxury feature |
| `HasGarage` | `1 if GarageArea > 0` | Binary flag for common amenity |

---

## 📈 Results

| Model | Validation RMSE | R² Score |
|-------|-----------------|----------|
| Linear Regression | ~0.148 | ~0.856 |
| Ridge (L2) | ~0.135 | ~0.876 |
| Lasso (L1) | ~0.133 | ~0.879 |
| Random Forest | ~0.140 | ~0.867 |
| **XGBoost** | **~0.118** | **~0.912** |

> RMSE is on the log-transformed scale. Lower is better. R² closer to 1.0 is better.

**Kaggle leaderboard score (RMSLE): ~0.12–0.14** — approximately top 30% without tuning.

---

## 💡 Key Concepts Explained

**Why log-transform SalePrice?**  
Raw house prices are right-skewed (a few mansions pull the tail). Log-transforming creates a symmetric bell-curve distribution that linear regression handles much better. We use `np.log1p()` and reverse with `np.expm1()` at the end.

**Why fill missing values with `'None'` not the mode?**  
In this dataset, `NaN` in columns like `PoolQC`, `Fence`, and `GarageType` means the house **doesn't have that feature** — not that the data is unknown. Filling with `'None'` creates a meaningful new category instead of incorrectly implying the feature exists.

**Why merge train and test before preprocessing?**  
To ensure categorical columns get the same encoding across both sets. If a neighborhood appears only in the test set, it would be unknown to a model trained on train-only encodings.

**Why scale features for linear models only?**  
Linear/Ridge/Lasso use distances and coefficients — feature magnitude matters. Tree-based models (Random Forest, XGBoost) split on thresholds, making them scale-invariant.

---

## 🚀 How to Improve Further

- **Hyperparameter tuning** — Use `Optuna` or `GridSearchCV` on XGBoost parameters
- **Model stacking** — Blend Ridge + Random Forest + XGBoost predictions
- **More feature engineering** — Neighborhood price medians, polynomial terms
- **Skewness correction** — Apply Box-Cox transform to skewed numeric features
- **Try LightGBM** — Often faster than XGBoost with similar accuracy

---

## 📚 References

- [Kaggle Competition Page](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques)
- [Scikit-learn Documentation](https://scikit-learn.org/stable/)
- [XGBoost Documentation](https://xgboost.readthedocs.io/)
- [Ames Housing Dataset Paper — De Cock, 2011](http://jse.amstat.org/v19n3/decock.pdf)

---

## 📄 License

This project is open source and available under the [MIT License](LICENSE).

---

*Built as a learning project for predictive modeling and data-driven forecasting.*

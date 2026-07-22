# 🏡 Boston Housing Price Prediction using Linear & Regularized Regression

> A complete machine learning pipeline for predicting Boston housing prices using Linear Regression, Ridge Regression, Lasso Regression, and Elastic Net. The project covers exploratory data analysis (EDA), feature engineering, regularization techniques, hyperparameter tuning, and model evaluation using Scikit-learn.

![Python](https://img.shields.io/badge/Python-3.10-blue)
![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-Machine_Learning-orange)
![Regression](https://img.shields.io/badge/Regression-Linear_Models-green)
![EDA](https://img.shields.io/badge/EDA-Data_Analysis-red)
![Master](https://img.shields.io/badge/Master-MIV-lightgrey)

---

# 📖 Overview

This project presents a complete **machine learning regression pipeline** for predicting housing prices using the famous **Boston Housing Dataset**.

The notebook walks through every important stage of a supervised regression problem, from data exploration and visualization to model training, regularization, hyperparameter optimization, and final evaluation.

Several regression algorithms are compared:

- 📈 Ordinary Least Squares (OLS)
- 🛡️ Ridge Regression
- ✂️ Lasso Regression
- ⚖️ Elastic Net Regression

The project emphasizes the importance of **regularization** to reduce overfitting and improve model generalization.

Developed as part of the **Master's Program in Image Processing & Artificial Intelligence (MIV)** at **USTHB**.

---

# ✨ Features

- 🏡 Boston Housing price prediction
- 📊 Complete Exploratory Data Analysis (EDA)
- 📉 Correlation analysis
- 🔥 Heatmap visualization
- 📦 Feature scaling using StandardScaler
- 📈 Ordinary Least Squares Regression
- 🛡️ Ridge Regression
- ✂️ Lasso Regression
- ⚖️ Elastic Net Regression
- 🎯 Hyperparameter tuning using GridSearchCV
- 📊 Regression metrics evaluation
- 📈 Coefficient analysis
- 📉 Model comparison
- 💡 Feature importance interpretation

---

# 📑 Project Report

## Project Objective

Housing price prediction is one of the most common applications of regression in machine learning.

Real estate prices depend on numerous factors such as:

- Crime rate
- Property tax
- Number of rooms
- Accessibility
- Air pollution
- Distance to employment centers
- School quality
- Population density

The objective of this project is to build regression models capable of accurately estimating the median value of homes in Boston suburbs.

Unlike classification problems, this task predicts a **continuous numerical value**, making it a regression problem.

The target variable is:

**MEDV — Median Value of Owner-Occupied Homes**

---

# 📊 Dataset

The project uses the classic **Boston Housing Dataset**, containing information collected from suburbs around Boston.

The dataset contains:

- 506 observations
- 13 input features
- 1 target variable

Some important attributes include:

- CRIM — Per capita crime rate
- ZN — Residential land zoning
- INDUS — Non-retail business area
- CHAS — Charles River dummy variable
- NOX — Nitric oxide concentration
- RM — Average number of rooms
- AGE — Age of houses
- DIS — Distance to employment centers
- TAX — Property tax rate
- PTRATIO — Student-teacher ratio
- LSTAT — Percentage of lower status population
- MEDV — Median house value (Target)

---

# 🔬 Why Linear Regression?

Linear Regression is one of the most fundamental supervised learning algorithms.

It models the relationship between independent variables and the target by fitting a linear equation.

Advantages include:

- Simple and interpretable
- Fast training
- Easy coefficient interpretation
- Strong baseline model
- Works well for many regression problems

However, ordinary linear regression can suffer from:

- Overfitting
- Multicollinearity
- High variance

These limitations motivate the use of regularization techniques.

---

# 🛡️ Why Regularization?

When features are highly correlated, ordinary least squares may produce unstable coefficients.

Regularization addresses this issue by adding a penalty to the loss function.

Benefits include:

- Reduced overfitting
- Better generalization
- Smaller coefficient values
- Improved numerical stability
- Better handling of multicollinearity

This project compares three popular regularized regression techniques.

---

# 📈 Ordinary Least Squares (OLS)

OLS minimizes the Residual Sum of Squares (RSS):

- Fits a linear relationship
- No penalty term
- Highly interpretable
- Sensitive to correlated features

It serves as the baseline model for comparison.

---

# 🛡️ Ridge Regression

Ridge Regression introduces an **L2 regularization** penalty.

Characteristics:

- Shrinks coefficients
- Reduces variance
- Handles multicollinearity effectively
- Keeps all features in the model

Ridge is particularly useful when most variables contribute to the prediction.

---

# ✂️ Lasso Regression

Lasso Regression applies an **L1 regularization** penalty.

Unlike Ridge, Lasso can:

- Shrink coefficients to zero
- Automatically perform feature selection
- Produce sparse models
- Improve interpretability

This makes it useful when only a subset of features is truly important.

---

# ⚖️ Elastic Net Regression

Elastic Net combines both Ridge and Lasso penalties.

Advantages include:

- Handles correlated features better than Lasso
- Performs feature selection
- Provides stable coefficients
- Balances L1 and L2 penalties

The model introduces two hyperparameters:

- alpha
- l1_ratio

Both are optimized using GridSearchCV.

---

# ⚙️ Training Strategy

The project follows a complete supervised learning workflow.

---

## 1️⃣ Data Loading

The Boston Housing dataset is loaded from OpenML using Scikit-learn.

---

## 2️⃣ Exploratory Data Analysis

The notebook investigates:

- Dataset dimensions
- Data types
- Missing values
- Statistical summaries
- Histograms
- Target distribution
- Boxplots

---

## 3️⃣ Correlation Analysis

Relationships between variables are explored using:

- Pearson correlation
- Correlation matrix
- Heatmap
- Pair plots

These visualizations help identify important predictors and multicollinearity.

---

## 4️⃣ Data Preparation

The dataset is divided into:

- Feature matrix (X)
- Target vector (y)

A train-test split is then performed.

---

## 5️⃣ Feature Scaling

Features are standardized using **StandardScaler**.

Scaling is especially important for:

- Ridge Regression
- Lasso Regression
- Elastic Net

since these algorithms are sensitive to feature magnitudes.

---

## 6️⃣ Model Training

The following models are trained:

- Linear Regression
- Ridge Regression
- Lasso Regression
- Elastic Net

Each model learns the relationship between housing characteristics and property prices.

---

## 7️⃣ Hyperparameter Tuning

Elastic Net hyperparameters are optimized using:

- GridSearchCV
- 10-fold Cross Validation

Parameters explored include:

- alpha
- l1_ratio
- max_iter

The best model is selected automatically.

---

## 8️⃣ Model Evaluation

Performance is evaluated using:

- Mean Squared Error (MSE)
- Coefficient of Determination (R² Score)

Regression coefficients are also analyzed for interpretability.

---

# 📊 Evaluation Strategy

Several complementary metrics are used:

- Mean Squared Error (MSE)
- R² Score
- Regression coefficients
- Cross-validation
- Hyperparameter optimization

Together, these metrics provide a complete understanding of model performance.

---

# 🏗️ Pipeline

## 1️⃣ Load Dataset

- Boston Housing Dataset
- Data inspection
- DataFrame creation

---

## 2️⃣ Exploratory Data Analysis

- Histograms
- Boxplots
- Descriptive statistics
- Missing value analysis

---

## 3️⃣ Correlation Analysis

- Pearson correlation
- Heatmap
- Pair plots

---

## 4️⃣ Data Preprocessing

- Feature selection
- Train/Test split
- Standardization

---

## 5️⃣ Regression Modeling

- OLS
- Ridge
- Lasso
- Elastic Net

---

## 6️⃣ Hyperparameter Optimization

GridSearchCV searches for the best:

- alpha
- l1_ratio
- max_iter

using cross-validation.

---

## 7️⃣ Model Evaluation

Performance metrics:

- Mean Squared Error
- R² Score

Coefficient comparisons help explain feature influence.

---

# 📂 Project Structure

```text
Boston-Housing-Price-Prediction-Using-Linear-and-Regularized-Regression/
│
├── TP1.ipynb
├── figures/
│   ├── histograms.png
│   ├── heatmap.png
│   ├── pairplot.png
│   └── boxplot.png
│
├── models/
│   ├── linear_regression.pkl
│   ├── ridge_model.pkl
│   ├── lasso_model.pkl
│   └── elastic_net_model.pkl
│
├── results/
│   ├── coefficients.csv
│   ├── evaluation_metrics.txt
│   └── best_parameters.txt
│
└── README.md
```

---

# ▶️ Running the Project

Install the required packages

```bash
pip install numpy pandas matplotlib seaborn scipy scikit-learn
```

Launch Jupyter Notebook

```bash
jupyter notebook TP1.ipynb
```

or open the notebook in Google Colab.

---

# ✅ Strengths

- Complete machine learning workflow
- Extensive exploratory data analysis
- Multiple regression models
- Regularization comparison
- Hyperparameter optimization
- Cross-validation
- High interpretability
- Well-structured implementation
- Excellent educational project

---

# ⚠️ Limitations

- Uses a relatively small dataset
- Linear models cannot capture highly nonlinear relationships
- Boston Housing Dataset is deprecated for ethical concerns
- Performance depends on feature quality

---

# 🚀 Future Improvements

- Random Forest Regression
- Gradient Boosting Regression
- XGBoost
- LightGBM
- CatBoost
- Support Vector Regression
- Polynomial Regression
- Feature Engineering
- SHAP Explainability
- Automated ML Pipeline
- Model Deployment using Flask or FastAPI

---

# 🛠️ Technologies Used

- Python
- NumPy
- Pandas
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn
- Jupyter Notebook
- OpenML

---

# 📚 References

- Scikit-learn Documentation
- OpenML Boston Housing Dataset
- Hastie, Tibshirani & Friedman — *The Elements of Statistical Learning*
- Géron, Aurélien — *Hands-On Machine Learning with Scikit-Learn, Keras & TensorFlow*
- Bishop, Christopher — *Pattern Recognition and Machine Learning*

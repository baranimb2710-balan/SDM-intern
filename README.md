# SDM Internship — Data Science & Machine Learning Portfolio

A structured collection of weekly hands-on assignments, mathematical foundations, exploratory data analysis, feature engineering experiments, data preprocessing pipelines, supervised ML models, an end-to-end predictive modeling mini project, deployment pipelines, and hyperparameter tuning studies built during the internship program.

---

## Tech Stack & Tools
- **Language:** Python 3
- **Data Manipulation & Math:** NumPy, Pandas
- **Data Visualization:** Matplotlib, Seaborn
- **Machine Learning & Serialization:** Scikit-Learn, Joblib
- **Environment & Version Control:** Jupyter Notebook, Python Virtual Environment (`venv`), Git & GitHub

---

## Repository Structure

```text
SDM-intern/
├── starter_notebook.ipynb                  # Week 1: Environment & Jupyter setup verification
├── numpy_pandas_exercises.ipynb            # Week 1: 20 practical NumPy & Pandas exercises
├── maths_refresher.ipynb                   # Week 1: Linear algebra, probability & gradient descent notes
├── week2_eda.ipynb                         # Week 2: Exploratory Data Analysis (6 charts + insights)
├── week2_feature_engineering.ipynb         # Week 2: 6 engineered features + Random Forest impact study
├── week2_data_cleaning.ipynb               # Week 2: End-to-end data cleaning & encoding pipeline
├── cleaned_kaggle_housing.csv              # Output: Clean, ML-ready dataset exported from Week 2 Task 3
├── week3_model_evaluation.ipynb            # Week 3: Classification metrics, ROC-AUC & confusion matrix
├── week3_linear_logistic_regression.ipynb  # Week 3: Linear & Logistic Regression with train/test split & tests
├── week3_tree_models.ipynb                 # Week 3: Decision Tree vs. Random Forest comparison & analysis
├── week4_mini_project_house_price.ipynb    # Week 4: End-to-end House Price Predictive Model mini project
├── week4_sklearn_pipeline.ipynb            # Week 4: Scikit-Learn ColumnTransformer Pipeline & joblib serialization
├── titanic_pipeline.joblib                 # Output: Serialized end-to-end classification pipeline
├── week4_cv_tuning.ipynb                   # Week 4: 5-Fold Stratified CV & GridSearchCV hyperparameter tuning
├── .gitignore                              # Excludes venv/, checkpoints, and archive files
└── README.md                               # Project documentation and setup guide
```

---

## Completed Tasks & Key Highlights

### Week 1: Foundations & Python for Data Science
1. **Task 1 — Environment Setup (`starter_notebook.ipynb`)**
   - Configured an isolated Python virtual environment (`venv`), initialized local Git version control linked to GitHub, and verified Jupyter Notebook execution.
2. **Task 2 — NumPy & Pandas Mastery (`numpy_pandas_exercises.ipynb`)**
   - Solved 20 structured exercises covering array broadcasting, matrix operations, DataFrame filtering, missing value handling, group-by aggregations, merging, and CSV export.
3. **Task 3 — Mathematics for ML Refresher (`maths_refresher.ipynb`)**
   - Documented core mathematical concepts using LaTeX notation paired with runnable NumPy implementations covering Vectors, Matrices, Probability (Bayes' Theorem), and Gradient Descent optimization.

---

### Week 2: Data Analysis, Feature Engineering & Preprocessing
1. **Task 1 — Exploratory Data Analysis (`week2_eda.ipynb`)**
   - Analyzed the Titanic passenger dataset (`891 rows × 15 columns`) by auditing missing values and building **6 visualizations** (Countplots, Grouped Barplots, KDE Histogram, Boxplot, and Correlation Heatmap) with written insights.
2. **Task 2 — Feature Engineering & Impact Analysis (`week2_feature_engineering.ipynb`)**
   - Created **6 domain features** (`family_size`, `is_alone`, `fare_per_person`, `age_group`, `is_woman_or_child`, `class_sex_interaction`) and measured CV Accuracy and ROC-AUC improvements on a 5-fold Stratified Random Forest Classifier.
3. **Task 3 — End-to-End Data Cleaning Pipeline (`week2_data_cleaning.ipynb`)**
   - Cleaned a messy Kaggle-style housing dataset through deduplication, string standardization, missing value imputation, IQR outlier capping (with Before/After boxplots), and Ordinal/One-Hot encoding (`cleaned_kaggle_housing.csv`).

---

### Week 3: Supervised Machine Learning & Model Evaluation
1. **Task 1 — Classification Model Evaluation (`week3_model_evaluation.ipynb`)**
   - Evaluated a baseline Logistic Regression model against a tuned Random Forest Classifier on a stratified 80/20 split of the Titanic dataset, reporting **Accuracy, Precision, Recall, F1-Score, ROC-AUC, and a Confusion Matrix** with plain-English interpretations.
2. **Task 2 — Linear & Logistic Regression (`week3_linear_logistic_regression.ipynb`)**
   - Implemented **Linear Regression** on the Diabetes dataset (comparing single-feature baseline vs. multi-feature model via MAE, RMSE, $R^2$, and residual plots) and **Logistic Regression** on the Breast Cancer dataset, complete with automated normal and failure-case unit sanity tests.
3. **Task 3 — Tree-Based Models Comparison (`week3_tree_models.ipynb`)**
   - Trained and compared an unconstrained Decision Tree, a depth-pruned Decision Tree (`max_depth=4`), and an ensemble Random Forest (`200 trees`) on the Breast Cancer dataset, demonstrating how Random Forest reduces overfitting and improves generalization across classification metrics.

---

### Week 4: Predictive Modeling Mini Project, Pipelines & Hyperparameter Tuning
1. **Task 1 — End-to-End Predictive Model Mini Project (`week4_mini_project_house_price.ipynb`)**
   - Built a complete regression workflow on the California Housing dataset covering EDA, domain ratio feature engineering (`Rooms_Per_Household`, `Bedrooms_Ratio`, `Income_Per_Room`), leak-free `Pipeline` preprocessing (`SimpleImputer` + `StandardScaler`), and progressive benchmarking across Dummy Baseline, Linear Regression, Random Forest, and Gradient Boosting Regressors, finishing with diagnostic plots and live inference on unseen samples.
2. **Task 2 — Scikit-Learn Pipeline & Model Serialization (`week4_sklearn_pipeline.ipynb`, `titanic_pipeline.joblib`)**
   - Built a unified `ColumnTransformer` + `Pipeline` handling mixed numeric and categorical features with missing values, benchmarked a baseline Logistic Regression pipeline against an improved Random Forest pipeline, serialized the trained artifact using `joblib.dump()`, and verified reloaded inference on raw records.
3. **Task 3 — Cross-Validation & Hyperparameter Tuning (`week4_cv_tuning.ipynb`)**
   - Benchmarked an untuned baseline `RandomForestClassifier` using 5-Fold Stratified Cross-Validation on the Wine dataset, systematically tuned hyperparameters across 36 configurations via `GridSearchCV`, and demonstrated measurable gains in CV Accuracy, Held-Out Test Accuracy, and Macro F1-Score alongside a Confusion Matrix.

---

## How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com/baranimb2710-balan/SDM-intern.git
   cd SDM-intern
   ```

2. **Create and activate a virtual environment:**
   ```bash
   # Windows
   python -m venv venv
   venv\Scripts\activate

   # macOS / Linux
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install required packages:**
   ```bash
   pip install numpy pandas matplotlib seaborn scikit-learn joblib jupyter
   ```

4. **Launch Jupyter Notebook:**
   ```bash
   jupyter notebook
   ```
   Select any `.ipynb` notebook from the dashboard and run **Kernel -> Restart & Run All** to reproduce all outputs and charts.









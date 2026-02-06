# 📊 Customer Churn Prediction using End-to-End Machine Learning Pipeline

## 🎯 Objective
The objective of this project is to build a reusable and production-ready machine learning pipeline to predict customer churn using the Telco Customer Churn dataset. The project covers data preprocessing, model training, hyperparameter tuning, evaluation, and model deployment readiness.

---

## 📂 Dataset
- Dataset Name: Telco Customer Churn Dataset
- Source: IBM Telco Dataset
- Total Records: 7,043
- Total Features: 21
- Target Variable: Churn (Yes/No)

---

## 🧠 Methodology

### 1️⃣ Data Preprocessing
- Converted `TotalCharges` column to numeric format.
- Handled missing values using median imputation.
- Removed irrelevant features such as `customerID`.
- Identified categorical and numerical features.
- Applied One-Hot Encoding for categorical features and Standard Scaling for numerical features using `ColumnTransformer`.

### 2️⃣ Pipeline Construction
- Built an end-to-end pipeline using Scikit-learn `Pipeline`.
- Integrated preprocessing and model training into a single workflow.

### 3️⃣ Machine Learning Models
- Logistic Regression
- Random Forest Classifier

### 4️⃣ Hyperparameter Tuning
- Applied GridSearchCV to optimize Random Forest parameters.
- Best Hyperparameters:
  - `n_estimators = 200`
  - `max_depth = 10`

### 5️⃣ Model Evaluation
- Accuracy: ~80–82%
- Evaluation Metrics:
  - Accuracy
  - Precision
  - Recall
  - F1-score
- Confusion Matrix analysis performed to assess model performance.

### 6️⃣ Model Export
- Saved the best-performing model pipeline using `joblib` (`churn_model.pkl`).

---

## 📊 Results and Insights
The developed model achieved an accuracy of approximately 80–82%, demonstrating strong predictive performance. The model performs well in identifying non-churn customers, while churn detection can be further improved. The pipeline is reusable and suitable for real-world applications.

---

## ⚙️ How to Run the Project

### 1️⃣ Clone the Repository
git clone https://github.com/jawwadhameed-lab/customer-churn-ml.git

### 2️⃣ Install Required Libraries
pip install pandas numpy scikit-learn matplotlib seaborn joblib

### 3️⃣ Run the Jupyter Notebook
jupyter notebook

### 4️⃣ Open Notebook File
churn_prediction.ipynb

### 5️⃣ Use the Saved Model

import joblib

model = joblib.load("churn_model.pkl")
predictions = model.predict(X_test)
print(predictions)



### 🔹 Requirements
Install required libraries:

```bash
pip install pandas numpy scikit-learn matplotlib seaborn joblib

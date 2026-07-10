# 💳 Credit Card Fraud Detection using Machine Learning

## 📌 Overview

This project presents an end-to-end machine learning pipeline for detecting fraudulent credit card transactions using the CRISP-DM methodology.

The solution focuses on handling highly imbalanced data, comparing multiple machine learning algorithms, and providing an interactive Streamlit dashboard for model visualization and business insights.

---

## 🎯 Objectives

- Detect fraudulent transactions with high recall.
- Handle severe class imbalance.
- Compare multiple machine learning models.
- Visualize model performance.
- Build an interactive dashboard.

---

## 📊 Dataset

The project uses the **Credit Card Fraud Detection** dataset.

### Dataset Information

- 284,807 Transactions
- 492 Fraud Cases
- 31 Features
- Highly Imbalanced Dataset

Most features are anonymized using PCA to preserve customer privacy.

---

## 🔍 Exploratory Data Analysis

Performed analysis including:

- Class distribution
- Correlation matrix
- Transaction amount analysis
- Fraud vs Non-Fraud comparison
- Feature importance

---

## 🛠 Data Preprocessing

The preprocessing pipeline includes:

- Removing duplicate transactions
- Handling missing values
- Feature scaling using StandardScaler
- Class balancing using SMOTE
- Train/Test Split

---

## 🤖 Machine Learning Models

The following models were implemented:

- Logistic Regression
- Decision Tree
- Random Forest
- PCA-based Anomaly Detection

### 🏆 Best Model

**Random Forest**

Achieved the best balance between:

- Precision
- Recall
- ROC-AUC

---

## 📈 Model Evaluation

Evaluation metrics include:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix

---

## 📊 Dashboard

An interactive dashboard was developed using **Streamlit** featuring:

- ROC Curve
- Precision-Recall Curve
- Feature Importance
- Cluster Visualization
- Model Performance Comparison

---

## 🧰 Technologies Used

- Python
- Pandas
- NumPy
- Scikit-learn
- Imbalanced-Learn (SMOTE)
- Matplotlib
- Seaborn
- Streamlit

---

## 📁 Project Structure

```
Credit-Card-Fraud-Detection/
│
├── data/
│   ├── raw_data.csv
│   └── cleaned_data.csv
│
├── notebooks/
│   └── fraud_detection.ipynb
│
├── dashboard/
│   └── app.py
│
├── models/
│   └── random_forest.pkl
│
├── report/
│   └── Detailed_Credit_Card_Fraud_Report.pdf
│
├── requirements.txt
└── README.md
```

---

## 🚀 Skills Demonstrated

- Data Cleaning
- Exploratory Data Analysis
- Feature Engineering
- Data Scaling
- SMOTE
- Machine Learning
- Model Comparison
- Fraud Detection
- Streamlit Dashboard
- Model Evaluation
- CRISP-DM Methodology

---

## 📌 Results

- Successfully handled severe class imbalance.
- Random Forest achieved the best predictive performance.
- Built an interactive dashboard for fraud monitoring.
- Developed a complete end-to-end machine learning workflow.

---

## 📖 Conclusion

This project demonstrates how machine learning can be applied to financial fraud detection using robust preprocessing, model comparison, and interactive visualization. The combination of SMOTE and Random Forest provides a strong baseline for real-world fraud detection systems.

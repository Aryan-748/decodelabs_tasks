# Credit Card Fraud Detection using Machine Learning

## Project Overview

This project was completed as part of the DecodeLabs Data Science Industrial Training Program (Week 2).

The objective of this project is to detect fraudulent credit card transactions using Machine Learning techniques while handling severe class imbalance using SMOTE (Synthetic Minority Oversampling Technique).

---

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-Learn
- Imbalanced-Learn (SMOTE)

---

## Dataset

The Credit Card Fraud Detection dataset contains anonymized transaction features along with transaction amount, time, and class labels.

- Class 0 → Legitimate Transaction
- Class 1 → Fraudulent Transaction

The dataset is highly imbalanced, making fraud detection a challenging classification problem.

---

## Project Workflow

### 1. Data Loading and Exploration

- Loaded dataset using Pandas
- Analyzed dataset structure
- Checked class distribution
- Identified class imbalance

### 2. Train-Test Split

- Split dataset into training and testing sets
- Used stratified sampling to preserve fraud ratios

### 3. Handling Class Imbalance

Applied **SMOTE (Synthetic Minority Oversampling Technique)** to balance the training dataset.

### 4. Logistic Regression

- Trained Logistic Regression model
- Generated predictions
- Evaluated using Precision, Recall, F1-Score, and ROC-AUC

### 5. Random Forest

- Trained Random Forest Classifier
- Compared performance with Logistic Regression
- Evaluated using Precision, Recall, F1-Score, and ROC-AUC

### 6. Model Evaluation

Generated:

- Classification Reports
- Confusion Matrices
- ROC Curve Comparison

---

## Evaluation Metrics

### Precision

Measures how many predicted fraud transactions were actually fraud.

### Recall

Measures how many actual fraud transactions were correctly detected.

### F1 Score

Harmonic mean of Precision and Recall.

### ROC-AUC

Measures overall model performance across different classification thresholds.

---

## Visualizations

### Class Distribution Before SMOTE

![Before SMOTE](Screenshots/Class_Distribution_Before_SMOTE.png)

### Class Distribution After SMOTE

![After SMOTE](Screenshots/Class_Distribution_After_SMOTE.png)

### Logistic Regression Confusion Matrix

![Logistic Regression](Screenshots/Confusion_Matrix_Logistic.png)

### Random Forest Confusion Matrix

![Random Forest](Screenshots/Confusion_Matrix_RandomForest.png)

### Logistic Regression Results

![Logistic Results](Screenshots/Logistic_Regression_Results.png)

### Random Forest Results

![Random Forest Results](Screenshots/Random_Forest_Results.png)

### ROC Curve Comparison

![ROC Curve](Screenshots/ROC_Curve_Comparison.png)

---

## Key Learning Outcomes

- Handling Imbalanced Datasets
- SMOTE Oversampling
- Fraud Detection Techniques
- Logistic Regression
- Random Forest Classification
- Confusion Matrix Analysis
- Precision, Recall and F1-Score Interpretation
- ROC-AUC Evaluation
- Machine Learning Model Comparison

---

## Project Structure

```text
Credit-Card-Fraud-Detection-SMOTE/
│
├── creditcard.csv
├── Fraud_Detection_Project2.py
├── README.md
└── Screenshots/
    ├── Class_Distribution_Before_SMOTE.png
    ├── Class_Distribution_After_SMOTE.png
    ├── Confusion_Matrix_Logistic.png
    ├── Confusion_Matrix_RandomForest.png
    ├── Logistic_Regression_Results.png
    ├── Random_Forest_Results.png
    └── ROC_Curve_Comparison.png
```

## Conclusion

This project demonstrates the application of Machine Learning techniques for fraud detection on highly imbalanced datasets. By using SMOTE and comparing Logistic Regression with Random Forest, the project highlights the importance of appropriate evaluation metrics such as Precision, Recall, F1-Score, and ROC-AUC in fraud detection problems.

---

## Author

**Aryan Tiwari**

B.Tech Computer Science Engineering  
Data Science Intern @ DecodeLabs
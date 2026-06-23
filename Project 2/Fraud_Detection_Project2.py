import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_curve,
    roc_auc_score
)

from imblearn.over_sampling import SMOTE


# Load Dataset

df = pd.read_csv("creditcard.csv")

print(df.head())
print(df.info())
print(df["Class"].value_counts())


# Class Distribution Before SMOTE

plt.figure(figsize=(6,4))

sns.countplot(x="Class", data=df)

plt.title("Class Distribution Before SMOTE")

plt.show()


# Features and Target

X = df.drop("Class", axis=1)

y = df["Class"]


# Train Test Split

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Before SMOTE

print("\nBefore SMOTE")

print(y_train.value_counts())


# Apply SMOTE

smote = SMOTE(random_state=42)

X_train_smote, y_train_smote = smote.fit_resample(
    X_train,
    y_train
)


# After SMOTE

print("\nAfter SMOTE")

print(y_train_smote.value_counts())


# Class Distribution After SMOTE

plt.figure(figsize=(6,4))

sns.countplot(x=y_train_smote)

plt.title("Class Distribution After SMOTE")

plt.show()


# Logistic Regression

print("\nStarting Logistic Regression Training...")

lr = LogisticRegression(max_iter=1000)

lr.fit(
    X_train_smote,
    y_train_smote
)

print("Logistic Regression Training Completed")


# Predictions

lr_pred = lr.predict(X_test)

lr_prob = lr.predict_proba(X_test)[:,1]


# Evaluation

print("\nLOGISTIC REGRESSION\n")

print(
    classification_report(
        y_test,
        lr_pred
    )
)

print(
    "ROC-AUC Score:",
    roc_auc_score(
        y_test,
        lr_prob
    )
)


# Logistic Confusion Matrix

cm = confusion_matrix(
    y_test,
    lr_pred
)

plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues"
)

plt.title("Confusion Matrix - Logistic Regression")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()


# Random Forest

print("\nStarting Random Forest Training...")

rf = RandomForestClassifier(
    n_estimators=20,
    random_state=42,
    n_jobs=-1
)

rf.fit(
    X_train_smote,
    y_train_smote
)

print("Random Forest Training Completed")


# Predictions

rf_pred = rf.predict(X_test)

rf_prob = rf.predict_proba(X_test)[:,1]


# Evaluation

print("\nRANDOM FOREST\n")

print(
    classification_report(
        y_test,
        rf_pred
    )
)

print(
    "ROC-AUC Score:",
    roc_auc_score(
        y_test,
        rf_prob
    )
)


# Random Forest Confusion Matrix

cm = confusion_matrix(
    y_test,
    rf_pred
)

plt.figure(figsize=(6,4))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Greens"
)

plt.title("Confusion Matrix - Random Forest")

plt.xlabel("Predicted")
plt.ylabel("Actual")

plt.show()


# ROC Curve

fpr_lr, tpr_lr, _ = roc_curve(
    y_test,
    lr_prob
)

fpr_rf, tpr_rf, _ = roc_curve(
    y_test,
    rf_prob
)

plt.figure(figsize=(8,6))

plt.plot(
    fpr_lr,
    tpr_lr,
    label="Logistic Regression"
)

plt.plot(
    fpr_rf,
    tpr_rf,
    label="Random Forest"
)

plt.plot(
    [0,1],
    [0,1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")

plt.ylabel("True Positive Rate")

plt.title("ROC Curve Comparison")

plt.legend()

plt.show()
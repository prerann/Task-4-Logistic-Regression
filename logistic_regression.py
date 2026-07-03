import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report,
    precision_score,
    recall_score,
    roc_curve,
    roc_auc_score,
)

# Create folders if they don't exist
os.makedirs("images", exist_ok=True)
os.makedirs("output", exist_ok=True)

# Load dataset
df = pd.read_csv("dataset/data.csv")

print("First 5 Rows:")
print(df.head())

print("\nDataset Information:")
df.info()

print("\nMissing Values:")
print(df.isnull().sum())

print("\nSummary Statistics:")
print(df.describe())

# Remove unnecessary columns
df.drop(columns=["id", "Unnamed: 32"], inplace=True)

# Encode target variable
df["diagnosis"] = df["diagnosis"].map({
    "M": 1,
    "B": 0
})

# Features and Target
X = df.drop("diagnosis", axis=1)
y = df["diagnosis"]

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# Standardize features
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Train Logistic Regression model
model = LogisticRegression(random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(cmap="Blues")

plt.title("Confusion Matrix")
plt.savefig("images/confusion_matrix.png", dpi=300, bbox_inches="tight")
plt.show()

# Evaluation Metrics
print("\nModel Evaluation")
print("Precision :", precision_score(y_test, y_pred))
print("Recall :", recall_score(y_test, y_pred))
print("\nClassification Report\n")
print(classification_report(y_test, y_pred))

# ROC-AUC
auc = roc_auc_score(y_test, y_prob)
print("ROC-AUC Score :", auc)

# ROC Curve
fpr, tpr, thresholds = roc_curve(y_test, y_prob)

plt.figure(figsize=(8, 6))
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], "r--")

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.savefig("images/roc_curve.png", dpi=300, bbox_inches="tight")
plt.show()

# Threshold Demonstration
threshold = 0.6

custom_pred = (y_prob >= threshold).astype(int)

print("\nThreshold Demonstration")
print("Threshold :", threshold)
print("Precision :", precision_score(y_test, custom_pred))
print("Recall :", recall_score(y_test, custom_pred))

# Save Predictions
predictions = pd.DataFrame({
    "Actual": y_test,
    "Predicted": y_pred,
    "Probability": y_prob
})

predictions.to_csv("output/predictions.csv", index=False)

print("\nPredictions saved successfully!")
print("\nTask 4 - Logistic Regression Completed Successfully!")
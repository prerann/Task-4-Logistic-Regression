# Task 4 - Logistic Regression

## Objective
Build a binary classification model using Logistic Regression to classify breast cancer diagnosis.

## Tools Used
- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

## Steps Performed
- Loaded and explored the dataset
- Removed unnecessary columns
- Encoded the target variable
- Split the dataset into training and testing sets
- Standardized numerical features
- Trained a Logistic Regression model
- Predicted class labels and probabilities
- Evaluated the model using Precision, Recall, ROC-AUC Score, and Classification Report
- Generated Confusion Matrix and ROC Curve
- Saved predictions

## Evaluation Metrics
- Precision
- Recall
- ROC-AUC Score
- Classification Report
- Confusion Matrix

## Project Structure

```
Task-4-Logistic-Regression/
│
├── dataset/
│   └── data.csv
│
├── images/
│   ├── confusion_matrix.png
│   └── roc_curve.png
│
├── output/
│   └── predictions.csv
│
├── logistic_regression.ipynb
├── logistic_regression.py
├── README.md
├── requirements.txt
└── .gitignore
```
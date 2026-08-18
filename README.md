# Machine Learning Classification Model Comparison

## 1. Problem Statement

The objective of this project is to implement and compare multiple machine learning classification models on a binary classification dataset. The models are evaluated using Accuracy, AUC, Precision, Recall, F1 Score, and Matthews Correlation Coefficient (MCC).

An interactive Streamlit application is also developed to allow users to upload test data, select a classification model, and view its evaluation results.

## 2. Dataset Description

The dataset used is the Breast Cancer Wisconsin (Diagnostic) dataset.

- Number of instances: 569
- Number of features: 30
- Target variable: Binary classification
- Target classes:
  - 0: Malignant
  - 1: Benign
- Feature type: Numerical

The dataset satisfies the assignment requirement of at least 12 features and 500 instances.

Dataset source: UCI Machine Learning Repository – Breast Cancer Wisconsin (Diagnostic) dataset.

## 3. GitHub Repository Link

GitHub Repository:

https://github.com/SaiManohar02/ML_Assignment_2
## 4. Models Used

The following classification models were implemented:

1. Logistic Regression
2. Decision Tree Classifier
3. K-Nearest Neighbor (KNN)
4. Gaussian Naive Bayes
5. Random Forest Classifier

### Model Comparison

| ML Model | Accuracy | AUC | Precision | Recall | F1 Score | MCC |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | 0.9825 | 0.9954 | 0.9861 | 0.9861 | 0.9861 | 0.9623 |
| Decision Tree | 0.9123 | 0.9157 | 0.9559 | 0.9028 | 0.9286 | 0.8174 |
| KNN | 0.9561 | 0.9788 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |
| Naive Bayes | 0.9386 | 0.9878 | 0.9452 | 0.9583 | 0.9517 | 0.8676 |
| Random Forest | 0.9561 | 0.9937 | 0.9589 | 0.9722 | 0.9655 | 0.9054 |

## Observations on Model Performance

### Logistic Regression

Logistic Regression achieved the best overall performance across the evaluation metrics. It obtained an accuracy of 0.9825 and an AUC of 0.9954. Its precision, recall, and F1 score were also 0.9861, indicating strong and balanced classification performance on the test data.

### Decision Tree

The Decision Tree achieved an accuracy of 0.9123, which was the lowest among the five models. Its recall was 0.9028 and MCC was 0.8174. Although its precision was relatively high at 0.9559, its overall performance was lower than the other models.

### KNN

KNN achieved an accuracy of 0.9561 with an AUC of 0.9788. It provided a good balance between precision and recall, with an F1 score of 0.9655. The model performed considerably better than the Decision Tree.

### Naive Bayes

Naive Bayes achieved an accuracy of 0.9386 and an AUC of 0.9878. Its recall was 0.9583 and F1 score was 0.9517. The relatively high AUC indicates good class-separation capability, although its overall accuracy was lower than Logistic Regression and KNN.

### Random Forest

Random Forest achieved an accuracy of 0.9561 and the second-highest AUC of 0.9937. Its precision, recall and F1 score were 0.9589, 0.9722 and 0.9655 respectively. It performed strongly and showed good classification capability.

## Overall Winner

**Logistic Regression** is the overall winner for this dataset because it achieved the highest values across all six evaluation metrics used in this experiment.

## Streamlit Application

The Streamlit application provides:

- Test CSV file upload
- Classification model selection
- Accuracy, AUC, Precision, Recall, F1 Score and MCC
- Confusion matrix
- Classification report

## Project Structure

```text
ML_Assignment_2/
│
├── app.py
├── train_models.py
├── requirements.txt
├── README.md
├── breast_cancer.csv
├── test_data.csv
├── model_results.csv
│
└── model/
    ├── logistic_regression.pkl
    ├── logistic_scaler.pkl
    ├── decision_tree.pkl
    ├── knn.pkl
    ├── knn_scaler.pkl
    ├── naive_bayes.pkl
    └── random_forest.pkl

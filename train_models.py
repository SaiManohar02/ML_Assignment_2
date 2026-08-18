import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef
)


# Load dataset
df = pd.read_csv("breast_cancer.csv")

# Separate features and target
X = df.drop("target", axis=1)
y = df["target"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# Create model folder
import os
os.makedirs("model", exist_ok=True)


# Store results
results = []


# --------------------------------------------------
# 1. Logistic Regression
# --------------------------------------------------

scaler_lr = StandardScaler()

X_train_lr = scaler_lr.fit_transform(X_train)
X_test_lr = scaler_lr.transform(X_test)

lr_model = LogisticRegression(max_iter=1000)
lr_model.fit(X_train_lr, y_train)

lr_pred = lr_model.predict(X_test_lr)
lr_prob = lr_model.predict_proba(X_test_lr)[:, 1]

results.append([
    "Logistic Regression",
    accuracy_score(y_test, lr_pred),
    roc_auc_score(y_test, lr_prob),
    precision_score(y_test, lr_pred),
    recall_score(y_test, lr_pred),
    f1_score(y_test, lr_pred),
    matthews_corrcoef(y_test, lr_pred)
])

joblib.dump(lr_model, "model/logistic_regression.pkl")
joblib.dump(scaler_lr, "model/logistic_scaler.pkl")


# --------------------------------------------------
# 2. Decision Tree
# --------------------------------------------------

dt_model = DecisionTreeClassifier(random_state=42)
dt_model.fit(X_train, y_train)

dt_pred = dt_model.predict(X_test)
dt_prob = dt_model.predict_proba(X_test)[:, 1]

results.append([
    "Decision Tree",
    accuracy_score(y_test, dt_pred),
    roc_auc_score(y_test, dt_prob),
    precision_score(y_test, dt_pred),
    recall_score(y_test, dt_pred),
    f1_score(y_test, dt_pred),
    matthews_corrcoef(y_test, dt_pred)
])

joblib.dump(dt_model, "model/decision_tree.pkl")


# --------------------------------------------------
# 3. K-Nearest Neighbors
# --------------------------------------------------

scaler_knn = StandardScaler()

X_train_knn = scaler_knn.fit_transform(X_train)
X_test_knn = scaler_knn.transform(X_test)

knn_model = KNeighborsClassifier(n_neighbors=5)
knn_model.fit(X_train_knn, y_train)

knn_pred = knn_model.predict(X_test_knn)
knn_prob = knn_model.predict_proba(X_test_knn)[:, 1]

results.append([
    "KNN",
    accuracy_score(y_test, knn_pred),
    roc_auc_score(y_test, knn_prob),
    precision_score(y_test, knn_pred),
    recall_score(y_test, knn_pred),
    f1_score(y_test, knn_pred),
    matthews_corrcoef(y_test, knn_pred)
])

joblib.dump(knn_model, "model/knn.pkl")
joblib.dump(scaler_knn, "model/knn_scaler.pkl")


# --------------------------------------------------
# 4. Naive Bayes
# --------------------------------------------------

nb_model = GaussianNB()
nb_model.fit(X_train, y_train)

nb_pred = nb_model.predict(X_test)
nb_prob = nb_model.predict_proba(X_test)[:, 1]

results.append([
    "Naive Bayes",
    accuracy_score(y_test, nb_pred),
    roc_auc_score(y_test, nb_prob),
    precision_score(y_test, nb_pred),
    recall_score(y_test, nb_pred),
    f1_score(y_test, nb_pred),
    matthews_corrcoef(y_test, nb_pred)
])

joblib.dump(nb_model, "model/naive_bayes.pkl")


# --------------------------------------------------
# 5. Random Forest
# --------------------------------------------------

rf_model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

rf_model.fit(X_train, y_train)

rf_pred = rf_model.predict(X_test)
rf_prob = rf_model.predict_proba(X_test)[:, 1]

results.append([
    "Random Forest",
    accuracy_score(y_test, rf_pred),
    roc_auc_score(y_test, rf_prob),
    precision_score(y_test, rf_pred),
    recall_score(y_test, rf_pred),
    f1_score(y_test, rf_pred),
    matthews_corrcoef(y_test, rf_pred)
])

joblib.dump(rf_model, "model/random_forest.pkl")


# --------------------------------------------------
# Display comparison results
# --------------------------------------------------

results_df = pd.DataFrame(
    results,
    columns=[
        "ML Model",
        "Accuracy",
        "AUC",
        "Precision",
        "Recall",
        "F1 Score",
        "MCC"
    ]
)

print("\nMODEL PERFORMANCE COMPARISON")
print("=" * 80)
print(results_df.to_string(index=False))

# Save results
results_df.to_csv("model_results.csv", index=False)

# Save test data
test_data = X_test.copy()
test_data["target"] = y_test
test_data.to_csv("test_data.csv", index=False)

print("\nTraining completed successfully!")
print("Models saved in the model/ folder.")
print("Test data saved as test_data.csv")

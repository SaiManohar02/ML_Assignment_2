import streamlit as st
import pandas as pd
import joblib

from sklearn.metrics import (
    accuracy_score,
    roc_auc_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    confusion_matrix,
    classification_report
)


st.set_page_config(
    page_title="ML Classification Model Comparison",
    page_icon="📊",
    layout="wide"
)


st.title("📊 Machine Learning Classification Dashboard")
st.write(
    "Compare classification models using the Breast Cancer Wisconsin dataset."
)


# --------------------------------------------------
# Upload Test Data
# --------------------------------------------------

st.sidebar.header("Model Configuration")

uploaded_file = st.sidebar.file_uploader(
    "Upload Test Data (CSV)",
    type=["csv"]
)


model_name = st.sidebar.selectbox(
    "Select Classification Model",
    [
        "Logistic Regression",
        "Decision Tree",
        "KNN",
        "Naive Bayes",
        "Random Forest"
    ]
)


if uploaded_file is not None:

    data = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Test Data")

    st.write(f"Rows: {data.shape[0]} | Features: {data.shape[1] - 1}")

    st.dataframe(data.head())


    # Separate features and target
    X_test = data.drop("target", axis=1)
    y_test = data["target"]


    # --------------------------------------------------
    # Load selected model
    # --------------------------------------------------

    if model_name == "Logistic Regression":

        model = joblib.load("model/logistic_regression.pkl")
        scaler = joblib.load("model/logistic_scaler.pkl")

        X_test_model = scaler.transform(X_test)

    elif model_name == "Decision Tree":

        model = joblib.load("model/decision_tree.pkl")

        X_test_model = X_test

    elif model_name == "KNN":

        model = joblib.load("model/knn.pkl")
        scaler = joblib.load("model/knn_scaler.pkl")

        X_test_model = scaler.transform(X_test)

    elif model_name == "Naive Bayes":

        model = joblib.load("model/naive_bayes.pkl")

        X_test_model = X_test

    else:

        model = joblib.load("model/random_forest.pkl")

        X_test_model = X_test


    # --------------------------------------------------
    # Predictions
    # --------------------------------------------------

    predictions = model.predict(X_test_model)

    probabilities = model.predict_proba(X_test_model)[:, 1]


    # --------------------------------------------------
    # Evaluation Metrics
    # --------------------------------------------------

    accuracy = accuracy_score(y_test, predictions)
    auc = roc_auc_score(y_test, probabilities)
    precision = precision_score(y_test, predictions)
    recall = recall_score(y_test, predictions)
    f1 = f1_score(y_test, predictions)
    mcc = matthews_corrcoef(y_test, predictions)


    st.subheader(f"Evaluation Results — {model_name}")


    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Accuracy", f"{accuracy:.4f}")

    with col2:
        st.metric("AUC", f"{auc:.4f}")

    with col3:
        st.metric("Precision", f"{precision:.4f}")


    col4, col5, col6 = st.columns(3)

    with col4:
        st.metric("Recall", f"{recall:.4f}")

    with col5:
        st.metric("F1 Score", f"{f1:.4f}")

    with col6:
        st.metric("MCC", f"{mcc:.4f}")


    # --------------------------------------------------
    # Confusion Matrix
    # --------------------------------------------------

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(y_test, predictions)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual 0", "Actual 1"],
        columns=["Predicted 0", "Predicted 1"]
    )

    st.dataframe(cm_df)


    # --------------------------------------------------
    # Classification Report
    # --------------------------------------------------

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        predictions,
        output_dict=True
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(report_df)


else:

    st.info(
        "Please upload the test_data.csv file from the project folder "
        "to evaluate a classification model."
    )

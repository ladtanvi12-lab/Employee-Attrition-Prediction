
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go

from pathlib import Path

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    roc_auc_score
)

from sklearn.inspection import permutation_importance


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="HR Analytics Pro",
    page_icon="👨‍💼",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
.main {
    background-color: #f5f7fb;
}
.block-container {
    padding-top: 2rem;
}
[data-testid="stMetric"] {
    background-color: white;
    padding: 15px;
    border-radius: 12px;
    border: 1px solid #e5e7eb;
}
div.stButton > button {
    border-radius: 8px;
    font-weight: bold;
}
</style>
""", unsafe_allow_html=True)


# =====================================================
# 2. APPLICATION HEADER
# =====================================================

st.title("👨‍💼 HR Analytics Pro")

st.markdown(
    "### Employee Attrition Prediction & Analytics System"
)

st.caption(
    "Machine Learning | HR Analytics | Explainable Predictions"
)

st.divider()


# =====================================================
# 3. FILE CONFIGURATION
# =====================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_FILE = BASE_DIR / "HR-Employee-Attrition.csv"


# =====================================================
# 4. TRAIN MACHINE LEARNING MODELS
# =====================================================

@st.cache_resource
def train_models(file_path, modified_time):

    df = pd.read_csv(file_path)

    df.columns = df.columns.str.strip()

    df["Attrition"] = (
        df["Attrition"]
        .astype(str)
        .str.strip()
        .str.capitalize()
    )

    df = df[df["Attrition"].isin(["Yes", "No"])].copy()

    if len(df) == 0:
        raise ValueError("No valid Yes/No Attrition records found.")

    # Remove target, identifiers and constant columns

    drop_columns = [
        "Attrition",
        "EmployeeNumber",
        "EmployeeCount",
        "Over18",
        "StandardHours"
    ]

    feature_columns = [
        col for col in df.columns
        if col not in drop_columns
        and df[col].nunique(dropna=False) > 1
    ]

    X = df[feature_columns].copy()

    y = df["Attrition"].map({
        "No": 0,
        "Yes": 1
    })

    # Identify feature types

    numeric_columns = X.select_dtypes(
        include=np.number
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        exclude=np.number
    ).columns.tolist()

    # Numerical preprocessing

    numeric_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler())
    ])

    # Categorical preprocessing

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("numeric", numeric_pipeline, numeric_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ])

    # Train-test split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    # Multiple algorithms

    algorithms = {
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_split=5,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Extra Trees": ExtraTreesClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            class_weight="balanced",
            random_state=42
        ),

        "Logistic Regression": LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=42
        )
    }

    trained_models = {}
    comparison_results = []

    for name, classifier in algorithms.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("classifier", classifier)
        ])

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        probabilities = pipeline.predict_proba(X_test)[:, 1]

        auc = roc_auc_score(y_test, probabilities)

        trained_models[name] = pipeline

        comparison_results.append({
            "Algorithm": name,
            "Accuracy": accuracy_score(y_test, predictions),
            "Precision": precision_score(
                y_test, predictions, zero_division=0
            ),
            "Recall": recall_score(
                y_test, predictions, zero_division=0
            ),
            "F1 Score": f1_score(
                y_test, predictions, zero_division=0
            ),
            "ROC-AUC": auc
        })

    # Main model

    model = trained_models["Random Forest"]

    y_pred = model.predict(X_test)

    y_probability = model.predict_proba(X_test)[:, 1]

    metrics = {
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(
            y_test, y_pred, zero_division=0
        ),
        "Recall": recall_score(
            y_test, y_pred, zero_division=0
        ),
        "F1 Score": f1_score(
            y_test, y_pred, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, y_probability)
    }

    comparison_df = pd.DataFrame(comparison_results)

    return (
        df,
        X,
        model,
        X_test,
        y_test,
        y_pred,
        y_probability,
        metrics,
        comparison_df,
        trained_models
    )


# =====================================================
# 5. LOAD DATA AND MODELS
# =====================================================

if not DATA_FILE.exists():

    st.error(
        "Dataset not found! Place "
        "HR-Employee-Attrition.csv in the same folder as app.py."
    )

    st.stop()


try:

    modified_time = DATA_FILE.stat().st_mtime

    (
        df,
        X,
        model,
        X_test,
        y_test,
        y_pred,
        y_probability,
        metrics,
        comparison_df,
        trained_models
    ) = train_models(str(DATA_FILE), modified_time)

except Exception as e:

    st.error(f"Model training error: {e}")
    st.stop()


# =====================================================
# 6. SESSION HISTORY
# =====================================================

if "prediction_history" not in st.session_state:

    st.session_state.prediction_history = []


# =====================================================
# 7. SIDEBAR NAVIGATION
# =====================================================

st.sidebar.title("👨‍💼 HR Analytics Pro")

st.sidebar.caption("Employee Intelligence System")

page = st.sidebar.radio(
    "MAIN MENU",

    [
        "Executive Dashboard",
        "Single Employee Prediction",
        "Bulk Employee Prediction",
        "Model Comparison",
        "Model Evaluation",
        "Feature Importance",
        "Department Analytics",
        "Prediction History"
    ]
)

st.sidebar.divider()

st.sidebar.success(
    "Machine Learning Model: Random Forest"
)

st.sidebar.info(
    f"Dataset Records: {len(df)}"
)


# =====================================================
# 8. EXECUTIVE DASHBOARD
# =====================================================

if page == "Executive Dashboard":

    st.header("📊 Executive HR Dashboard")

    total_employees = len(df)

    employees_left = (
        df["Attrition"] == "Yes"
    ).sum()

    employees_stayed = (
        df["Attrition"] == "No"
    ).sum()

    attrition_rate = (
        employees_left / total_employees
    ) * 100

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Employees",
        f"{total_employees:,}"
    )

    col2.metric(
        "Employees Left",
        f"{employees_left:,}"
    )

    col3.metric(
        "Employees Stayed",
        f"{employees_stayed:,}"
    )

    col4.metric(
        "Attrition Rate",
        f"{attrition_rate:.2f}%"
    )

    st.divider()

    left, right = st.columns(2)

    with left:

        st.subheader("Attrition Distribution")

        counts = df["Attrition"].value_counts()

        fig = px.pie(
            names=counts.index,
            values=counts.values,
            hole=0.5,
            title="Employees: Yes vs No"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with right:

        st.subheader("Department-wise Attrition")

        department_data = pd.crosstab(
            df["Department"],
            df["Attrition"]
        ).reset_index()

        fig = px.bar(
            department_data,
            x="Department",
            y=["No", "Yes"],
            barmode="group",
            title="Employee Attrition by Department"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.divider()

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("Age Distribution")

        fig = px.histogram(
            df,
            x="Age",
            color="Attrition",
            nbins=20,
            title="Age vs Attrition"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with col2:

        st.subheader("Overtime Analysis")

        overtime_data = pd.crosstab(
            df["OverTime"],
            df["Attrition"],
            normalize="index"
        ) * 100

        fig = px.bar(
            overtime_data,
            barmode="group",
            title="Attrition Percentage by Overtime"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# =====================================================
# 9. SINGLE EMPLOYEE PREDICTION
# =====================================================

elif page == "Single Employee Prediction":

    st.header("🔍 Single Employee Attrition Prediction")

    st.write(
        "Enter employee details to estimate attrition probability."
    )

    threshold = st.slider(
        "Prediction Threshold",
        min_value=0.10,
        max_value=0.90,
        value=0.50,
        step=0.05
    )

    input_data = {}

    with st.form("employee_prediction_form"):

        st.subheader("Employee Information")

        col1, col2 = st.columns(2)

        for i, feature in enumerate(X.columns):

            with (col1 if i % 2 == 0 else col2):

                series = X[feature]

                if pd.api.types.is_numeric_dtype(series):

                    minimum = float(series.min())
                    maximum = float(series.max())

                    default = float(series.median())

                    if pd.api.types.is_integer_dtype(series):

                        input_data[feature] = st.number_input(
                            feature,
                            min_value=int(minimum),
                            max_value=int(maximum),
                            value=int(round(default)),
                            step=1
                        )

                    else:

                        input_data[feature] = st.number_input(
                            feature,
                            min_value=minimum,
                            max_value=maximum,
                            value=default
                        )

                else:

                    choices = sorted(
                        series.dropna().unique().tolist(),
                        key=str
                    )

                    input_data[feature] = st.selectbox(
                        feature,
                        choices
                    )

        submitted = st.form_submit_button(
            "🔍 Predict Attrition",
            use_container_width=True
        )

    if submitted:

        input_df = pd.DataFrame(
            [input_data],
            columns=X.columns
        )

        probabilities = model.predict_proba(input_df)[0]

        yes_index = list(model.classes_).index(1)

        probability = probabilities[yes_index]

        prediction = int(probability >= threshold)

        probability_percent = probability * 100

        st.divider()

        st.subheader("Prediction Results")

        col1, col2 = st.columns(2)

        col1.metric(
            "Attrition Probability",
            f"{probability_percent:.2f}%"
        )

        col2.metric(
            "Prediction",
            "YES" if prediction == 1 else "NO"
        )

        # Risk gauge

        fig = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=probability_percent,
                number={"suffix": "%"},
                title={"text": "Attrition Probability"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "steps": [
                        {"range": [0, 30], "color": "#90EE90"},
                        {"range": [30, 60], "color": "#FFD580"},
                        {"range": [60, 100], "color": "#FF7F7F"}
                    ],
                    "bar": {"color": "#2563EB"}
                }
            )
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

        if prediction == 1:

            st.error(
                "⚠️ Model predicts potential employee attrition."
            )

        else:

            st.success(
                "✅ Model predicts that the employee is likely to stay."
            )

        # Store prediction history

        st.session_state.prediction_history.append({
            "Prediction Time": pd.Timestamp.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),
            "Attrition Probability (%)": round(
                probability_percent, 2
            ),
            "Prediction": "Yes" if prediction == 1 else "No",
            "Threshold": threshold
        })

        st.caption(
            "This is a statistical estimate, not a guarantee "
            "of an employee's future decision."
        )


# =====================================================
# 10. BULK EMPLOYEE PREDICTION
# =====================================================

elif page == "Bulk Employee Prediction":

    st.header("📁 Bulk Employee Attrition Prediction")

    st.write(
        "Upload a CSV containing employee information "
        "to predict multiple records."
    )

    st.info(
        "Your CSV must contain all model input columns "
        "from the original training dataset."
    )

    uploaded_file = st.file_uploader(
        "Upload Employee CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            bulk_df = pd.read_csv(uploaded_file)

            missing_columns = [
                col for col in X.columns
                if col not in bulk_df.columns
            ]

            if missing_columns:

                st.error(
                    f"Missing columns: {missing_columns}"
                )

            elif bulk_df.empty:

                st.warning("The uploaded CSV is empty.")

            else:

                prediction_input = bulk_df[X.columns]

                probabilities = model.predict_proba(
                    prediction_input
                )

                yes_index = list(model.classes_).index(1)

                attrition_probabilities = (
                    probabilities[:, yes_index]
                )

                threshold = st.slider(
                    "Bulk Prediction Threshold",
                    0.10,
                    0.90,
                    0.50,
                    0.05,
                    key="bulk_threshold"
                )

                predictions = (
                    attrition_probabilities >= threshold
                ).astype(int)

                results = bulk_df.copy()

                results["Predicted Attrition"] = [
                    "Yes" if p == 1 else "No"
                    for p in predictions
                ]

                results["Attrition Probability (%)"] = (
                    attrition_probabilities * 100
                ).round(2)

                st.subheader("Bulk Prediction Summary")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Total Employees",
                    len(results)
                )

                col2.metric(
                    "Predicted to Leave",
                    int((predictions == 1).sum())
                )

                col3.metric(
                    "Predicted to Stay",
                    int((predictions == 0).sum())
                )

                st.subheader("Prediction Results")

                st.dataframe(
                    results,
                    use_container_width=True
                )

                csv = results.to_csv(
                    index=False
                ).encode("utf-8")

                st.download_button(
                    "⬇️ Download Prediction Report",
                    csv,
                    "HR_Attrition_Predictions.csv",
                    "text/csv"
                )

        except Exception as e:

            st.error(f"Bulk prediction error: {e}")


# =====================================================
# 11. MODEL COMPARISON
# =====================================================

elif page == "Model Comparison":

    st.header("🤖 Machine Learning Model Comparison")

    st.write(
        "Compare four classification algorithms "
        "using the same train-test split."
    )

    display_comparison = comparison_df.copy()

    metric_columns = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]

    for column in metric_columns:

        display_comparison[column] = (
            display_comparison[column] * 100
        ).round(2)

    st.dataframe(
        display_comparison.sort_values(
            "F1 Score",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Algorithm Performance Comparison")

    fig = px.bar(
        display_comparison,
        x="Algorithm",
        y=metric_columns,
        barmode="group",
        title="Comparison of ML Algorithms"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    best_model = comparison_df.sort_values(
        "F1 Score",
        ascending=False
    ).iloc[0]

    st.success(
        f"Best F1 Score in this test split: "
        f"{best_model['Algorithm']} "
        f"({best_model['F1 Score']:.3f})"
    )

    st.caption(
        "These results are from one fixed test split. "
        "Cross-validation and independent validation are "
        "recommended before selecting a final model."
    )


# =====================================================
# 12. MODEL EVALUATION
# =====================================================

elif page == "Model Evaluation":

    st.header("📈 Model Performance Evaluation")

    col1, col2, col3, col4, col5 = st.columns(5)

    for col, (name, value) in zip(
        [col1, col2, col3, col4, col5],
        metrics.items()
    ):

        col.metric(
            name,
            f"{value * 100:.2f}%"
        )

    st.divider()

    # Confusion matrix

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=[0, 1]
    )

    fig = px.imshow(
        cm,
        text_auto=True,
        x=["Predicted No", "Predicted Yes"],
        y=["Actual No", "Actual Yes"],
        color_continuous_scale="Blues",
        title="Confusion Matrix"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    # Classification report

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        labels=[0, 1],
        target_names=["No Attrition", "Attrition"],
        output_dict=True,
        zero_division=0
    )

    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )

    # ROC curve

    st.subheader("ROC Curve Analysis")

    fpr, tpr, thresholds = roc_curve(
        y_test,
        y_probability
    )

    auc_score = roc_auc_score(
        y_test,
        y_probability
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=fpr,
            y=tpr,
            mode="lines",
            name="Random Forest"
        )
    )

    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Random Classifier",
            line={"dash": "dash"}
        )
    )

    fig.update_layout(
        title=f"ROC Curve (AUC = {auc_score:.3f})",
        xaxis_title="False Positive Rate",
        yaxis_title="True Positive Rate"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =====================================================
# 13. FEATURE IMPORTANCE
# =====================================================

elif page == "Feature Importance":

    st.header("🧠 Explainable Machine Learning")

    st.write(
        "Permutation importance measures how much "
        "model performance changes when a feature is shuffled."
    )

    st.info(
        "Importance indicates predictive usefulness, "
        "not causation or proof that a feature makes "
        "an employee leave."
    )

    if st.button("Generate Feature Importance"):

        with st.spinner(
            "Calculating feature importance..."
        ):

            importance = permutation_importance(
                model,
                X_test,
                y_test,
                n_repeats=5,
                random_state=42,
                scoring="f1",
                n_jobs=-1
            )

            importance_df = pd.DataFrame({
                "Feature": X.columns,
                "Importance": importance.importances_mean,
                "Standard Deviation": importance.importances_std
            })

            importance_df = importance_df.sort_values(
                "Importance",
                ascending=False
            ).head(15)

            fig = px.bar(
                importance_df.sort_values(
                    "Importance",
                    ascending=True
                ),
                x="Importance",
                y="Feature",
                orientation="h",
                title="Top 15 Predictive Features"
            )

            st.plotly_chart(
                fig,
                use_container_width=True
            )

            st.dataframe(
                importance_df,
                use_container_width=True,
                hide_index=True
            )


# =====================================================
# 14. DEPARTMENT ANALYTICS
# =====================================================

elif page == "Department Analytics":

    st.header("🏢 Department-wise HR Analytics")

    department = st.selectbox(
        "Select Department",
        sorted(df["Department"].dropna().unique())
    )

    filtered_df = df[
        df["Department"] == department
    ]

    total = len(filtered_df)

    left = (
        filtered_df["Attrition"] == "Yes"
    ).sum()

    rate = (left / total * 100) if total else 0

    col1, col2, col3 = st.columns(3)

    col1.metric("Department Employees", total)

    col2.metric("Employees Left", int(left))

    col3.metric("Department Attrition Rate", f"{rate:.2f}%")

    st.subheader("Department Attrition Distribution")

    counts = filtered_df["Attrition"].value_counts()

    fig = px.pie(
        names=counts.index,
        values=counts.values,
        hole=0.45
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.subheader("Job Role Analysis")

    role_data = pd.crosstab(
        filtered_df["JobRole"],
        filtered_df["Attrition"]
    )

    st.bar_chart(role_data)


# =====================================================
# 15. PREDICTION HISTORY
# =====================================================

elif page == "Prediction History":

    st.header("📋 Prediction History")

    history = st.session_state.prediction_history

    if history:

        history_df = pd.DataFrame(history)

        st.dataframe(
            history_df,
            use_container_width=True
        )

        csv = history_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download Prediction History",
            csv,
            "prediction_history.csv",
            "text/csv"
        )

        if st.button("Clear Prediction History"):

            st.session_state.prediction_history = []

            st.rerun()

    else:

        st.info(
            "No predictions have been generated "
            "during this session yet."
        )

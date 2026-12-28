
import streamlit as st
import pandas as pd
import numpy as np
import os
import joblib
from datetime import datetime

# ==================================================
# CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="NeuroPredict AI",
    page_icon="🧠",
    layout="wide"
)

st.title("🧠 NeuroPredict AI")
st.caption("Multi-Domain Predictive Intelligence System")

# ==================================================
# PATHS
# ==================================================

PROCESSED = "processed"
MODELS = "models"
GRAPHS = "graphs"

BEAN_DATA = os.path.join(PROCESSED, "dry_bean_cleaned.csv")
ENERGY_DATA = os.path.join(PROCESSED, "energy_cleaned.csv")
HISTORY = os.path.join(PROCESSED, "prediction_history.csv")

BEAN_MODEL = os.path.join(MODELS, "bean_deep_learning_model.keras")
BEAN_SCALER = os.path.join(MODELS, "bean_scaler.pkl")
BEAN_ENCODER = os.path.join(MODELS, "bean_label_encoder.pkl")

ENERGY_MODEL = os.path.join(MODELS, "energy_deep_learning_model.keras")
ENERGY_SCALER = os.path.join(MODELS, "energy_feature_scaler.pkl")
ENERGY_TARGET = os.path.join(MODELS, "energy_target_scaler.pkl")

os.makedirs(PROCESSED, exist_ok=True)

# ==================================================
# DATA LOADING
# ==================================================

@st.cache_data
def load_csv(path):
    if os.path.exists(path):
        return pd.read_csv(path)
    return None

bean_data = load_csv(BEAN_DATA)
energy_data = load_csv(ENERGY_DATA)

# ==================================================
# MODEL LOADING
# ==================================================

@st.cache_resource
def load_model_file(path):
    from tensorflow.keras.models import load_model
    return load_model(path)

@st.cache_resource
def load_joblib_file(path):
    return joblib.load(path)

# ==================================================
# COMMON FUNCTIONS
# ==================================================

def save_prediction(record):
    new_record = pd.DataFrame([record])

    if os.path.exists(HISTORY):
        old = pd.read_csv(HISTORY)
        updated = pd.concat([old, new_record], ignore_index=True)
    else:
        updated = new_record

    updated.to_csv(HISTORY, index=False)
    st.cache_data.clear()

def show_table(data):
    st.dataframe(data, use_container_width=True)

def available(path):
    return os.path.exists(path)

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("🧠 NeuroPredict AI")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Dataset Upload",
        "Dataset Overview",
        "Data Cleaning",
        "EDA Report",
        "Visualizations",
        "Model Results",
        "Model Performance Dashboard",
        "AI Insights",
        "Bean Prediction",
        "Energy Prediction",
        "Prediction History",
        "Prediction Analytics"
    ]
)

# ==================================================
# 1. DASHBOARD
# ==================================================

if page == "Dashboard":

    st.header("Project Dashboard")

    bean_count = len(bean_data) if bean_data is not None else 0
    energy_count = len(energy_data) if energy_data is not None else 0

    history = load_csv(HISTORY)
    total_predictions = len(history) if history is not None else 0

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Bean Records", f"{bean_count:,}")
    c2.metric("Energy Records", f"{energy_count:,}")
    c3.metric("Total Predictions", f"{total_predictions:,}")
    c4.metric("Prediction Modules", "2")

    st.divider()
    st.subheader("Project Modules")

    status = pd.DataFrame({
        "Module": [
            "Bean Dataset",
            "Energy Dataset",
            "Bean Deep Learning Model",
            "Energy Deep Learning Model"
        ],
        "Status": [
            "Available" if bean_data is not None else "Missing",
            "Available" if energy_data is not None else "Missing",
            "Ready" if all(map(available, [BEAN_MODEL, BEAN_SCALER, BEAN_ENCODER])) else "Missing",
            "Ready" if all(map(available, [ENERGY_MODEL, ENERGY_SCALER, ENERGY_TARGET])) else "Missing"
        ]
    })

    show_table(status)

    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🌱 Bean Classification")
        st.write("Predicts dry bean varieties using 16 numerical features.")
        st.write("Model: Artificial Neural Network")

    with col2:
        st.subheader("⚡ Energy Prediction")
        st.write("Predicts household appliance energy consumption.")
        st.write("Model: Artificial Neural Network")

    if history is not None and not history.empty:
        st.subheader("Recent Predictions")
        show_table(history.tail(5).iloc[::-1])

# ==================================================
# 2. DATASET UPLOAD
# ==================================================

elif page == "Dataset Upload":

    st.header("Dataset Upload")

    uploaded = st.file_uploader(
        "Upload CSV or Excel",
        type=["csv", "xlsx", "xls"]
    )

    if uploaded is not None:
        try:
            if uploaded.name.endswith(".csv"):
                data = pd.read_csv(uploaded)
            else:
                data = pd.read_excel(uploaded)

            st.success("Dataset uploaded successfully")
            st.write("Shape:", data.shape)
            show_table(data.head())

        except Exception as e:
            st.error(str(e))

# ==================================================
# 3. DATASET OVERVIEW
# ==================================================

elif page == "Dataset Overview":

    st.header("Dataset Overview")

    choice = st.selectbox(
        "Select Dataset",
        ["Dry Bean Dataset", "Energy Dataset"]
    )

    data = bean_data if choice == "Dry Bean Dataset" else energy_data

    if data is None:
        st.error("Dataset not found.")
    else:
        st.write("Rows:", len(data))
        st.write("Columns:", len(data.columns))
        st.subheader("First Five Rows")
        show_table(data.head())

        st.subheader("Column Names")
        st.write(list(data.columns))

        st.subheader("Statistical Summary")
        show_table(data.describe(include="all").T)

# ==================================================
# 4. DATA CLEANING
# ==================================================

elif page == "Data Cleaning":

    st.header("Data Cleaning Report")

    for name, data in [
        ("Dry Bean Dataset", bean_data),
        ("Energy Dataset", energy_data)
    ]:
        st.subheader(name)

        if data is None:
            st.warning("Dataset not found.")
            continue

        c1, c2, c3 = st.columns(3)

        c1.metric("Rows", len(data))
        c2.metric("Missing Values", int(data.isnull().sum().sum()))
        c3.metric("Duplicate Rows", int(data.duplicated().sum()))

        missing = data.isnull().sum()
        show_table(missing[missing > 0].to_frame("Missing Values"))

# ==================================================
# 5. EDA REPORT
# ==================================================

elif page == "EDA Report":

    st.header("Exploratory Data Analysis")

    report = os.path.join(PROCESSED, "EDA_Summary_Report.txt")

    if os.path.exists(report):
        with open(report, "r", encoding="utf-8") as f:
            st.text(f.read())
    else:
        st.warning("EDA report not found.")

    if bean_data is not None:
        st.subheader("Bean Class Distribution")
        show_table(bean_data["Class"].value_counts().to_frame("Count"))

    if energy_data is not None:
        st.subheader("Energy Statistics")
        st.write(energy_data["Appliances"].describe())

# ==================================================
# 6. VISUALIZATIONS
# ==================================================

elif page == "Visualizations":

    st.header("Project Visualizations")

    if not os.path.exists(GRAPHS):
        st.warning("Graphs folder not found.")
    else:
        graph_files = [
            f for f in os.listdir(GRAPHS)
            if f.lower().endswith(".png")
        ]

        if graph_files:
            selected = st.selectbox("Select Graph", graph_files)

            st.image(
                os.path.join(GRAPHS, selected),
                caption=selected,
                use_container_width=True
            )
            st.write("Available graphs:", len(graph_files))
        else:
            st.warning("No graph images found.")

# ==================================================
# 7. MODEL RESULTS
# ==================================================

elif page == "Model Results":

    st.header("Model Results")

    files = {
        "Machine Learning Comparison": "model_comparison.csv",
        "ML vs Deep Learning": "ml_vs_deep_learning.csv",
        "Energy Model Comparison": "energy_model_comparison.csv",
        "Bean Evaluation": "model_evaluation_results.csv",
        "Best Model": "best_model_results.csv"
    }

    choice = st.selectbox("Select Result", list(files.keys()))
    path = os.path.join(PROCESSED, files[choice])

    if os.path.exists(path):
        show_table(pd.read_csv(path))
    else:
        st.warning("Selected result file not found.")

# ==================================================
# 8. MODEL PERFORMANCE DASHBOARD
# ==================================================

elif page == "Model Performance Dashboard":

    st.header("Model Performance Dashboard")

    for title, filename in [
        ("Bean ML vs DL", "ml_vs_deep_learning.csv"),
        ("Energy Model Comparison", "energy_model_comparison.csv")
    ]:
        path = os.path.join(PROCESSED, filename)

        st.subheader(title)

        if not os.path.exists(path):
            st.warning(f"{filename} not found.")
            continue

        results = pd.read_csv(path)
        show_table(results)

        numeric = results.select_dtypes(include=np.number).columns.tolist()

        if numeric:
            metric = st.selectbox(
                f"Choose metric for {title}",
                numeric,
                key=filename
            )

            if "Model" in results.columns:
                st.bar_chart(results.set_index("Model")[[metric]])

# ==================================================
# 9. AI INSIGHTS
# ==================================================

elif page == "AI Insights":

    st.header("AI-Based Insights")

    st.info(
        "This page displays insights derived from saved analysis reports. "
        "No external generative AI service is connected."
    )

    report = os.path.join(PROCESSED, "deep_learning_final_report.txt")

    if os.path.exists(report):
        with open(report, "r", encoding="utf-8") as f:
            st.text(f.read())
    else:
        st.warning("Deep learning report not found.")

    if bean_data is not None:
        counts = bean_data["Class"].value_counts()

        st.subheader("Bean Dataset")
        st.write("Most common:", counts.idxmax())
        st.write("Least common:", counts.idxmin())
        st.write("Total varieties:", len(counts))

    if energy_data is not None:
        st.subheader("Energy Dataset")
        st.write("Average consumption:", round(energy_data["Appliances"].mean(), 2), "Wh")
        st.write("Maximum consumption:", energy_data["Appliances"].max(), "Wh")

# ==================================================
# 10. BEAN PREDICTION
# ==================================================

elif page == "Bean Prediction":

    st.header("🌱 Bean Variety Prediction")

    if bean_data is None:
        st.error("Bean dataset not found.")

    elif not all(map(available, [BEAN_MODEL, BEAN_SCALER, BEAN_ENCODER])):
        st.error("Bean model files are missing.")

    else:
        features = [c for c in bean_data.columns if c != "Class"]
        sample = bean_data[features].iloc[0]

        values = {}

        with st.form("bean_form"):

            st.write("Enter bean measurements:")

            for feature in features:
                values[feature] = st.number_input(
                    feature,
                    value=float(sample[feature]),
                    format="%.6f"
                )

            submit = st.form_submit_button("Predict Bean Variety")

        if submit:
            try:
                model = load_model_file(BEAN_MODEL)
                scaler = load_joblib_file(BEAN_SCALER)
                encoder = load_joblib_file(BEAN_ENCODER)

                input_df = pd.DataFrame([values], columns=features)
                scaled = scaler.transform(input_df)

                probabilities = model.predict(scaled, verbose=0)[0]

                index = int(np.argmax(probabilities))
                predicted = encoder.inverse_transform([index])[0]
                confidence = float(probabilities[index] * 100)

                st.success(f"Predicted Bean Variety: {predicted}")
                st.metric("Confidence", f"{confidence:.2f}%")

                probability_table = pd.DataFrame({
                    "Bean Class": encoder.classes_,
                    "Probability (%)": probabilities * 100
                }).sort_values("Probability (%)", ascending=False)

                show_table(probability_table)

                save_prediction({
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Prediction_Type": "Bean Classification",
                    "Actual_Value": np.nan,
                    "Predicted_Value": str(predicted),
                    "Confidence_Percent": confidence,
                    "Absolute_Error": np.nan
                })

                st.success("Prediction saved successfully.")

            except Exception as e:
                st.error(f"Prediction failed: {e}")

# ==================================================
# 11. ENERGY PREDICTION
# ==================================================

elif page == "Energy Prediction":

    st.header("⚡ Energy Consumption Prediction")

    if energy_data is None:
        st.error("Energy dataset not found.")

    elif not all(map(available, [ENERGY_MODEL, ENERGY_SCALER, ENERGY_TARGET])):
        st.error("Energy model files are missing.")

    else:
        features = [
            c for c in energy_data.columns
            if c not in ["date", "Appliances"]
        ]

        sample = energy_data[features].iloc[0]
        actual = float(energy_data["Appliances"].iloc[0])

        values = {}

        st.info("Demo mode: Default values are from an existing dataset record.")

        with st.form("energy_form"):

            for feature in features:
                values[feature] = st.number_input(
                    feature,
                    value=float(sample[feature]),
                    format="%.6f"
                )

            submit = st.form_submit_button("Predict Energy Consumption")

        if submit:
            try:
                model = load_model_file(ENERGY_MODEL)
                scaler = load_joblib_file(ENERGY_SCALER)
                target_scaler = load_joblib_file(ENERGY_TARGET)

                input_df = pd.DataFrame([values], columns=features)
                scaled = scaler.transform(input_df)

                prediction_scaled = model.predict(scaled, verbose=0)

                predicted = float(
                    target_scaler.inverse_transform(
                        prediction_scaled.reshape(-1, 1)
                    )[0][0]
                )

                error = abs(predicted - actual)

                st.success("Energy prediction completed.")

                c1, c2, c3 = st.columns(3)

                c1.metric("Predicted Consumption", f"{predicted:.2f} Wh")
                c2.metric("Sample Actual Consumption", f"{actual:.2f} Wh")
                c3.metric("Absolute Difference", f"{error:.2f} Wh")

                st.caption(
                    "Actual value is from the original sample record, "
                    "not a verified actual value for newly entered measurements."
                )

                save_prediction({
                    "Timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "Prediction_Type": "Energy Regression",
                    "Actual_Value": actual,
                    "Predicted_Value": predicted,
                    "Confidence_Percent": np.nan,
                    "Absolute_Error": error
                })

                st.success("Prediction saved successfully.")

            except Exception as e:
                st.error(f"Prediction failed: {e}")

# ==================================================
# 12. PREDICTION HISTORY
# ==================================================

elif page == "Prediction History":

    st.header("Prediction History")

    if not os.path.exists(HISTORY):
        st.info("No predictions saved yet.")

    else:
        history = pd.read_csv(HISTORY)

        if history.empty:
            st.info("No prediction records available.")
        else:
            st.metric("Total Predictions", len(history))
            show_table(history.tail(100).iloc[::-1])

            if "Prediction_Type" in history.columns:
                st.subheader("Prediction Type Summary")
                st.bar_chart(history["Prediction_Type"].value_counts())

# ==================================================
# 13. PREDICTION ANALYTICS
# ==================================================

elif page == "Prediction Analytics":

    st.header("Prediction Analytics")

    if not os.path.exists(HISTORY):
        st.info("No prediction records available.")

    else:
        history = pd.read_csv(HISTORY)

        if history.empty:
            st.info("Make a prediction to see analytics.")

        else:
            bean_count = (
                history["Prediction_Type"] == "Bean Classification"
            ).sum()

            energy_count = (
                history["Prediction_Type"] == "Energy Regression"
            ).sum()

            c1, c2, c3 = st.columns(3)

            c1.metric("Total Predictions", len(history))
            c2.metric("Bean Predictions", int(bean_count))
            c3.metric("Energy Predictions", int(energy_count))

            st.subheader("Predictions by Type")
            st.bar_chart(history["Prediction_Type"].value_counts())

            energy_history = history[
                history["Prediction_Type"] == "Energy Regression"
            ]

            if not energy_history.empty:
                errors = pd.to_numeric(
                    energy_history["Absolute_Error"],
                    errors="coerce"
                ).dropna()

                if not errors.empty:
                    st.subheader("Energy Error Analysis")

                    c1, c2, c3 = st.columns(3)

                    c1.metric("Average Error", f"{errors.mean():.2f} Wh")
                    c2.metric("Minimum Error", f"{errors.min():.2f} Wh")
                    c3.metric("Maximum Error", f"{errors.max():.2f} Wh")

                    st.line_chart(errors.reset_index(drop=True))

            st.subheader("Recent Predictions")
            show_table(history.tail(10).iloc[::-1])

# ==================================================
# FOOTER
# ==================================================

st.sidebar.divider()
st.sidebar.caption("NeuroPredict AI | Final Year Project")
st.sidebar.caption("Python | Streamlit | ML | Deep Learning")

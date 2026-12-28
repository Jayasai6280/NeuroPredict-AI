
# NeuroPredict AI

### Deep Learning-Based Multi-Domain Predictive Intelligence & Intelligent Decision Support System

NeuroPredict AI is an interactive predictive intelligence application that combines Data Science, Machine Learning, and Deep Learning to solve prediction problems across multiple domains.

The application currently includes two independent predictive modules:

- **Dry Bean Classification:** Predicts the variety of a dry bean using its physical characteristics.
- **Energy Consumption Prediction:** Estimates appliance energy consumption using environmental and sensor-related features.

---

## Project Objectives

- Build an end-to-end predictive intelligence application.
- Perform data cleaning and exploratory data analysis.
- Develop and evaluate Machine Learning models.
- Implement Deep Learning neural networks.
- Compare model performance.
- Provide interactive predictions through a Streamlit dashboard.
- Generate visual reports and prediction insights.

---

## Key Features

- Interactive Streamlit dashboard.
- Dataset upload and overview.
- Data cleaning and preprocessing.
- Exploratory Data Analysis (EDA).
- Data visualizations and correlation heatmaps.
- Machine Learning model comparison.
- Deep Learning prediction modules.
- Bean variety classification.
- Energy consumption regression.
- Model performance dashboard.
- Explainable AI feature importance insights.
- Prediction history and analytics.

---

## Technology Stack

| Category | Technologies |
|---|---|
| Programming | Python |
| Data Analysis | Pandas, NumPy |
| Visualization | Matplotlib, Seaborn |
| Machine Learning | Scikit-learn |
| Deep Learning | TensorFlow, Keras |
| Web Application | Streamlit |
| Model Storage | Joblib, Pickle |
| Version Control | Git, GitHub |

---

## Datasets

### 1. Dry Bean Dataset

- Source: UCI Machine Learning Repository
- Task: Multiclass Classification
- Original records: 13,611
- Cleaned records: 13,543
- Target variable: `Class`
- Number of bean varieties: 7

Dataset: https://archive.ics.uci.edu/dataset/602/dry+bean+dataset

### 2. Appliances Energy Prediction Dataset

- Source: UCI Machine Learning Repository
- Task: Regression
- Records: 19,735
- Target variable: `Appliances`
- Objective: Predict appliance energy consumption.

Dataset: https://archive.ics.uci.edu/dataset/374/appliances+energy+prediction

---

## Machine Learning Results

Dry Bean classification test-set results:

| Model | Accuracy |
|---|---:|
| Logistic Regression | 91.92% |
| Decision Tree | 89.55% |
| Random Forest | 91.92% |

These are the recorded Machine Learning evaluation results on the held-out test set.

---

## Project Screenshots

### Dashboard

![Dashboard](screenshots/dashboard.png)

### Dataset Overview

![Dataset Overview](screenshots/dataset_overview.png)

### EDA Visualizations

![EDA Visualizations](screenshots/eda_visualizations.png)

### EDA Report

![EDA Report](screenshots/eda_report.png)

### Model Performance

![Model Performance](screenshots/model_performance.png)

### Bean Prediction

![Bean Prediction](screenshots/bean_prediction.png)

### Energy Prediction

![Energy Prediction](screenshots/energy_prediction.png)

### Prediction History

![Prediction History](screenshots/prediction_history.png)

### Prediction Analytics

![Prediction Analytics](screenshots/prediction_analytics.png)

---

## Project Structure

```text
NeuroPredict-AI/
│
├── app.py
├── main.py
├── requirements.txt
├── README.md
│
├── dataset/
│   ├── Dry_Bean_Dataset.xlsx
│   └── energydata_complete.csv
│
├── models/
│   ├── bean_deep_learning_model.keras
│   ├── bean_label_encoder.pkl
│   ├── bean_scaler.pkl
│   ├── best_bean_model.pkl
│   ├── energy_deep_learning_model.keras
│   ├── energy_feature_scaler.pkl
│   └── energy_target_scaler.pkl
│
├── processed/
├── graphs/
└── screenshots/
```

---

## Installation and Execution

### Step 1: Clone the Repository

```bash
git clone https://github.com/Jayasai6280/NeuroPredict-AI.git
```

### Step 2: Open Project Folder

```bash
cd NeuroPredict-AI
```

### Step 3: Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your web browser.

---

## Future Enhancements

- Large Language Model-based explanations.
- Automated model selection.
- Cloud deployment.
- Advanced interactive analytics.
- Additional predictive domains.

---

## Project Status

**Implemented:** An interactive predictive intelligence application with separate classification and regression modules, Machine Learning, Deep Learning, visual analytics, and prediction tracking.

---

## Author

**Geddam Jayasai**

GitHub: https://github.com/Jayasai6280

Project Repository: https://github.com/Jayasai6280/NeuroPredict-AI

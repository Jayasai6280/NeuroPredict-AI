
import os
import pandas as pd
import numpy as np

os.makedirs("processed", exist_ok=True)

print("\n========== NEUROPREDICT AI ==========")
print("TASK 7.4: INTELLIGENT RECOMMENDATION SYSTEM")

recommendations = []

# =====================================
# 1. BEAN PREDICTION ANALYSIS
# =====================================

bean_file = "processed/prediction_confidence_analysis.csv"

if os.path.exists(bean_file):

    bean = pd.read_csv(bean_file)

    avg_confidence = bean["Confidence_Percentage"].mean()

    correct = (
        bean["Prediction_Status"] == "Correct"
    ).sum()

    total = len(bean)

    accuracy = correct / total * 100

    low_confidence = (
        bean["Confidence_Percentage"] < 50
    ).sum()

    print("\nBEAN MODEL ANALYSIS")
    print(f"Prediction Accuracy: {accuracy:.2f}%")
    print(f"Average Confidence: {avg_confidence:.2f}%")
    print(f"Low Confidence Predictions: {low_confidence}")

    recommendations.append("BEAN CLASSIFICATION RECOMMENDATIONS")
    recommendations.append("--------------------------------------")

    if accuracy >= 90:
        recommendations.append(
            "The bean classification model has strong test performance."
        )
    elif accuracy >= 75:
        recommendations.append(
            "The bean classification model has reasonable test performance. "
            "Further tuning may improve it."
        )
    else:
        recommendations.append(
            "The bean classification model needs improvement. "
            "Review preprocessing, model architecture and training."
        )

    if avg_confidence >= 80:
        recommendations.append(
            "Average prediction confidence is high."
        )
    else:
        recommendations.append(
            "Review predictions with lower confidence before relying on them."
        )

    recommendations.append(
        f"{low_confidence} predictions have confidence below 50%. "
        "These predictions should receive additional review."
    )

else:
    print("Bean confidence report not found.")

# =====================================
# 2. ENERGY CONSUMPTION ANALYSIS
# =====================================

energy_file = "processed/energy_cleaned.csv"

if os.path.exists(energy_file):

    energy = pd.read_csv(energy_file)

    average = energy["Appliances"].mean()
    maximum = energy["Appliances"].max()
    standard_deviation = energy["Appliances"].std()

    print("\nENERGY ANALYSIS")
    print(f"Average Consumption: {average:.2f} Wh")
    print(f"Maximum Consumption: {maximum:.2f} Wh")

    recommendations.append("")
    recommendations.append("ENERGY CONSUMPTION RECOMMENDATIONS")
    recommendations.append("--------------------------------------")

    high_threshold = average + standard_deviation

    high_records = (
        energy["Appliances"] > high_threshold
    ).sum()

    if high_records > 0:
        recommendations.append(
            f"{high_records} records exceed the average consumption "
            "by more than one standard deviation. "
            "Investigate these periods for possible energy-saving opportunities."
        )

    recommendations.append(
        "Monitor appliance consumption over time to identify "
        "repeated high-consumption periods."
    )

    recommendations.append(
        "Consider improving energy efficiency through usage scheduling "
        "and reducing unnecessary appliance operation."
    )

# =====================================
# 3. GENERAL PROJECT RECOMMENDATIONS
# =====================================

recommendations.append("")
recommendations.append("GENERAL RECOMMENDATIONS")
recommendations.append("--------------------------------------")

recommendations.append(
    "Use separate models for different prediction tasks."
)

recommendations.append(
    "Evaluate models using test data and appropriate performance metrics."
)

recommendations.append(
    "Review low-confidence predictions before making decisions."
)

recommendations.append(
    "Retrain models when new representative data becomes available."
)

# =====================================
# 4. DISPLAY AND SAVE
# =====================================

report = "\n".join(recommendations)

print("\n========== GENERATED RECOMMENDATIONS ==========")
print(report)

with open(
    "processed/ai_recommendations_report.txt",
    "w",
    encoding="utf-8"
) as file:
    file.write(report)

print("\nReport saved successfully:")
print("processed/ai_recommendations_report.txt")

print("\n========== TASK 7.4 COMPLETED ==========")

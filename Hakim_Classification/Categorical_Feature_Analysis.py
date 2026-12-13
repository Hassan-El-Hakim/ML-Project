
import pandas as pd
import numpy as np

from scipy.stats import chi2_contingency

from preprocessing import load_and_prepare_data


# ---------------------------------------------------------
# Cramer's V calculation
# ---------------------------------------------------------

def calculate_cramers_v(feature, target):

    # Create a contingency table.
    contingency_table = pd.crosstab(feature, target)

    # Calculate chi-square statistic.
    chi2 = chi2_contingency(contingency_table)[0]

    # Number of observations.
    n = contingency_table.sum().sum()

    # Number of rows and columns.
    rows, columns = contingency_table.shape

    # Bias-corrected Cramer's V.
    if n <= 1 or min(rows - 1, columns - 1) <= 0:
        return 0.0

    phi2 = chi2 / n

    phi2_corrected = max(
        0,
        phi2 - ((columns - 1) * (rows - 1)) / (n - 1)
    )

    rows_corrected = rows - ((rows - 1) ** 2) / (n - 1)
    columns_corrected = columns - ((columns - 1) ** 2) / (n - 1)

    denominator = min(rows_corrected - 1, columns_corrected - 1)

    if denominator <= 0:
        return 0.0

    return np.sqrt(phi2_corrected / denominator)


# ---------------------------------------------------------
# Load training data
# ---------------------------------------------------------

X_train, X_test, y_train, y_test, numerical_columns, categorical_columns = load_and_prepare_data()


# ---------------------------------------------------------
# Calculate categorical feature associations
# ---------------------------------------------------------

association_results = []

for column in categorical_columns:

    # Replace missing values with a readable category.
    feature = X_train[column].fillna("Unknown").astype(str)

    # Calculate Cramer's V with the target.
    cramers_v = calculate_cramers_v(feature, y_train)

    association_results.append({
        "Feature": column,
        "Cramers_V": cramers_v,
        "Unique_Categories": feature.nunique()
    })


# Convert results to DataFrame.
association_results = pd.DataFrame(association_results)

# Sort by association strength.
association_results = association_results.sort_values(
    by="Cramers_V",
    ascending=False
)


# ---------------------------------------------------------
# Print overall association results
# ---------------------------------------------------------

print("\n" + "=" * 80)
print("CATEGORICAL FEATURE-TO-TARGET ASSOCIATION")
print("=" * 80)

print(association_results.to_string(
    index=False,
    formatters={
        "Cramers_V": "{:.4f}".format
    }
))


# ---------------------------------------------------------
# Print cancellation rate for every category
# ---------------------------------------------------------

print("\n" + "=" * 80)
print("CANCELLATION RATE BY CATEGORY")
print("=" * 80)

for column in categorical_columns:

    print("\n" + "-" * 80)
    print(f"FEATURE: {column}")
    print("-" * 80)

    category_data = pd.DataFrame({
        "Category": X_train[column].fillna("Unknown").astype(str),
        "IsCanceled": y_train
    })

    category_summary = (
        category_data.groupby("Category")["IsCanceled"]
        .agg(
            Bookings="count",
            Cancellations="sum",
            Cancellation_Rate="mean"
        )
        .reset_index()
    )

    # Keep categories with at least 50 bookings
    # to avoid overinterpreting very small groups.
    category_summary = category_summary[
        category_summary["Bookings"] >= 50
    ]

    category_summary = category_summary.sort_values(
        by="Cancellation_Rate",
        ascending=False
    )

    if category_summary.empty:
        print("No categories have at least 50 bookings.")
    else:
        category_summary["Cancellation_Rate"] *= 100

        print(category_summary.to_string(
            index=False,
            formatters={
                "Cancellation_Rate": "{:.2f}%".format
            }
        ))

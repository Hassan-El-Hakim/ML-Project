
import pandas as pd

from preprocessing import load_and_prepare_data


# ---------------------------------------------------------
# Load training data
# ---------------------------------------------------------

X_train, X_test, y_train, y_test, numerical_columns, categorical_columns = load_and_prepare_data()


# ---------------------------------------------------------
# Calculate correlation between numerical features
# ---------------------------------------------------------

# Select only numerical features.
numerical_data = X_train[numerical_columns].copy()

# Calculate Pearson correlation matrix.
correlation_matrix = numerical_data.corr(method="pearson")

# Get the upper triangle to avoid duplicate pairs
# and avoid printing a feature correlated with itself.
upper_triangle = correlation_matrix.where(
    pd.DataFrame(
        True,
        index=correlation_matrix.index,
        columns=correlation_matrix.columns
    ).where(
        pd.DataFrame(
            [[i < j for j in range(len(correlation_matrix.columns))]
             for i in range(len(correlation_matrix.index))],
            index=correlation_matrix.index,
            columns=correlation_matrix.columns
        ),
        False
    )
)

# Convert the correlation matrix into feature pairs.
correlation_pairs = (
    upper_triangle.stack()
    .reset_index()
)

correlation_pairs.columns = [
    "Feature_1",
    "Feature_2",
    "Correlation"
]

# Sort by absolute correlation, strongest first.
correlation_pairs["Absolute_Correlation"] = (
    correlation_pairs["Correlation"].abs()
)

correlation_pairs = correlation_pairs.sort_values(
    by="Absolute_Correlation",
    ascending=False
)


# ---------------------------------------------------------
# Print results
# ---------------------------------------------------------

print("\n" + "=" * 80)
print("NUMERICAL FEATURE-TO-FEATURE CORRELATION")
print("=" * 80)

print(correlation_pairs.to_string(
    index=False,
    formatters={
        "Correlation": "{:.4f}".format,
        "Absolute_Correlation": "{:.4f}".format
    }
))

print("\n" + "=" * 80)
print("HIGHLY CORRELATED FEATURE PAIRS (|correlation| >= 0.70)")
print("=" * 80)

high_correlations = correlation_pairs[
    correlation_pairs["Absolute_Correlation"] >= 0.70
]

if high_correlations.empty:
    print("No feature pairs found with absolute correlation >= 0.70.")
else:
    print(high_correlations.to_string(
        index=False,
        formatters={
            "Correlation": "{:.4f}".format,
            "Absolute_Correlation": "{:.4f}".format
        }
    ))

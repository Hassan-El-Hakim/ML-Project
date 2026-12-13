
import pandas as pd

from preprocessing import load_and_prepare_data


# ---------------------------------------------------------
# Load training data
# ---------------------------------------------------------

X_train, X_test, y_train, y_test, numerical_columns, categorical_columns = load_and_prepare_data()


# ---------------------------------------------------------
# Calculate correlation with target
# ---------------------------------------------------------

# Select numerical features.
numerical_data = X_train[numerical_columns].copy()

# Add target temporarily for correlation calculation.
numerical_data["IsCanceled"] = y_train

# Calculate correlation of every numerical feature with target.
target_correlations = numerical_data.corr(method="pearson")["IsCanceled"]

# Remove the target's correlation with itself.
target_correlations = target_correlations.drop("IsCanceled")

# Convert results to DataFrame.
correlation_results = target_correlations.reset_index()

correlation_results.columns = [
    "Feature",
    "Correlation_With_IsCanceled"
]

# Calculate absolute correlation for sorting.
correlation_results["Absolute_Correlation"] = (
    correlation_results["Correlation_With_IsCanceled"].abs()
)

# Sort strongest relationships first.
correlation_results = correlation_results.sort_values(
    by="Absolute_Correlation",
    ascending=False
)


# ---------------------------------------------------------
# Print results
# ---------------------------------------------------------

print("\n" + "=" * 80)
print("NUMERICAL FEATURE-TO-TARGET CORRELATION")
print("=" * 80)

print(correlation_results.to_string(
    index=False,
    formatters={
        "Correlation_With_IsCanceled": "{:.4f}".format,
        "Absolute_Correlation": "{:.4f}".format
    }
))

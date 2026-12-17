
import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing import OutlierReplacer


# Features selected for the P8 and P9 outlier replacement experiments.
OUTLIER_COLUMNS = [
    "ADR",
    "LeadTime",
    "StaysInWeekNights",
    "StaysInWeekendNights",
    "TotalOfSpecialRequests"
]


# Features created by the P7 feature engineering experiment.
ENGINEERED_NUMERICAL_COLUMNS = [
    "TotalNights",
    "TotalGuests",
    "IsFamily"
]


# Used in P6: clips values outside the IQR boundaries.
class IQRClipper(BaseEstimator, TransformerMixin):

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):

        self.bounds_ = {}

        for col in self.columns:

            Q1 = X[col].quantile(0.25)
            Q3 = X[col].quantile(0.75)

            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            self.bounds_[col] = (lower, upper)

        return self

    def transform(self, X):

        X = X.copy()

        for col in self.columns:

            lower, upper = self.bounds_[col]

            X[col] = X[col].clip(
                lower=lower,
                upper=upper
            )

        return X


# Used in P7: creates TotalNights, TotalGuests, and IsFamily.
class FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):

        X = X.copy()

        X["TotalNights"] = (
            X["StaysInWeekendNights"]
            + X["StaysInWeekNights"]
        )

        X["TotalGuests"] = (
            X["Adults"]
            + X["Children"]
            + X["Babies"]
        )

        X["IsFamily"] = (
            (X["Children"] + X["Babies"]) > 0
        ).astype(int)

        return X


# Shared helper used by P11-P16:
# applies the selected transformations, followed by
# scaling, KNN imputation, optional post-imputation scaling,
# and categorical encoding.
def build_combined_preprocessor(
    numerical_columns,
    categorical_columns,
    transformations,
    scale_numeric=True,
    categorical_strategy="constant"
):

    # P4: scaling BEFORE KNN is necessary because
    # KNNImputer calculates distances between samples.
    numerical_steps = [

        ("pre_knn_scaler", StandardScaler()),

        ("imputer", KNNImputer(n_neighbors=5))
    ]

    # Optional scaling AFTER imputation.
    if scale_numeric:

        numerical_steps.append(
            ("post_knn_scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_steps)

    if categorical_strategy == "constant":

        from sklearn.impute import SimpleImputer

        categorical_imputer = SimpleImputer(
            strategy="constant",
            fill_value="Unknown"
        )

    else:

        from sklearn.impute import SimpleImputer

        categorical_imputer = SimpleImputer(
            strategy=categorical_strategy
        )

    categorical_pipeline = Pipeline([
        ("imputer", categorical_imputer),

        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    final_preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical",
                numerical_pipeline,
                numerical_columns
            ),
            (
                "categorical",
                categorical_pipeline,
                categorical_columns
            )
        ],
        sparse_threshold=0
    )

    return Pipeline(
        transformations + [
            ("final_preprocessing", final_preprocessor)
        ]
    )


# P11 = P4 + P6:
# IQR clipping followed by KNN imputation.
def build_P11(
    numerical_columns,
    categorical_columns,
    scale_numeric=True
):

    transformations = [

        ("outlier_clipping", IQRClipper(numerical_columns))

    ]

    return build_combined_preprocessor(
        numerical_columns,
        categorical_columns,
        transformations,
        scale_numeric=scale_numeric,
        categorical_strategy="constant"
    )


# P12 = P4 + P8:
# Mean outlier replacement followed by KNN imputation.
def build_P12(
    numerical_columns,
    categorical_columns,
    scale_numeric=True
):

    transformations = [

        ("outlier_replacement", OutlierReplacer(
            OUTLIER_COLUMNS,
            strategy="mean"
        ))

    ]

    return build_combined_preprocessor(
        numerical_columns,
        categorical_columns,
        transformations,
        scale_numeric=scale_numeric,
        categorical_strategy="most_frequent"
    )


# P13 = P4 + P9:
# Median outlier replacement followed by KNN imputation.
def build_P13(
    numerical_columns,
    categorical_columns,
    scale_numeric=True
):

    transformations = [

        ("outlier_replacement", OutlierReplacer(
            OUTLIER_COLUMNS,
            strategy="median"
        ))

    ]

    return build_combined_preprocessor(
        numerical_columns,
        categorical_columns,
        transformations,
        scale_numeric=scale_numeric,
        categorical_strategy="most_frequent"
    )


# P14 = P4 + P7:
# Feature engineering followed by KNN imputation.
def build_P14(
    numerical_columns,
    categorical_columns,
    scale_numeric=True
):

    transformations = [

        ("feature_engineering", FeatureEngineer())

    ]

    updated_numerical_columns = (
        numerical_columns + ENGINEERED_NUMERICAL_COLUMNS
    )

    return build_combined_preprocessor(
        updated_numerical_columns,
        categorical_columns,
        transformations,
        scale_numeric=scale_numeric,
        categorical_strategy="constant"
    )


# P15 = P4 + P7 + P6:
# Feature engineering, IQR clipping, then KNN imputation.
def build_P15(
    numerical_columns,
    categorical_columns,
    scale_numeric=True
):

    updated_numerical_columns = (
        numerical_columns + ENGINEERED_NUMERICAL_COLUMNS
    )

    transformations = [

        ("feature_engineering", FeatureEngineer()),

        ("outlier_clipping", IQRClipper(
            updated_numerical_columns
        ))

    ]

    return build_combined_preprocessor(
        updated_numerical_columns,
        categorical_columns,
        transformations,
        scale_numeric=scale_numeric,
        categorical_strategy="constant"
    )


# P16 = P14 - Original features used in feature engineering.
# Feature engineering followed by KNN imputation.
def build_P16(
    numerical_columns,
    categorical_columns,
    scale_numeric=True
):

    transformations = [

        ("feature_engineering", FeatureEngineer())

    ]

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in [
            "StaysInWeekendNights",
            "StaysInWeekNights",
            "Adults",
            "Children",
            "Babies"
        ]
    ]

    selected_numerical_columns += ENGINEERED_NUMERICAL_COLUMNS

    return build_combined_preprocessor(
        selected_numerical_columns,
        categorical_columns,
        transformations,
        scale_numeric=scale_numeric,
        categorical_strategy="constant"
    )

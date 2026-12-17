import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer, KNNImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ENGINEERED_NUMERICAL_COLUMNS = [
    "TotalNights",
    "TotalGuests",
    "IsFamily"
]


# ---------------------------------------------------------
# Individual Feature Engineers
# ---------------------------------------------------------

class SingleFeatureEngineer(BaseEstimator, TransformerMixin):

    def __init__(self, feature):
        self.feature = feature

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        if self.feature == "TotalNights":
            X["TotalNights"] = (
                X["StaysInWeekendNights"] +
                X["StaysInWeekNights"]
            )

        elif self.feature == "TotalGuests":
            X["TotalGuests"] = (
                X["Adults"] +
                X["Children"] +
                X["Babies"]
            )

        elif self.feature == "IsFamily":
            X["IsFamily"] = (
                (X["Children"] + X["Babies"]) > 0
            ).astype(int)

        elif self.feature == "PreviousCancellationRate":
            total_previous_bookings = (
                X["PreviousCancellations"] +
                X["PreviousBookingsNotCanceled"]
            )

            X["PreviousCancellationRate"] = np.divide(
                X["PreviousCancellations"],
                total_previous_bookings,
                out=np.zeros(len(X), dtype=float),
                where=total_previous_bookings != 0
            )

        elif self.feature == "LeadTime_SpecialRequests":
            X["LeadTime_SpecialRequests"] = (
                X["LeadTime"] *
                X["TotalOfSpecialRequests"]
            )

        elif self.feature == "DepositType_MarketSegment":
            X["DepositType_MarketSegment"] = (
                X["DepositType"].fillna("Unknown").astype(str) +
                "_" +
                X["MarketSegment"].fillna("Unknown").astype(str)
            )

        return X


# ---------------------------------------------------------
# Combined Feature Engineer
# Used in CX13
# ---------------------------------------------------------

class CombinedFeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        features = [
            "PreviousCancellationRate",
            "LeadTime_SpecialRequests",
            "DepositType_MarketSegment"
        ]

        for feature in features:
            X = SingleFeatureEngineer(feature).transform(X)

        return X


# ---------------------------------------------------------
# P16 Feature Engineer
# ---------------------------------------------------------

class FeatureEngineer(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = X.copy()

        X["TotalNights"] = (
            X["StaysInWeekendNights"] +
            X["StaysInWeekNights"]
        )

        X["TotalGuests"] = (
            X["Adults"] +
            X["Children"] +
            X["Babies"]
        )

        X["IsFamily"] = (
            (X["Children"] + X["Babies"]) > 0
        ).astype(int)

        return X


# ---------------------------------------------------------
# Common P4 Preprocessor Builder
# ---------------------------------------------------------

def build_P4_preprocessor(
    numerical_columns,
    categorical_columns,
    scale_numeric=True,
    remove_numerical=None,
    additional_numerical=None,
    remove_categorical=None,
    additional_categorical=None
):

    remove_numerical = remove_numerical or []
    additional_numerical = additional_numerical or []
    remove_categorical = remove_categorical or []
    additional_categorical = additional_categorical or []

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in remove_numerical
    ]

    selected_numerical_columns.extend(additional_numerical)

    selected_categorical_columns = [
        col for col in categorical_columns
        if col not in remove_categorical
    ]

    selected_categorical_columns.extend(additional_categorical)

    # P4:
    # StandardScaler -> KNNImputer -> optional StandardScaler

    numerical_pipeline_steps = [
        ("scaler_before_imputation", StandardScaler()),
        ("imputer", KNNImputer(n_neighbors=5))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(
            ("scaler_after_imputation", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(
            strategy="constant",
            fill_value="Unknown"
        )),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    return ColumnTransformer(
        transformers=[
            ("num", numerical_pipeline, selected_numerical_columns),
            ("cat", categorical_pipeline, selected_categorical_columns)
        ],
        sparse_threshold=0
    )


# ---------------------------------------------------------
# CX1 - CX6: P4 + Individual Feature Engineering
# ---------------------------------------------------------


# CX1 = P4 + TotalNights

def build_CX1(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = numerical_columns.copy()
    selected_numerical_columns.append("TotalNights")

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("TotalNights")),
        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            categorical_columns,
            scale_numeric
        ))
    ])


# CX2 = P4 + TotalGuests

def build_CX2(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = numerical_columns.copy()
    selected_numerical_columns.append("TotalGuests")

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("TotalGuests")),
        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            categorical_columns,
            scale_numeric
        ))
    ])


# CX3 = P4 + IsFamily

def build_CX3(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = numerical_columns.copy()
    selected_numerical_columns.append("IsFamily")

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("IsFamily")),
        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            categorical_columns,
            scale_numeric
        ))
    ])


# CX4 = P4 + TotalNights
# Removes StaysInWeekendNights and StaysInWeekNights

def build_CX4(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in [
            "StaysInWeekendNights",
            "StaysInWeekNights"
        ]
    ]

    selected_numerical_columns.append("TotalNights")

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("TotalNights")),
        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            categorical_columns,
            scale_numeric
        ))
    ])


# CX5 = P4 + TotalGuests
# Removes Adults, Children, and Babies

def build_CX5(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in ["Adults", "Children", "Babies"]
    ]

    selected_numerical_columns.append("TotalGuests")

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("TotalGuests")),
        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            categorical_columns,
            scale_numeric
        ))
    ])


# CX6 = P4 + IsFamily
# Removes Children and Babies

def build_CX6(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in ["Children", "Babies"]
    ]

    selected_numerical_columns.append("IsFamily")

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("IsFamily")),
        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            categorical_columns,
            scale_numeric
        ))
    ])


# ---------------------------------------------------------
# CX7 - CX12: Additional Feature Engineering
# ---------------------------------------------------------


# CX7 = P4 + PreviousCancellationRate
# Retains PreviousCancellations and PreviousBookingsNotCanceled

def build_CX7(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = numerical_columns.copy()
    selected_numerical_columns.append("PreviousCancellationRate")

    return Pipeline([
        ("feature_engineering",
         SingleFeatureEngineer("PreviousCancellationRate")),

        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            categorical_columns,
            scale_numeric
        ))
    ])


# CX8 = P4 + PreviousCancellationRate
# Removes PreviousCancellations and PreviousBookingsNotCanceled

def build_CX8(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in [
            "PreviousCancellations",
            "PreviousBookingsNotCanceled"
        ]
    ]

    selected_numerical_columns.append("PreviousCancellationRate")

    return Pipeline([
        ("feature_engineering",
         SingleFeatureEngineer("PreviousCancellationRate")),

        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            categorical_columns,
            scale_numeric
        ))
    ])


# CX9 = P4 + LeadTime_SpecialRequests
# Retains LeadTime and TotalOfSpecialRequests

def build_CX9(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = numerical_columns.copy()
    selected_numerical_columns.append("LeadTime_SpecialRequests")

    return Pipeline([
        ("feature_engineering",
         SingleFeatureEngineer("LeadTime_SpecialRequests")),

        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            categorical_columns,
            scale_numeric
        ))
    ])


# CX10 = P4 + LeadTime_SpecialRequests
# Removes LeadTime and TotalOfSpecialRequests

def build_CX10(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in ["LeadTime", "TotalOfSpecialRequests"]
    ]

    selected_numerical_columns.append("LeadTime_SpecialRequests")

    return Pipeline([
        ("feature_engineering",
         SingleFeatureEngineer("LeadTime_SpecialRequests")),

        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            categorical_columns,
            scale_numeric
        ))
    ])


# CX11 = P4 + DepositType_MarketSegment
# Retains DepositType and MarketSegment

def build_CX11(numerical_columns, categorical_columns, scale_numeric=True):

    selected_categorical_columns = categorical_columns.copy()
    selected_categorical_columns.append("DepositType_MarketSegment")

    return Pipeline([
        ("feature_engineering",
         SingleFeatureEngineer("DepositType_MarketSegment")),

        ("preprocessor", build_P4_preprocessor(
            numerical_columns,
            selected_categorical_columns,
            scale_numeric
        ))
    ])


# CX12 = P4 + DepositType_MarketSegment
# Removes DepositType and MarketSegment

def build_CX12(numerical_columns, categorical_columns, scale_numeric=True):

    selected_categorical_columns = [
        col for col in categorical_columns
        if col not in ["DepositType", "MarketSegment"]
    ]

    selected_categorical_columns.append("DepositType_MarketSegment")

    return Pipeline([
        ("feature_engineering",
         SingleFeatureEngineer("DepositType_MarketSegment")),

        ("preprocessor", build_P4_preprocessor(
            numerical_columns,
            selected_categorical_columns,
            scale_numeric
        ))
    ])


# CX13 = P4 + selected features from CX7-CX12
#
# PreviousCancellationRate:
# Removes PreviousCancellations and PreviousBookingsNotCanceled
#
# LeadTime_SpecialRequests:
# Retains LeadTime and TotalOfSpecialRequests
#
# DepositType_MarketSegment:
# Retains DepositType and MarketSegment

def build_CX13(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in [
            "PreviousCancellations",
            "PreviousBookingsNotCanceled"
        ]
    ]

    selected_numerical_columns.extend([
        "PreviousCancellationRate",
        "LeadTime_SpecialRequests"
    ])

    selected_categorical_columns = categorical_columns.copy()
    selected_categorical_columns.append("DepositType_MarketSegment")

    return Pipeline([
        ("feature_engineering", CombinedFeatureEngineer()),

        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            selected_categorical_columns,
            scale_numeric
        ))
    ])


# ---------------------------------------------------------
# P17 - P20: P16 + Additional Feature Engineering
# ---------------------------------------------------------


# P17 = P16 + PreviousCancellationRate
# Removes PreviousCancellations and PreviousBookingsNotCanceled

def build_P17(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in [
            "StaysInWeekendNights",
            "StaysInWeekNights",
            "Adults",
            "Children",
            "Babies",
            "PreviousCancellations",
            "PreviousBookingsNotCanceled"
        ]
    ]

    selected_numerical_columns.extend([
        "TotalNights",
        "TotalGuests",
        "IsFamily",
        "PreviousCancellationRate"
    ])

    return Pipeline([
        ("feature_engineering", FeatureEngineer()),

        ("previous_cancellation_rate",
         SingleFeatureEngineer("PreviousCancellationRate")),

        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            categorical_columns,
            scale_numeric
        ))
    ])


# P18 = P16 + LeadTime_SpecialRequests
# Retains LeadTime and TotalOfSpecialRequests

def build_P18(numerical_columns, categorical_columns, scale_numeric=True):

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

    selected_numerical_columns.extend([
        "TotalNights",
        "TotalGuests",
        "IsFamily",
        "LeadTime_SpecialRequests"
    ])

    return Pipeline([
        ("feature_engineering", FeatureEngineer()),

        ("lead_time_special_requests",
         SingleFeatureEngineer("LeadTime_SpecialRequests")),

        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            categorical_columns,
            scale_numeric
        ))
    ])


# P19 = P16 + DepositType_MarketSegment
# Retains DepositType and MarketSegment

def build_P19(numerical_columns, categorical_columns, scale_numeric=True):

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

    selected_numerical_columns.extend([
        "TotalNights",
        "TotalGuests",
        "IsFamily"
    ])

    selected_categorical_columns = categorical_columns.copy()
    selected_categorical_columns.append("DepositType_MarketSegment")

    return Pipeline([
        ("feature_engineering", FeatureEngineer()),

        ("deposit_type_market_segment",
         SingleFeatureEngineer("DepositType_MarketSegment")),

        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            selected_categorical_columns,
            scale_numeric
        ))
    ])


# P20 = P16 + PreviousCancellationRate
#             + LeadTime_SpecialRequests
#             + DepositType_MarketSegment

def build_P20(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in [
            "StaysInWeekendNights",
            "StaysInWeekNights",
            "Adults",
            "Children",
            "Babies",
            "PreviousCancellations",
            "PreviousBookingsNotCanceled"
        ]
    ]

    selected_numerical_columns.extend([
        "TotalNights",
        "TotalGuests",
        "IsFamily",
        "PreviousCancellationRate",
        "LeadTime_SpecialRequests"
    ])

    selected_categorical_columns = categorical_columns.copy()
    selected_categorical_columns.append("DepositType_MarketSegment")

    return Pipeline([
        ("feature_engineering", FeatureEngineer()),

        ("additional_feature_engineering", CombinedFeatureEngineer()),

        ("preprocessor", build_P4_preprocessor(
            selected_numerical_columns,
            selected_categorical_columns,
            scale_numeric
        ))
    ])

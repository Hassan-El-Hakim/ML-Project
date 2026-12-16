import numpy as np
import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from preprocessing import LOG_COLUMNS
from preproccesing_mixed import LogTransformer, FeatureEngineer, build_P14
from preprocessing import build_P5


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
# to comnine new features togther used in CX_13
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
# CX Preprocessor Builder
# ---------------------------------------------------------


# CX_1 = P5 (log transformation) + TotalNights only
def build_CX1(numerical_columns, categorical_columns, scale_numeric=True):

    numerical_columns = numerical_columns.copy()
    numerical_columns.append("TotalNights")

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("TotalNights")),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, numerical_columns),
                ("cat", categorical_pipeline, categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])


# CX_2 = P5 (log transformation) + TotalGuests only
def build_CX2(numerical_columns, categorical_columns, scale_numeric=True):

    numerical_columns = numerical_columns.copy()
    numerical_columns.append("TotalGuests")

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("TotalGuests")),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, numerical_columns),
                ("cat", categorical_pipeline, categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])


# CX_3 = P5 (log transformation) + IsFamily only
def build_CX3(numerical_columns, categorical_columns, scale_numeric=True):

    numerical_columns = numerical_columns.copy()
    numerical_columns.append("IsFamily")

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("IsFamily")),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, numerical_columns),
                ("cat", categorical_pipeline, categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])


# CX_4 = P5 (log transformation) + TotalNights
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

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("TotalNights")),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, selected_numerical_columns),
                ("cat", categorical_pipeline, categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])


# CX_5 = P5 (log transformation) + TotalGuests
# Removes Adults, Children, and Babies

def build_CX5(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in ["Adults", "Children", "Babies"]
    ]

    selected_numerical_columns.append("TotalGuests")

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("TotalGuests")),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, selected_numerical_columns),
                ("cat", categorical_pipeline, categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])


# CX_6 = P5 (log transformation) + IsFamily
# Removes Children and Babies

def build_CX6(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in ["Children", "Babies"]
    ]

    selected_numerical_columns.append("IsFamily")

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("IsFamily")),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, selected_numerical_columns),
                ("cat", categorical_pipeline, categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])



# ---------------------------------------------------------
# CX7 - CX12: Additional Feature Engineering
# ---------------------------------------------------------

# CX7 = P5 + PreviousCancellationRate
# Retains PreviousCancellations and PreviousBookingsNotCanceled

def build_CX7(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = numerical_columns.copy()
    selected_numerical_columns.append("PreviousCancellationRate")

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("PreviousCancellationRate")),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, selected_numerical_columns),
                ("cat", categorical_pipeline, categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])


# CX8 = P5 + PreviousCancellationRate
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

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("PreviousCancellationRate")),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, selected_numerical_columns),
                ("cat", categorical_pipeline, categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])


# CX9 = P5 + LeadTime_SpecialRequests
# Retains LeadTime and TotalOfSpecialRequests

def build_CX9(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = numerical_columns.copy()
    selected_numerical_columns.append("LeadTime_SpecialRequests")

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("LeadTime_SpecialRequests")),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, selected_numerical_columns),
                ("cat", categorical_pipeline, categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])


# CX10 = P5 + LeadTime_SpecialRequests
# Removes LeadTime and TotalOfSpecialRequests

def build_CX10(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in ["LeadTime", "TotalOfSpecialRequests"]
    ]

    selected_numerical_columns.append("LeadTime_SpecialRequests")

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("LeadTime_SpecialRequests")),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, selected_numerical_columns),
                ("cat", categorical_pipeline, categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])


# CX11 = P5 + DepositType_MarketSegment
# Retains DepositType and MarketSegment

def build_CX11(numerical_columns, categorical_columns, scale_numeric=True):

    selected_categorical_columns = categorical_columns.copy()
    selected_categorical_columns.append("DepositType_MarketSegment")

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("DepositType_MarketSegment")),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, numerical_columns),
                ("cat", categorical_pipeline, selected_categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])


# CX12 = P5 + DepositType_MarketSegment
# Removes DepositType and MarketSegment

def build_CX12(numerical_columns, categorical_columns, scale_numeric=True):

    selected_categorical_columns = [
        col for col in categorical_columns
        if col not in ["DepositType", "MarketSegment"]
    ]

    selected_categorical_columns.append("DepositType_MarketSegment")

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", SingleFeatureEngineer("DepositType_MarketSegment")),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, numerical_columns),
                ("cat", categorical_pipeline, selected_categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])



# CX13 = P5 + best selected features from CX7-CX12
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

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", CombinedFeatureEngineer()),
        ("log_transform", LogTransformer(LOG_COLUMNS)),
        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, selected_numerical_columns),
                ("cat", categorical_pipeline, selected_categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])


# P17 = P14 + PreviousCancellationRate
# Removes PreviousCancellations and PreviousBookingsNotCanceled

def build_P17(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in [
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

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", FeatureEngineer()),

        ("previous_cancellation_rate",
         SingleFeatureEngineer("PreviousCancellationRate")),

        ("log_transform", LogTransformer(LOG_COLUMNS)),

        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, selected_numerical_columns),
                ("cat", categorical_pipeline, categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])




# P18 = P14 + LeadTime_SpecialRequests
# Retains LeadTime and TotalOfSpecialRequests

def build_P18(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = numerical_columns.copy()

    selected_numerical_columns.extend([
        "TotalNights",
        "TotalGuests",
        "IsFamily",
        "LeadTime_SpecialRequests"
    ])

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", FeatureEngineer()),

        ("lead_time_special_requests",
         SingleFeatureEngineer("LeadTime_SpecialRequests")),

        ("log_transform", LogTransformer(LOG_COLUMNS)),

        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, selected_numerical_columns),
                ("cat", categorical_pipeline, categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])



# P19 = P14 + DepositType_MarketSegment
# Retains DepositType and MarketSegment

def build_P19(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = numerical_columns.copy()

    selected_numerical_columns.extend([
        "TotalNights",
        "TotalGuests",
        "IsFamily"
    ])

    selected_categorical_columns = categorical_columns.copy()
    selected_categorical_columns.append("DepositType_MarketSegment")

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", FeatureEngineer()),

        ("deposit_type_market_segment",
         SingleFeatureEngineer("DepositType_MarketSegment")),

        ("log_transform", LogTransformer(LOG_COLUMNS)),

        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, selected_numerical_columns),
                ("cat", categorical_pipeline, selected_categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])



# P20 = P14 + PreviousCancellationRate
#             + LeadTime_SpecialRequests
#             + DepositType_MarketSegment

def build_P20(numerical_columns, categorical_columns, scale_numeric=True):

    selected_numerical_columns = [
        col for col in numerical_columns
        if col not in [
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

    numerical_pipeline_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_pipeline_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_pipeline_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Unknown")),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
    ])

    return Pipeline([
        ("feature_engineering", FeatureEngineer()),

        ("additional_feature_engineering", CombinedFeatureEngineer()),

        ("log_transform", LogTransformer(LOG_COLUMNS)),

        ("preprocessor", ColumnTransformer(
            transformers=[
                ("num", numerical_pipeline, selected_numerical_columns),
                ("cat", categorical_pipeline, selected_categorical_columns)
            ],
            sparse_threshold=0
        ))
    ])
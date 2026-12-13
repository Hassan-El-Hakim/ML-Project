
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

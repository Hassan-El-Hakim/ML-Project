import pandas as pd
import numpy as np


def load_and_prepare_data(path="./H2.csv"):
    df = pd.read_csv(path)
    data = df.copy()

    print("Original dataset shape:", data.shape)

    # Clean categorical values before splitting features and target.
    categorical_columns = data.select_dtypes(include=["object"]).columns

    for col in categorical_columns:
        data[col] = data[col].str.strip()

    data = data.replace(
        ["NULL", "null", "", " ", "nan", "NAN", "NA", "na"],
        np.nan
    )

    # Remove invalid bookings BEFORE creating X and y.
    invalid_rows = (data["Babies"] > 0) & (data["Adults"] == 0)

    print("Invalid bookings removed:", invalid_rows.sum())

    data = data.loc[~invalid_rows].copy()

    # Separate target and features after removing invalid rows.
    y = data["IsCanceled"].copy()
    X = data.drop(columns=["IsCanceled"]).copy()

    print("Dataset shape after removing invalid bookings:", data.shape)
    print("Features shape:", X.shape)
    print("Target shape:", y.shape)

    columns_to_drop = [
        "Company",
        "ReservationStatus",
        "ReservationStatusDate"
    ]

    X = X.drop(columns=columns_to_drop)

    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    print("\nNumerical columns:", numerical_columns)
    print("Numerical columns count:", len(numerical_columns))

    print("\nCategorical columns:", categorical_columns)
    print("Categorical columns count:", len(categorical_columns))

    from sklearn.model_selection import StratifiedGroupKFold

    # Group identical feature rows together.
    groups = pd.util.hash_pandas_object(
        X,
        index=False
    )

    # Split the dataset while keeping identical rows together.
    splitter = StratifiedGroupKFold(
        n_splits=5,
        shuffle=True,
        random_state=233
    )

    train_idx, test_idx = next(
        splitter.split(X, y, groups)
    )

    X_train = X.iloc[train_idx].copy()
    X_test = X.iloc[test_idx].copy()

    y_train = y.iloc[train_idx].copy()
    y_test = y.iloc[test_idx].copy()

    # Check that no duplicate feature rows exist in both training and testing sets.
    train_groups = set(groups.iloc[train_idx])
    test_groups = set(groups.iloc[test_idx])

    print(
        "\nDuplicate groups appearing in both sets:",
        len(train_groups.intersection(test_groups))
    )

    print("\nTraining set shape:", X_train.shape)
    print("Testing set shape:", X_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True))

    print("\nTesting target distribution:")
    print(y_test.value_counts(normalize=True))

    return (
        X_train,
        X_test,
        y_train,
        y_test,
        numerical_columns,
        categorical_columns
    )




from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import KNNImputer
from sklearn.preprocessing import FunctionTransformer
from sklearn.base import BaseEstimator, TransformerMixin


#Helper Functions###############################################
class OutlierClipper(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)

        self.lower_bounds_ = np.nanpercentile(X, 25, axis=0)
        self.upper_bounds_ = np.nanpercentile(X, 75, axis=0)

        iqr = self.upper_bounds_ - self.lower_bounds_

        self.lower_bounds_ = self.lower_bounds_ - 1.5 * iqr
        self.upper_bounds_ = self.upper_bounds_ + 1.5 * iqr

        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float)

        return np.clip(
            X,
            self.lower_bounds_,
            self.upper_bounds_
        )


class BookingFeatureEngineer(BaseEstimator, TransformerMixin):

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


class SelectedLogTransformer(BaseEstimator, TransformerMixin):

    def __init__(self, columns):
        self.columns = columns

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float) ########### el satryn dol lw et4alo el p5 bydrb 
        self.n_features_in_ = X.shape[1]######### (walahi ma fahm leh l7d dlwaty 7ta el Ai me4 fahm ta2ryban)
        return self

    def transform(self, X):
        X = np.asarray(X, dtype=float).copy()

        X[:, self.columns] = np.log1p(X[:, self.columns])

        return X

########################################################################



# P1 preprocessing building
def build_P1(numerical_columns, categorical_columns, scale_numeric=False): # scale numeric columns or not

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_steps)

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

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ], sparse_threshold=0)

    return preprocessor


# P2 preprocessing building (baseline, numerical imputation:Mean)
def build_P2(numerical_columns, categorical_columns, scale_numeric=False):

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="mean"))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_steps)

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

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ], sparse_threshold=0)

    return preprocessor



# P3 preprocessing building (baseline, numerical imputation:Mode)
def build_P3(numerical_columns, categorical_columns, scale_numeric=False):

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="most_frequent"))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ], sparse_threshold=0)

    return preprocessor



# P4 preprocessing building (baseline, numerical imputation:KNN)
def build_P4(numerical_columns, categorical_columns, scale_numeric=False):

    numerical_steps = [
        ("scaler_before_knn", StandardScaler()),
        ("imputer", KNNImputer(n_neighbors=5))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler_after_knn", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_steps)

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

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ], sparse_threshold=0)

    return preprocessor





LOG_COLUMNS = [
    "Babies",
    "ADR",
    "PreviousBookingsNotCanceled",
    "PreviousCancellations",
    "DaysInWaitingList",
    "BookingChanges",
    "RequiredCarParkingSpaces",
    "Children",
    "StaysInWeekNights",
    "TotalOfSpecialRequests",
    "LeadTime",
    "StaysInWeekendNights"
]
# P5 preprocessing building (log transformation)
def build_P5(numerical_columns, categorical_columns, scale_numeric=False):

    log_columns = [
        col for col in LOG_COLUMNS
        if col in numerical_columns
    ]

    log_indices = [
        numerical_columns.index(col)
        for col in log_columns
    ]

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("log_transform", SelectedLogTransformer(log_indices))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_steps)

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

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ], sparse_threshold=0)

    return preprocessor


# P6 preprocessing building (Outlier Treatment)
def build_P6(numerical_columns, categorical_columns, scale_numeric=False):

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median")),
        ("outlier_clipping", OutlierClipper())
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_steps)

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

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ], sparse_threshold=0)

    return preprocessor



# P7 preprocessing building (Feature Engineering)
def build_P7(numerical_columns, categorical_columns, scale_numeric=False):

    engineered_columns = [
        "TotalNights",
        "TotalGuests",
        "IsFamily"
    ]

    updated_numerical_columns = (
        numerical_columns + engineered_columns
    )

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(
            ("scaler", StandardScaler())
        )

    numerical_pipeline = Pipeline(numerical_steps)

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

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, updated_numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ], sparse_threshold=0)

    complete_preprocessor = Pipeline([
        ("feature_engineering", BookingFeatureEngineer()),
        ("preprocessing", preprocessor)
    ])

    return complete_preprocessor





class OutlierReplacer(BaseEstimator, TransformerMixin):

    def __init__(self, columns, strategy="mean"):
        self.columns = columns
        self.strategy = strategy

    def fit(self, X, y=None):
        self.bounds_ = {}
        self.replacements_ = {}
        self.integer_columns_ = {}

        for col in self.columns:

            Q1 = X[col].quantile(0.25)
            Q3 = X[col].quantile(0.75)

            IQR = Q3 - Q1

            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR

            self.bounds_[col] = (lower, upper)

            # Get values that are not outliers
            normal_values = X.loc[
                (X[col] >= lower) & (X[col] <= upper),
                col
            ].dropna()

            if len(normal_values) == 0:
                normal_values = X[col].dropna()

            # Calculate replacement value
            if self.strategy == "mean":
                replacement = normal_values.mean()

            elif self.strategy == "median":
                replacement = normal_values.median()

            else:
                raise ValueError(
                    "Strategy must be 'mean' or 'median'"
                )

            # Remember whether the original column is integer
            self.integer_columns_[col] = (
                pd.api.types.is_integer_dtype(X[col])
            )

            # Round replacement for integer-valued features
            if self.integer_columns_[col]:
                replacement = round(replacement)

            self.replacements_[col] = replacement

        return self

    def transform(self, X):
        X = X.copy()

        for col in self.columns:

            lower, upper = self.bounds_[col]

            outliers = (
                (X[col] < lower) |
                (X[col] > upper)
            )

            X.loc[outliers, col] = self.replacements_[col]

        return X




OUTLIER_COLUMNS = [
    "ADR",
    "LeadTime",
    "StaysInWeekNights",
    "StaysInWeekendNights",
    "TotalOfSpecialRequests"
]

# P8(Replace outliers with mean)

def build_P8(numerical_columns, categorical_columns, scale_numeric=False):

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(numerical_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ], sparse_threshold=0)

    return Pipeline([
        ("outlier_replacement", OutlierReplacer(
            columns=OUTLIER_COLUMNS,
            strategy="mean"
        )),
        ("preprocessing", preprocessor)
    ])


# P9 (Replace outliers with median)

def build_P9(numerical_columns, categorical_columns, scale_numeric=False):

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(numerical_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ],)

    preprocessor = ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ], sparse_threshold=0)

    return Pipeline([
        ("outlier_replacement", OutlierReplacer(
            columns=OUTLIER_COLUMNS,
            strategy="median"
        )),
        ("preprocessing", preprocessor)
    ])





# P10 (Median numerical imputation + mode categorical imputation)
def build_P10(numerical_columns, categorical_columns, scale_numeric=False):

    numerical_steps = [
        ("imputer", SimpleImputer(strategy="median"))
    ]

    if scale_numeric:
        numerical_steps.append(("scaler", StandardScaler()))

    numerical_pipeline = Pipeline(numerical_steps)

    categorical_pipeline = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False
        ))
    ])

    return ColumnTransformer([
        ("numerical", numerical_pipeline, numerical_columns),
        ("categorical", categorical_pipeline, categorical_columns)
    ], sparse_threshold=0)


from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis

# to use diffrent comination one time with no reduction and one PCA and one LDA in each model 
def build_reducer(method="none", params=None):

    if params is None:
        params = {}

    if method == "none":
        return "passthrough"

    elif method == "pca":
        return PCA(**params)

    elif method == "lda":
        return LinearDiscriminantAnalysis(**params)

    else:
        raise ValueError(
            "Method must be 'none', 'pca', or 'lda'"
        )


def build_classification_pipeline(preprocessor, classifier, reduction="none",reduction_params=None):

    model_pipeline = Pipeline([
        ("preprocessing", clone(preprocessor)),
        ("reduction", build_reducer(
            method=reduction,
            params=reduction_params
        )),
        ("classifier", clone(classifier))
    ])

    return model_pipeline


load_and_prepare_data()
"""Configurable hotel ADR regression data preparation.

Import prepare_data to generate training, validation and test datasets.
"""

from functools import lru_cache

import pandas as pd
from pathlib import Path
import numpy as np
from sklearn.model_selection import (
    train_test_split,
    GroupShuffleSplit,
    GroupKFold
)
from sklearn.preprocessing import (
    OneHotEncoder,
    OrdinalEncoder,
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    MaxAbsScaler,
    KBinsDiscretizer
)

# ==========================================
# 1. Dataset path
# ==========================================

DATA_PATH = (
    Path(__file__).resolve().parent.parent
    / "data"
    / "H2.csv"
)


# ==========================================
# 2. Feature types
# ==========================================

NUMERICAL_FEATURES = [
    "LeadTime",
    "ArrivalDateYear",
    "ArrivalDateWeekNumber",
    "ArrivalDateDayOfMonth",
    "StaysInWeekendNights",
    "StaysInWeekNights",
    "Adults",
    "Children",
    "Babies",
    "PreviousCancellations",
    "PreviousBookingsNotCanceled",
    "BookingChanges",
    "DaysInWaitingList",
    "ADR",
    "RequiredCarParkingSpaces",
    "TotalOfSpecialRequests"
]

CATEGORICAL_FEATURES = [
    "ArrivalDateMonth",
    "Meal",
    "Country",
    "MarketSegment",
    "DistributionChannel",
    "ReservedRoomType",
    "AssignedRoomType",
    "DepositType",
    "Agent",
    "Company",
    "CustomerType",
    "ReservationStatus"
]

BINARY_FEATURES = [
    "IsCanceled",
    "IsRepeatedGuest"
]

DATE_FEATURES = [
    "ReservationStatusDate"
]


# ============================================================================
# PUBLIC API — Main preparation entry point
# ============================================================================


def prepare_data(
    # Dataset source
    data_path=DATA_PATH,                    # Path to the raw H2.csv file; defaults to the project data directory.

    # 01. Dataset splitting
    split_strategy="grouped",               # grouped: keep identical records together; random; chronological (booking date); stratified (ADR bins).
    train_size=0.70,                        # Fraction allocated to training (approximate for grouped splits).
    validation_size=0.15,                   # Fraction allocated to validation; used to select configurations.
    test_size=0.15,                         # Fraction reserved for final testing; the three fractions must sum to 1.
    random_state=42,                        # Seed for reproducible random splits and target encoding folds.
    stratify_bins=10,                       # Number of ADR quantile bins, used only for stratified splitting.

    # 02. Duplicate handling
    duplicate_strategy="keep",              # keep: all rows; drop: unique rows; weighted: unique rows with frequency weights.

    # 03. Invalid booking filters
    remove_zero_guests=True,                # True removes bookings with Adults + Children + Babies equal to zero.
    remove_zero_nights=False,               # True removes bookings with zero weekday plus weekend nights.

    # 04. Outlier handling
    outlier_strategy="keep",                # keep, iqr, percentile, zscore, clip, or manual; removal affects training only.
    outlier_columns=("ADR",),               # Numerical columns to inspect; ADR is allowed for removal, not clipping.
    iqr_multiplier=1.5,                     # IQR fence multiplier; 1.5 is the conventional default for IQR removal.
    percentile_limits=(0.01, 0.99),         # Lower and upper quantiles in [0, 1], used for percentile removal or clipping.
    zscore_threshold=3,                     # Number of standard deviations from the mean allowed for zscore removal.
    manual_limits=None,                     # Dict of column: (lower, upper); None per bound means no limit; used with manual.

    # 05. Feature engineering
    date_strategy="cyclical",               # original: four raw columns; combined: days since 2015-01-01; cyclical: month/week sin/cos + year/day; both: combined date + sin/cos.
    guest_strategy="separate",              # separate: Adults and Children; combined: TotalGuests = Adults + Children.
    history_strategy="repeated_only",       # repeated_only: IsRepeatedGuest; with_history: also retain PreviousBookingsNotCanceled.
    stay_strategy="separate",               # separate: weekday and weekend nights; combined: TotalNights.
    keep_company=False,                     # True includes Company; False drops it.
    keep_distribution_channel=True,         # True includes DistributionChannel; False drops it.
    deposit_strategy="categorical",         # categorical: original type; binary: IsNonRefundable; drop: exclude.
    waiting_list_strategy="drop",           # numerical: days; binary: WasOnWaitingList; drop: exclude.
    parking_strategy="binary",              # numerical: number of spaces; binary: RequiresParking; drop: exclude.
    special_requests_strategy="numerical",  # numerical: request count; binary: HasSpecialRequests; drop: exclude.

    # 06. Rare-category grouping
    country_grouping="top_n",               # Country grouping rule: top_n, min_count, or min_frequency.
    country_threshold=9,                    # Country threshold: top N categories, minimum weighted count, or minimum relative frequency.
    agent_grouping="top_n",                 # Agent grouping rule: top_n, min_count, or min_frequency.
    agent_threshold=9,                      # Agent threshold interpreted using agent_grouping (N, count, or proportion).
    company_grouping="top_n",               # Company grouping rule: top_n, min_count, or min_frequency; only if Company is retained.
    company_threshold=9,                    # Company threshold interpreted using company_grouping; NoCompany is protected.
    max_categories=10,                      # Maximum retained category count including Other and protected categories.

    # 07. Categorical encoding
    default_encoding="onehot",              # Default method: onehot, ordinal, frequency, count, target, or native (unencoded strings).
    encoding_options=None,                  # Optional dict of feature name: encoding method, overriding default_encoding.

    # 08. Numerical transformations
    lead_time_strategy="original",          # original: unchanged; log: log1p; binning: quantile-based ordinal bins.
    lead_time_bins=5,                       # Number of quantile bins when lead_time_strategy is binning.
    previous_bookings_strategy="original",  # original: count; binary: HasPreviousBookings; only if history is retained.

    # 09. Numerical scaling
    scaling_strategy="standard",            # none, standard (z-score), minmax, robust (median/IQR), or maxabs.

    # 9. Target transformation
    target_transform="none",                # none: original ADR; log: log1p for training, expm1 for predictions.

    # 10. Target encoding controls (used only when an encoding method is target)
    target_cv=5,                            # Number of grouped out-of-fold splits requested for target encoding (at least 2).
    target_smoothing=10.0,                  # Non-negative prior strength for target encoding; larger values shrink category means toward global ADR.

    # 11. Performance / caching
    use_cache=True,                         # True reuses the cached raw dataset split for identical split settings and unchanged file metadata.
):

    # ======================================
    # 1. Load and split dataset
    # ======================================

    path = Path(data_path).resolve()
    split_args = (split_strategy, train_size, validation_size, test_size, random_state, stratify_bins)
    if use_cache:
        stat = path.stat()
        train, validation, test = (frame.copy(deep=True) for frame in _cached_split(str(path), stat.st_mtime_ns, stat.st_size, *split_args))
    else:
        train, validation, test = split_data(load_data(path), *split_args)

    original_shapes = {
        "train": train.shape,
        "validation": validation.shape,
        "test": test.shape
    }

    # ======================================
    # 2. Handle training duplicates
    # ======================================

    train, weights = handle_duplicates(
        train,
        duplicate_strategy=duplicate_strategy
    )

    # ======================================
    # 3. Remove invalid training records
    # ======================================

    train, weights = remove_invalid_records(
        train,
        weights,
        remove_zero_guests=remove_zero_guests,
        remove_zero_nights=remove_zero_nights
    )

    # ======================================
    # 4. Handle training outliers
    # ======================================

    clipping_bounds = {}
    if outlier_strategy == "clip":
        clipping_bounds = fit_clipping_bounds(train, weights, outlier_columns, percentile_limits)
        train, validation, test = (apply_clipping_bounds(frame, clipping_bounds) for frame in (train, validation, test))
    else:
        train, weights = handle_outliers(
            train,
            weights,
            outlier_strategy=outlier_strategy,
            outlier_columns=outlier_columns,
            iqr_multiplier=iqr_multiplier,
            percentile_limits=percentile_limits,
            zscore_threshold=zscore_threshold,
            manual_limits=manual_limits
        )

    if train.empty:
        raise ValueError("No training records remain.")

    # ======================================
    # 5. Feature engineering
    # ======================================

    feature_config = {
        "date_strategy": date_strategy,
        "guest_strategy": guest_strategy,
        "history_strategy": history_strategy,
        "stay_strategy": stay_strategy,
        "keep_company": keep_company,
        "keep_distribution_channel": keep_distribution_channel,
        "deposit_strategy": deposit_strategy,
        "waiting_list_strategy": waiting_list_strategy,
        "parking_strategy": parking_strategy,
        "special_requests_strategy": special_requests_strategy
    }

    train = engineer_features(train, **feature_config)

    validation = engineer_features(
        validation,
        **feature_config
    )

    test = engineer_features(test, **feature_config)

    # ======================================
    # 6. Rare-category grouping
    # ======================================

    grouping_rules = fit_category_grouping(
        train,
        sample_weights=weights,
        country_grouping=country_grouping,
        country_threshold=country_threshold,
        agent_grouping=agent_grouping,
        agent_threshold=agent_threshold,
        company_grouping=company_grouping,
        company_threshold=company_threshold,
        max_categories=max_categories
    )

    train = apply_category_grouping(
        train,
        grouping_rules
    )

    validation = apply_category_grouping(
        validation,
        grouping_rules
    )

    test = apply_category_grouping(
        test,
        grouping_rules
    )

    # ======================================
    # 7. Categorical encoding
    # ======================================

    train, validation, test, encoders = (
        encode_categorical_features(
            train,
            validation,
            test,
            default_encoding=default_encoding,
            encoding_options=encoding_options,
            sample_weights=weights,
            random_state=random_state,
            target_cv=target_cv,
            target_smoothing=target_smoothing
        )
    )

    # ======================================
    # 8. Numerical transformations
    # ======================================

    train, validation, test, transformers = (
        transform_numerical_features(
            train,
            validation,
            test,
            lead_time_strategy=lead_time_strategy,
            lead_time_bins=lead_time_bins,
            previous_bookings_strategy=previous_bookings_strategy,
            sample_weights=weights
        )
    )

    # ======================================
    # 10. Numerical scaling
    # ======================================

    train, validation, test, scaler, scaled_columns = (
        scale_numerical_features(
            train,
            validation,
            test,
            scaling_strategy=scaling_strategy,
            encoders=encoders,
            sample_weights=weights
        )
    )

    # ======================================
    # 11. Separate features and targets
    # ======================================

    X_train = train.drop(columns=["ADR"])
    X_validation = validation.drop(columns=["ADR"])
    X_test = test.drop(columns=["ADR"])

    y_train_original = train["ADR"].to_numpy()
    y_validation = validation["ADR"].to_numpy()
    y_test = test["ADR"].to_numpy()

    # ======================================
    # 12. Transform training target
    # ======================================

    y_train = transform_target(
        y_train_original,
        target_transform=target_transform
    )

    # ======================================
    # 12. Final validation
    # ======================================

    assert X_train.columns.equals(X_validation.columns)
    assert X_train.columns.equals(X_test.columns)

    assert len(X_train) == len(y_train) == len(weights)
    assert len(X_validation) == len(y_validation)
    assert len(X_test) == len(y_test)

    assert X_train.isna().sum().sum() == 0
    assert X_validation.isna().sum().sum() == 0
    assert X_test.isna().sum().sum() == 0

    assert np.isfinite(y_train).all()

    # ======================================
    # 13. Return prepared data and metadata
    # ======================================

    return {

        # Prepared datasets
        "X_train": X_train,
        "X_validation": X_validation,
        "X_test": X_test,

        # Targets
        "y_train": y_train,
        "y_train_original": y_train_original,
        "y_validation": y_validation,
        "y_test": y_test,

        # Sample weights
        "sample_weights": weights,

        # Fitted preprocessing objects
        "clipping_bounds": clipping_bounds,
        "grouping_rules": grouping_rules,
        "encoders": encoders,
        "transformers": transformers,
        "scaler": scaler,
        "scaled_columns": scaled_columns,

        # Transformation information
        "target_transform": target_transform,
        "feature_config": feature_config,
        "lead_time_strategy": lead_time_strategy,
        "previous_bookings_strategy": previous_bookings_strategy,

        # Dataset information
        "feature_names": X_train.columns.tolist(),
        "original_shapes": original_shapes,

        "prepared_shapes": {
            "train": X_train.shape,
            "validation": X_validation.shape,
            "test": X_test.shape
        }
    }


# ============================================================================
# 01. Loading and cleaning
# ============================================================================


def load_data(
    data_path=DATA_PATH,  # Path to the raw H2.csv file; defaults to the project data directory.
):
    # Load all values as strings
    df = pd.read_csv(
        data_path,
        dtype=str,
        keep_default_na=False,
        na_filter=False
    )

    return clean_data(df)


def clean_data(
    df,  # DataFrame containing the records for this preprocessing step.
):
    """Clean raw records; ADR and unused columns may be absent at inference."""
    df = df.copy()
    df = df.astype(str)
    # Trim column names
    df.columns = df.columns.str.strip()

    # Trim all cells
    for column in df.columns:
        df[column] = df[column].str.strip()

    # --------------------------------------
    # Handle missing values
    # --------------------------------------

    if "Children" in df:
        df["Children"] = df["Children"].replace("NA", "0")

    if "Country" in df:
        df["Country"] = df["Country"].replace("NULL", "Other")

    if "Agent" in df:
        df["Agent"] = df["Agent"].replace("NULL", "Other")

    if "Company" in df:
        df["Company"] = df["Company"].replace("NULL", "NoCompany")

    # MarketSegment and DistributionChannel:
    # Keep "Undefined" unchanged.

    # --------------------------------------
    # Standardize country codes
    # --------------------------------------

    if "Country" in df:
        df["Country"] = df["Country"].replace("CN", "CHN")

    # --------------------------------------
    # Convert numerical features
    # --------------------------------------

    for column in NUMERICAL_FEATURES:
        if column not in df:
            continue

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        )

        if column != "ADR":
            df[column] = df[column].astype(int)

    if "ADR" in df:
        df["ADR"] = df["ADR"].astype(float)

    # --------------------------------------
    # Convert binary features
    # --------------------------------------

    for column in BINARY_FEATURES:
        if column not in df:
            continue

        df[column] = pd.to_numeric(
            df[column],
            errors="raise"
        ).astype(int)

    # --------------------------------------
    # Convert categorical features
    # --------------------------------------

    for column in CATEGORICAL_FEATURES:
        if column not in df:
            continue
        df[column] = df[column].astype("category")

    # --------------------------------------
    # Convert date features
    # --------------------------------------

    for column in DATE_FEATURES:
        if column not in df:
            continue

        df[column] = pd.to_datetime(
            df[column],
            format="%Y-%m-%d",
            errors="raise"
        )

    return df


# ============================================================================
# 02. Dataset splitting and split cache
# ============================================================================


def split_data(
    df,                        # DataFrame containing the records for this preprocessing step.
    split_strategy="grouped",  # grouped: keep identical records together; random; chronological (booking date); stratified (ADR bins).
    train_size=0.70,           # Fraction allocated to training (approximate for grouped splits).
    validation_size=0.15,      # Fraction allocated to validation; used to select configurations.
    test_size=0.15,            # Fraction reserved for final testing; the three fractions must sum to 1.
    random_state=233,           # Seed for reproducible random splits and target encoding folds.
    stratify_bins=10,          # Number of ADR quantile bins, used only for stratified splitting.
):

    df = df.copy()

    # Validate proportions
    if not np.isclose(
        train_size + validation_size + test_size, 1.0
    ):
        raise ValueError("Split sizes must sum to 1.")

    if min(train_size, validation_size, test_size) <= 0:
        raise ValueError("All split sizes must be positive.")

    remaining_size = validation_size + test_size

    relative_test_size = test_size / remaining_size

    # --------------------------------------
    # Random splitting
    # --------------------------------------

    if split_strategy == "random":

        train, remaining = train_test_split(
            df,
            test_size=remaining_size,
            random_state=random_state
        )

        validation, test = train_test_split(
            remaining,
            test_size=relative_test_size,
            random_state=random_state
        )

    # --------------------------------------
    # Grouped splitting
    # --------------------------------------

    elif split_strategy == "grouped":

        # Identical records receive the same group ID
        groups = pd.util.hash_pandas_object(
            df,
            index=False
        )

        first_split = GroupShuffleSplit(
            n_splits=1,
            test_size=remaining_size,
            random_state=random_state
        )

        train_indices, remaining_indices = next(
            first_split.split(df, groups=groups)
        )

        train = df.iloc[train_indices]

        remaining = df.iloc[remaining_indices]

        remaining_groups = groups.iloc[remaining_indices]

        second_split = GroupShuffleSplit(
            n_splits=1,
            test_size=relative_test_size,
            random_state=random_state
        )

        validation_indices, test_indices = next(
            second_split.split(
                remaining,
                groups=remaining_groups
            )
        )

        validation = remaining.iloc[validation_indices]

        test = remaining.iloc[test_indices]

    # --------------------------------------
    # Chronological splitting
    # --------------------------------------

    elif split_strategy == "chronological":

        arrival_date = pd.to_datetime(
            df["ArrivalDateYear"].astype(str)
            + "-"
            + df["ArrivalDateMonth"].astype(str)
            + "-"
            + df["ArrivalDateDayOfMonth"].astype(str),
            format="%Y-%B-%d"
        )

        # Calculate the original booking date
        booking_date = arrival_date - pd.to_timedelta(
            df["LeadTime"],
            unit="D"
        )

        df = (
            df.assign(_BookingDate=booking_date)
            .sort_values("_BookingDate", kind="stable")
        )

        train_end = int(len(df) * train_size)

        validation_end = int(
            len(df) * (train_size + validation_size)
        )

        train = df.iloc[:train_end]

        validation = df.iloc[train_end:validation_end]

        test = df.iloc[validation_end:]

        train = train.drop(columns="_BookingDate")
        validation = validation.drop(columns="_BookingDate")
        test = test.drop(columns="_BookingDate")

    # --------------------------------------
    # Stratified splitting
    # --------------------------------------

    elif split_strategy == "stratified":

        # Convert continuous ADR into quantile-based bins
        adr_bins = pd.qcut(
            df["ADR"],
            q=stratify_bins,
            labels=False,
            duplicates="drop"
        )

        train, remaining = train_test_split(
            df,
            test_size=remaining_size,
            random_state=random_state,
            stratify=adr_bins
        )

        remaining_bins = adr_bins.loc[remaining.index]

        validation, test = train_test_split(
            remaining,
            test_size=relative_test_size,
            random_state=random_state,
            stratify=remaining_bins
        )

    else:

        raise ValueError(
            f"Unknown splitting strategy: {split_strategy}"
        )

    return (
        train.reset_index(drop=True),
        validation.reset_index(drop=True),
        test.reset_index(drop=True)
    )


@lru_cache(maxsize=2)
def _cached_split(
    path,             # Resolved dataset path included in the cache key.
    mtime_ns,         # File modification timestamp (nanoseconds); invalidates stale cached splits.
    size,             # Dataset file size in bytes; included in the cache key.
    split_strategy,   # grouped: keep identical records together; random; chronological (booking date); stratified (ADR bins).
    train_size,       # Fraction allocated to training (approximate for grouped splits).
    validation_size,  # Fraction allocated to validation; used to select configurations.
    test_size,        # Fraction reserved for final testing; the three fractions must sum to 1.
    random_state,     # Seed for reproducible random splits and target encoding folds.
    stratify_bins,    # Number of ADR quantile bins, used only for stratified splitting.
):
    return split_data(load_data(path), split_strategy, train_size, validation_size, test_size, random_state, stratify_bins)


def clear_data_cache():
    _cached_split.cache_clear()


# ============================================================================
# 03. Duplicate handling and invalid booking filters
# ============================================================================


def handle_duplicates(
    df,                         # DataFrame containing the records for this preprocessing step.
    duplicate_strategy="keep",  # keep: all rows; drop: unique rows; weighted: unique rows with frequency weights.
):

    df = df.copy()

    if duplicate_strategy == "keep":

        sample_weights = np.ones(len(df))

    elif duplicate_strategy == "drop":

        df = df.drop_duplicates()

        sample_weights = np.ones(len(df))

    elif duplicate_strategy == "weighted":

        # Count occurrences of each identical record
        df = (
            df.groupby(
                list(df.columns),
                observed=True,
                dropna=False,
                sort=False
            )
            .size()
            .reset_index(name="_SampleWeight")
        )

        sample_weights = df.pop("_SampleWeight").to_numpy(
            dtype=float
        )

    else:

        raise ValueError(
            f"Unknown duplicate strategy: {duplicate_strategy}"
        )

    return df.reset_index(drop=True), sample_weights


def remove_invalid_records(
    df,                        # DataFrame containing the records for this preprocessing step.
    sample_weights,            # One frequency weight per row; None means equal weights where supported.
    remove_zero_guests=True,   # True removes bookings with Adults + Children + Babies equal to zero.
    remove_zero_nights=False,  # True removes bookings with zero weekday plus weekend nights.
):

    df = df.copy()
    sample_weights = np.asarray(sample_weights).copy()

    if len(df) != len(sample_weights):
        raise ValueError("Sample weights and rows must match.")

    # Initially keep all records
    mask = np.ones(len(df), dtype=bool)

    # Remove bookings with zero guests
    if remove_zero_guests:

        total_guests = (
            df["Adults"]
            + df["Children"]
            + df["Babies"]
        )

        mask &= total_guests.to_numpy() != 0

    # Remove bookings with zero nights
    if remove_zero_nights:

        total_nights = (
            df["StaysInWeekendNights"]
            + df["StaysInWeekNights"]
        )

        mask &= total_nights.to_numpy() != 0

    # Apply the same filter to records and weights
    df = df.iloc[mask].reset_index(drop=True)
    sample_weights = sample_weights[mask]

    return df, sample_weights


# ============================================================================
# 04. Weighted statistics and outlier treatment
# ============================================================================


def _frequency_weights(
    weights,  # Frequency weights attached to the corresponding rows.
    n,        # Expected number of rows for validating frequency weights.
):
    """Weights represent integer duplicate frequencies, not arbitrary importance."""
    w = np.ones(n, dtype=float) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != (n,) or not np.isfinite(w).all() or np.any(w <= 0) or np.any(w != np.floor(w)):
        raise ValueError("Expected one positive integer frequency per row.")
    return w.astype(np.int64)


def _expanded_rows(
    values,   # Values or rows used for the current weighted operation.
    weights,  # Frequency weights attached to the corresponding rows.
):
    w = _frequency_weights(weights, len(values))
    if np.all(w == 1):
        return values
    return values.iloc[np.repeat(np.arange(len(values)), w)].reset_index(drop=True)


def fit_clipping_bounds(
    df,                              # DataFrame containing the records for this preprocessing step.
    sample_weights,                  # One frequency weight per row; None means equal weights where supported.
    columns,                         # Input feature names whose clipping boundaries will be learned.
    percentile_limits=(0.01, 0.99),  # Lower and upper quantiles in [0, 1], used for percentile removal or clipping.
):
    low, high = percentile_limits
    if not 0 <= low < high <= 1:
        raise ValueError("Invalid percentile limits.")
    bounds = {}
    for column in columns:
        if column == "ADR" or not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError("Clipping requires numerical input features, not ADR.")
        values = _expanded_rows(df[column], sample_weights)
        bounds[column] = (values.quantile(low), values.quantile(high))
    return bounds


def apply_clipping_bounds(
    df,      # DataFrame containing the records for this preprocessing step.
    bounds,  # Mapping of input feature names to fitted (lower, upper) clipping bounds.
):
    df = df.copy()
    for column, (low, high) in bounds.items():
        df[column] = df[column].astype(float).clip(low, high)
    return df


def handle_outliers(
    df,                              # DataFrame containing the records for this preprocessing step.
    sample_weights,                  # One frequency weight per row; None means equal weights where supported.
    outlier_strategy="keep",         # keep, iqr, percentile, zscore, clip, or manual; removal affects training only.
    outlier_columns=("ADR",),        # Numerical columns to inspect; ADR is allowed for removal, not clipping.
    iqr_multiplier=1.5,              # IQR fence multiplier; 1.5 is the conventional default for IQR removal.
    percentile_limits=(0.01, 0.99),  # Lower and upper quantiles in [0, 1], used for percentile removal or clipping.
    zscore_threshold=3,              # Number of standard deviations from the mean allowed for zscore removal.
    manual_limits=None,              # Dict of column: (lower, upper); None per bound means no limit; used with manual.
):

    df = df.copy()
    sample_weights = np.asarray(sample_weights).copy()

    if len(df) != len(sample_weights):
        raise ValueError("Sample weights and rows must match.")

    valid_strategies = [
        "keep",
        "iqr",
        "percentile",
        "zscore",
        "clip",
        "manual"
    ]

    if outlier_strategy not in valid_strategies:
        raise ValueError(
            f"Unknown outlier strategy: {outlier_strategy}"
        )

    if outlier_strategy == "keep":
        return df.reset_index(drop=True), sample_weights

    if iqr_multiplier <= 0:
        raise ValueError("IQR multiplier must be positive.")

    if zscore_threshold <= 0:
        raise ValueError("Z-score threshold must be positive.")

    lower_percentile, upper_percentile = percentile_limits

    if not 0 <= lower_percentile < upper_percentile <= 1:
        raise ValueError("Invalid percentile limits.")

    if outlier_strategy == "manual" and manual_limits is None:
        raise ValueError("Manual limits must be provided.")

    mask = np.ones(len(df), dtype=bool)

    for column in outlier_columns:

        if column not in df.columns:
            raise ValueError(f"Unknown column: {column}")

        if not pd.api.types.is_numeric_dtype(df[column]):
            raise ValueError(f"{column} is not numerical.")

        values = df[column]
        statistics = _expanded_rows(values, sample_weights)

        # ----------------------------------
        # IQR
        # ----------------------------------

        if outlier_strategy == "iqr":

            Q1 = statistics.quantile(0.25)
            Q3 = statistics.quantile(0.75)

            IQR = Q3 - Q1

            # Avoid removing legitimate rare values
            if IQR == 0:
                continue

            lower = Q1 - iqr_multiplier * IQR
            upper = Q3 + iqr_multiplier * IQR

        # ----------------------------------
        # Percentile / Clipping
        # ----------------------------------

        elif outlier_strategy in ["percentile", "clip"]:

            lower = statistics.quantile(lower_percentile)
            upper = statistics.quantile(upper_percentile)

        # ----------------------------------
        # Z-score
        # ----------------------------------

        elif outlier_strategy == "zscore":

            mean = statistics.mean()
            std = statistics.std(ddof=0)

            if std == 0:
                continue

            lower = mean - zscore_threshold * std
            upper = mean + zscore_threshold * std

        # ----------------------------------
        # Manual boundaries
        # ----------------------------------

        elif outlier_strategy == "manual":

            if column not in manual_limits:
                raise ValueError(
                    f"No manual limits provided for {column}"
                )

            lower, upper = manual_limits[column]

            if lower is None:
                lower = -np.inf

            if upper is None:
                upper = np.inf

            if lower > upper:
                raise ValueError(
                    f"Invalid manual limits for {column}"
                )

        # ----------------------------------
        # Apply strategy
        # ----------------------------------

        if outlier_strategy == "clip":

            if column == "ADR":
                raise ValueError(
                    "Clipping is restricted to input features."
                )

            df[column] = values.astype(float).clip(
                lower=lower,
                upper=upper
            )

        else:

            mask &= (
                (values >= lower)
                & (values <= upper)
            ).to_numpy()

    df = df.iloc[mask].reset_index(drop=True)
    sample_weights = sample_weights[mask]

    return df, sample_weights


# ============================================================================
# 05. Feature engineering
# ============================================================================


def engineer_features(
    df,                                     # DataFrame containing the records for this preprocessing step.
    date_strategy="cyclical",               # original: four raw columns; combined: days since 2015-01-01; cyclical: month/week sin/cos + year/day; both: combined date + sin/cos.
    guest_strategy="separate",              # separate: Adults and Children; combined: TotalGuests = Adults + Children.
    history_strategy="repeated_only",       # repeated_only: IsRepeatedGuest; with_history: also retain PreviousBookingsNotCanceled.
    stay_strategy="separate",               # separate: weekday and weekend nights; combined: TotalNights.
    keep_company=False,                     # True includes Company; False drops it.
    keep_distribution_channel=True,         # True includes DistributionChannel; False drops it.
    deposit_strategy="categorical",         # categorical: original type; binary: IsNonRefundable; drop: exclude.
    waiting_list_strategy="drop",           # numerical: days; binary: WasOnWaitingList; drop: exclude.
    parking_strategy="binary",              # numerical: number of spaces; binary: RequiresParking; drop: exclude.
    special_requests_strategy="numerical",  # numerical: request count; binary: HasSpecialRequests; drop: exclude.
):

    df = df.copy()

    # ======================================
    # 1. Validate strategies
    # ======================================

    valid_options = {
        "date_strategy": (
            date_strategy,
            ["original", "combined", "cyclical", "both"]
        ),
        "guest_strategy": (
            guest_strategy,
            ["separate", "combined"]
        ),
        "history_strategy": (
            history_strategy,
            ["repeated_only", "with_history"]
        ),
        "stay_strategy": (
            stay_strategy,
            ["separate", "combined"]
        ),
        "deposit_strategy": (
            deposit_strategy,
            ["categorical", "binary", "drop"]
        ),
        "waiting_list_strategy": (
            waiting_list_strategy,
            ["numerical", "binary", "drop"]
        ),
        "parking_strategy": (
            parking_strategy,
            ["numerical", "binary", "drop"]
        ),
        "special_requests_strategy": (
            special_requests_strategy,
            ["numerical", "binary", "drop"]
        )
    }

    for name, (value, options) in valid_options.items():

        if value not in options:
            raise ValueError(
                f"Invalid {name}: {value}. "
                f"Available options: {options}"
            )

    # ======================================
    # 2. Permanently removed features
    # ======================================

    df = df.drop(columns=[
        "Babies",
        "BookingChanges",
        "IsCanceled",
        "AssignedRoomType",
        "PreviousCancellations",
        "ReservationStatus",
        "ReservationStatusDate"
    ], errors="ignore")

    # ======================================
    # 3. Arrival date features
    # ======================================

    date_columns = [
        "ArrivalDateYear",
        "ArrivalDateMonth",
        "ArrivalDateWeekNumber",
        "ArrivalDateDayOfMonth"
    ]

    if date_strategy != "original":

        month_mapping = {
            "January": 1,
            "February": 2,
            "March": 3,
            "April": 4,
            "May": 5,
            "June": 6,
            "July": 7,
            "August": 8,
            "September": 9,
            "October": 10,
            "November": 11,
            "December": 12
        }

        month_number = (
            df["ArrivalDateMonth"]
            .map(month_mapping)
            .astype(int)
        )

        arrival_date = pd.to_datetime({
            "year": df["ArrivalDateYear"],
            "month": month_number,
            "day": df["ArrivalDateDayOfMonth"]
        })

        # Combined numerical date
        if date_strategy in ["combined", "both"]:

            df["ArrivalDate"] = (
                arrival_date - pd.Timestamp("2015-01-01")
            ).dt.days

        # Cyclical encoding
        if date_strategy in ["cyclical", "both"]:

            df["ArrivalMonthSin"] = np.sin(
                2 * np.pi * (month_number - 1) / 12
            )

            df["ArrivalMonthCos"] = np.cos(
                2 * np.pi * (month_number - 1) / 12
            )

            week_number = df["ArrivalDateWeekNumber"]

            df["ArrivalWeekSin"] = np.sin(
                2 * np.pi * (week_number - 1) / 53
            )

            df["ArrivalWeekCos"] = np.cos(
                2 * np.pi * (week_number - 1) / 53
            )

        if date_strategy == "cyclical":

            df = df.drop(columns=[
                "ArrivalDateMonth",
                "ArrivalDateWeekNumber"
            ])

        elif date_strategy in ["combined", "both"]:

            df = df.drop(columns=date_columns)

    # ======================================
    # 4. Guest features
    # ======================================

    if guest_strategy == "combined":

        df["TotalGuests"] = (
            df["Adults"] + df["Children"]
        )

        df = df.drop(columns=[
            "Adults",
            "Children"
        ])

    # ======================================
    # 5. Customer history
    # ======================================

    if history_strategy == "repeated_only":

        df = df.drop(
            columns=["PreviousBookingsNotCanceled"]
        )

    # IsRepeatedGuest is always retained.

    # ======================================
    # 6. Stay duration
    # ======================================

    if stay_strategy == "combined":

        df["TotalNights"] = (
            df["StaysInWeekendNights"]
            + df["StaysInWeekNights"]
        )

        df = df.drop(columns=[
            "StaysInWeekendNights",
            "StaysInWeekNights"
        ])

    # ======================================
    # 7. Booking channels
    # ======================================

    if not keep_company:
        df = df.drop(columns=["Company"])

    if not keep_distribution_channel:
        df = df.drop(columns=["DistributionChannel"])

    # Agent and MarketSegment are always retained.

    # ======================================
    # 8. Deposit type
    # ======================================

    if deposit_strategy == "binary":

        df["IsNonRefundable"] = (
            df["DepositType"] == "Non Refund"
        ).astype(int)

        df = df.drop(columns=["DepositType"])

    elif deposit_strategy == "drop":

        df = df.drop(columns=["DepositType"])

    # ======================================
    # 9. Waiting list
    # ======================================

    if waiting_list_strategy == "binary":

        df["WasOnWaitingList"] = (
            df["DaysInWaitingList"] > 0
        ).astype(int)

        df = df.drop(columns=["DaysInWaitingList"])

    elif waiting_list_strategy == "drop":

        df = df.drop(columns=["DaysInWaitingList"])

    # ======================================
    # 10. Parking spaces
    # ======================================

    if parking_strategy == "binary":

        df["RequiresParking"] = (
            df["RequiredCarParkingSpaces"] > 0
        ).astype(int)

        df = df.drop(columns=["RequiredCarParkingSpaces"])

    elif parking_strategy == "drop":

        df = df.drop(columns=["RequiredCarParkingSpaces"])

    # ======================================
    # 11. Special requests
    # ======================================

    if special_requests_strategy == "binary":

        df["HasSpecialRequests"] = (
            df["TotalOfSpecialRequests"] > 0
        ).astype(int)

        df = df.drop(columns=["TotalOfSpecialRequests"])

    elif special_requests_strategy == "drop":

        df = df.drop(columns=["TotalOfSpecialRequests"])

    return df


# ============================================================================
# 06. Rare-category grouping
# ============================================================================


def fit_category_grouping(
    df,                        # DataFrame containing the records for this preprocessing step.
    sample_weights=None,       # One frequency weight per row; None means equal weights where supported.
    country_grouping="top_n",  # Country grouping rule: top_n, min_count, or min_frequency.
    country_threshold=9,       # Country threshold: top N categories, minimum weighted count, or minimum relative frequency.
    agent_grouping="top_n",    # Agent grouping rule: top_n, min_count, or min_frequency.
    agent_threshold=9,         # Agent threshold interpreted using agent_grouping (N, count, or proportion).
    company_grouping="top_n",  # Company grouping rule: top_n, min_count, or min_frequency; only if Company is retained.
    company_threshold=9,       # Company threshold interpreted using company_grouping; NoCompany is protected.
    max_categories=10,         # Maximum retained category count including Other and protected categories.
):

    if max_categories < 2:
        raise ValueError("At least two categories are required.")

    if sample_weights is None:
        sample_weights = np.ones(len(df))

    sample_weights = np.asarray(sample_weights, dtype=float)

    if len(df) != len(sample_weights):
        raise ValueError("Sample weights and rows must match.")

    configurations = {
        "Country": (
            country_grouping,
            country_threshold
        ),
        "Agent": (
            agent_grouping,
            agent_threshold
        ),
        "Company": (
            company_grouping,
            company_threshold
        )
    }

    grouping_rules = {}

    for column, (strategy, threshold) in configurations.items():

        # Skip features removed during feature engineering
        if column not in df.columns:
            continue

        values = df[column].astype(str)

        # Calculate weighted category frequencies
        frequency_data = pd.DataFrame({
            "category": values.to_numpy(),
            "weight": sample_weights
        })

        counts = (
            frequency_data
            .groupby("category")["weight"]
            .sum()
            .sort_values(ascending=False)
        )

        frequencies = counts / counts.sum()

        # Preserve meaningful missing-value categories
        protected_categories = (
            ["NoCompany"] if column == "Company" else []
        )

        # Other must not occupy a regular category slot
        candidates = counts.drop(
            index=["Other"] + protected_categories,
            errors="ignore"
        )

        # Reserve one slot for Other
        available_slots = (
            max_categories
            - 1
            - len(protected_categories)
        )

        if strategy == "top_n":

            if threshold < 1 or int(threshold) != threshold:
                raise ValueError("top_n requires a positive integer.")

            slots = min(
                int(threshold),
                max_categories - 1
            ) - len(protected_categories)

            selected = candidates.head(max(0, slots)).index.tolist()

        elif strategy == "min_count":

            if threshold < 1:
                raise ValueError("Minimum count must be positive.")

            selected = candidates[
                candidates >= threshold
            ].head(available_slots).index.tolist()

        elif strategy == "min_frequency":

            if not 0 < threshold <= 1:
                raise ValueError(
                    "Frequency threshold must be between 0 and 1."
                )

            selected = [
                category
                for category in candidates.index
                if frequencies[category] >= threshold
            ][:available_slots]

        else:

            raise ValueError(
                f"Unknown grouping strategy: {strategy}"
            )

        grouping_rules[column] = (
            protected_categories
            + selected
            + ["Other"]
        )

    return grouping_rules


def apply_category_grouping(
    df,              # DataFrame containing the records for this preprocessing step.
    grouping_rules,  # Mapping of feature names to their retained category labels, including Other.
):

    df = df.copy()

    for column, kept_categories in grouping_rules.items():

        values = df[column].astype(str)

        # Replace rare and unseen categories with Other
        values = values.where(
            values.isin(kept_categories),
            "Other"
        )

        # Ensure consistent categories across datasets
        df[column] = pd.Categorical(
            values,
            categories=kept_categories
        )

    return df


# ============================================================================
# 07. Categorical encoding and target-encoding helpers
# ============================================================================


def _target_mapping(
    values,     # Values or rows used for the current weighted operation.
    y,          # Original training ADR values aligned with the categories.
    weights,    # Frequency weights attached to the corresponding rows.
    smoothing,  # Non-negative prior strength for smoothed target encoding.
):
    prior = float(np.average(y, weights=weights))
    table = pd.DataFrame({"category": np.asarray(values), "w": weights, "wy": weights * y})
    stats = table.groupby("category")[["w", "wy"]].sum()
    mapping = ((stats["wy"] + smoothing * prior) / (stats["w"] + smoothing)).to_dict()
    return mapping, prior


def _map_target(
    values,   # Values or rows used for the current weighted operation.
    mapping,  # Fitted category-to-value encoding dictionary.
    prior,    # Weighted global ADR mean, used as the fallback for unseen categories.
):
    return values.astype(str).map(mapping).fillna(prior).to_numpy(dtype=float)


def encode_categorical_features(
    train,                      # Training DataFrame; fitted preprocessing rules are learned from this partition.
    validation,                 # Validation DataFrame; transform using rules learned on training.
    test,                       # Test DataFrame; transform using rules learned on training.
    default_encoding="onehot",  # Default method: onehot, ordinal, frequency, count, target, or native (unencoded strings).
    encoding_options=None,      # Optional dict of feature name: encoding method, overriding default_encoding.
    sample_weights=None,        # One frequency weight per row; None means equal weights where supported.
    random_state=42,            # Seed for reproducible grouped target-encoding folds.
    target_cv=5,                # Number of grouped out-of-fold splits requested for target encoding (at least 2).
    target_smoothing=10.0,      # Non-negative prior strength for target encoding; larger values shrink category means toward global ADR.
):

    train = train.copy()
    validation = validation.copy()
    test = test.copy()

    if encoding_options is None:
        encoding_options = {}

    if sample_weights is None:
        sample_weights = np.ones(len(train))

    sample_weights = np.asarray(sample_weights, dtype=float)

    if len(sample_weights) != len(train):
        raise ValueError("Sample weights and rows must match.")

    categorical_columns = [
        column for column in train.columns
        if isinstance(
            train[column].dtype,
            pd.CategoricalDtype
        )
        or pd.api.types.is_object_dtype(train[column])
        or pd.api.types.is_string_dtype(train[column])
    ]

    encoders = {}
    target_folds = None
    if any(encoding_options.get(c, default_encoding) == "target" for c in categorical_columns):
        if target_cv < 2 or not np.isfinite(target_smoothing) or target_smoothing < 0:
            raise ValueError("Invalid target encoding configuration.")
        # Group identical predictor rows BEFORE any target-derived encoding.
        groups = pd.util.hash_pandas_object(train.drop(columns="ADR"), index=False).to_numpy()
        _, group_ids = np.unique(groups, return_inverse=True)
        n_groups = len(np.unique(group_ids))
        if n_groups < 2:
            raise ValueError("Target encoding requires at least two distinct predictor groups.")
        shuffled_ids = np.random.default_rng(random_state).permutation(n_groups)[group_ids]
        target_folds = list(GroupKFold(n_splits=min(target_cv, n_groups)).split(train, groups=shuffled_ids))
        y = train["ADR"].to_numpy(dtype=float)


    for column in categorical_columns:

        method = encoding_options.get(
            column,
            default_encoding
        )

        # Extract values
        train_values = train[[column]].astype(str)
        validation_values = validation[[column]].astype(str)
        test_values = test[[column]].astype(str)

        # ==================================
        # One-hot encoding
        # ==================================

        if method == "onehot":

            encoder = OneHotEncoder(
                handle_unknown="ignore",
                sparse_output=False,
                dtype=np.int8
            )

            train_encoded = encoder.fit_transform(
                train_values
            )

            validation_encoded = encoder.transform(
                validation_values
            )

            test_encoded = encoder.transform(
                test_values
            )

            feature_names = encoder.get_feature_names_out(
                [column]
            )

            for dataset, encoded_values in [
                (train, train_encoded),
                (validation, validation_encoded),
                (test, test_encoded)
            ]:

                dataset[feature_names] = encoded_values

                dataset.drop(
                    columns=[column],
                    inplace=True
                )

            encoders[column] = {
                "method": method,
                "encoder": encoder
            }

        # ==================================
        # Ordinal encoding
        # ==================================

        elif method == "ordinal":

            encoder = OrdinalEncoder(
                handle_unknown="use_encoded_value",
                unknown_value=-1,
                dtype=np.int64
            )

            train[column] = encoder.fit_transform(
                train_values
            ).ravel()

            validation[column] = encoder.transform(
                validation_values
            ).ravel()

            test[column] = encoder.transform(
                test_values
            ).ravel()

            encoders[column] = {
                "method": method,
                "encoder": encoder
            }

        # ==================================
        # Frequency and count encoding
        # ==================================

        elif method in ["frequency", "count"]:

            frequency_data = pd.DataFrame({
                "category": train_values[column].to_numpy(),
                "weight": sample_weights
            })

            mapping = (
                frequency_data
                .groupby("category")["weight"]
                .sum()
            )

            if method == "frequency":
                mapping = mapping / mapping.sum()

            mapping = mapping.to_dict()

            for dataset in [train, validation, test]:

                dataset[column] = (
                    dataset[column]
                    .astype(str)
                    .map(mapping)
                    .fillna(0)
                    .astype(float)
                )

            encoders[column] = {
                "method": method,
                "mapping": mapping
            }

        # ==================================
        # Target encoding
        # ==================================

        elif method == "target":

            values = train_values[column].reset_index(drop=True)
            oof = np.empty(len(train), dtype=float)
            for fit_idx, hold_idx in target_folds:
                mapping, prior = _target_mapping(values.iloc[fit_idx], y[fit_idx], sample_weights[fit_idx], target_smoothing)
                oof[hold_idx] = _map_target(values.iloc[hold_idx], mapping, prior)
            mapping, prior = _target_mapping(values, y, sample_weights, target_smoothing)
            train[column] = oof
            validation[column] = _map_target(validation_values[column], mapping, prior)
            test[column] = _map_target(test_values[column], mapping, prior)
            encoders[column] = {"method": method, "mapping": mapping, "prior": prior}

        # ==================================
        # Native categorical features
        # ==================================

        elif method == "native":

            train[column] = train_values[column]

            validation[column] = validation_values[column]

            test[column] = test_values[column]

            encoders[column] = {
                "method": method
            }

        else:

            raise ValueError(
                f"Unknown encoding method: {method}"
            )

    return train, validation, test, encoders


# ============================================================================
# 08. Numerical transformations
# ============================================================================


def transform_numerical_features(
    train,                                  # Training DataFrame; fitted preprocessing rules are learned from this partition.
    validation,                             # Validation DataFrame; transform using rules learned on training.
    test,                                   # Test DataFrame; transform using rules learned on training.
    lead_time_strategy="original",          # original: unchanged; log: log1p; binning: quantile-based ordinal bins.
    lead_time_bins=5,                       # Number of quantile bins when lead_time_strategy is binning.
    previous_bookings_strategy="original",  # original: count; binary: HasPreviousBookings; only if history is retained.
    sample_weights=None,                    # One frequency weight per row; None means equal weights where supported.
):

    train = train.copy()
    validation = validation.copy()
    test = test.copy()

    transformers = {}

    # ======================================
    # LeadTime transformation
    # ======================================

    if lead_time_strategy == "log":

        for dataset in [train, validation, test]:

            dataset["LeadTime"] = np.log1p(
                dataset["LeadTime"]
            )

    elif lead_time_strategy == "binning":

        transformer = KBinsDiscretizer(
            n_bins=lead_time_bins,
            encode="ordinal",
            strategy="quantile",
            quantile_method="linear",
            subsample=None
        )

        transformer.fit(_expanded_rows(train[["LeadTime"]], sample_weights))
        train["LeadTime"] = transformer.transform(train[["LeadTime"]]).ravel()

        validation["LeadTime"] = transformer.transform(
            validation[["LeadTime"]]
        ).ravel()

        test["LeadTime"] = transformer.transform(
            test[["LeadTime"]]
        ).ravel()

        transformers["LeadTime"] = transformer

    elif lead_time_strategy != "original":

        raise ValueError(
            f"Unknown LeadTime strategy: {lead_time_strategy}"
        )

    # ======================================
    # Previous successful bookings
    # ======================================

    if previous_bookings_strategy not in ["original", "binary"]:

        raise ValueError(
            "Invalid previous bookings strategy."
        )

    if "PreviousBookingsNotCanceled" in train.columns:

        if previous_bookings_strategy == "binary":

            for dataset in [train, validation, test]:

                dataset["HasPreviousBookings"] = (
                    dataset["PreviousBookingsNotCanceled"] > 0
                ).astype(int)

                dataset.drop(
                    columns=["PreviousBookingsNotCanceled"],
                    inplace=True
                )

    return train, validation, test, transformers


# ============================================================================
# 09. Numerical scaling
# ============================================================================


def scale_numerical_features(
    train,                        # Training DataFrame; fitted preprocessing rules are learned from this partition.
    validation,                   # Validation DataFrame; transform using rules learned on training.
    test,                         # Test DataFrame; transform using rules learned on training.
    scaling_strategy="standard",  # none, standard (z-score), minmax, robust (median/IQR), or maxabs.
    encoders=None,                # Metadata for fitted categorical encoders; determines which columns should not be scaled.
    sample_weights=None,          # One frequency weight per row; None means equal weights where supported.
):

    train = train.copy()
    validation = validation.copy()
    test = test.copy()

    if encoders is None:
        encoders = {}

    scalers = {
        "none": None,
        "standard": StandardScaler,
        "minmax": MinMaxScaler,
        "robust": RobustScaler,
        "maxabs": MaxAbsScaler
    }

    if scaling_strategy not in scalers:

        raise ValueError(
            f"Unknown scaling strategy: {scaling_strategy}"
        )

    if scaling_strategy == "none":

        return train, validation, test, None, []

    # ======================================
    # Identify columns that should not scale
    # ======================================

    excluded_columns = {
        "ADR",
        "IsRepeatedGuest",
        "IsNonRefundable",
        "WasOnWaitingList",
        "RequiresParking",
        "HasSpecialRequests",
        "HasPreviousBookings"
    }

    # Exclude one-hot and ordinal features
    for column, information in encoders.items():

        method = information["method"]

        if method == "onehot":

            feature_names = (
                information["encoder"]
                .get_feature_names_out([column])
            )

            excluded_columns.update(feature_names)

        elif method in ["ordinal", "native"]:

            excluded_columns.add(column)

    # ======================================
    # Identify numerical columns
    # ======================================

    numerical_columns = [
        column
        for column in train.select_dtypes(
            include=["number"]
        ).columns
        if column not in excluded_columns
    ]

    if not numerical_columns:

        return train, validation, test, None, []

    # ======================================
    # Fit scaler on training data only
    # ======================================

    scaler = scalers[scaling_strategy]()

    if (
        scaling_strategy == "standard"
        and sample_weights is not None
    ):

        scaler.fit(
            train[numerical_columns],
            sample_weight=sample_weights
        )

    elif scaling_strategy == "robust":
        scaler.fit(_expanded_rows(train[numerical_columns], sample_weights))
    else:

        scaler.fit(train[numerical_columns])

    # ======================================
    # Transform all datasets
    # ======================================

    for dataset in [train, validation, test]:

        transformed = scaler.transform(
            dataset[numerical_columns]
        )

        for index, column in enumerate(numerical_columns):

            dataset[column] = transformed[:, index]

    return (
        train,
        validation,
        test,
        scaler,
        numerical_columns
    )


# ============================================================================
# 10. Target transformation and restoration
# ============================================================================


def transform_target(
    y,                        # Original training ADR values to transform.
    target_transform="none",  # none: original ADR; log: log1p for training, expm1 for predictions.
):

    y = np.asarray(y, dtype=float)

    if target_transform == "none":

        return y.copy()

    elif target_transform == "log":

        if np.any(y < 0):
            raise ValueError(
                "Log transformation requires non-negative ADR."
            )

        return np.log1p(y)

    else:

        raise ValueError(
            f"Unknown target transformation: {target_transform}"
        )


def inverse_transform_target(
    y,                        # Predictions on the transformed target scale to restore to ADR.
    target_transform="none",  # none: unchanged; log: expm1 to recover the original ADR scale.
):

    y = np.asarray(y, dtype=float)

    if target_transform == "none":

        return y.copy()

    elif target_transform == "log":

        return np.expm1(y)

    else:

        raise ValueError(
            f"Unknown target transformation: {target_transform}"
        )


# ============================================================================
# 11. Inference — transform new bookings without refitting
# ============================================================================


def transform_new_data(
    df,        # Raw future booking records; ADR is not required.
    prepared,  # Dictionary returned by prepare_data, containing fitted objects and feature order.
):
    """Apply fitted preprocessing to raw booking rows, without fitting or using ADR.

    Supply the original input columns required by the chosen feature configuration.
    The returned frame has the same columns and order as X_train.
    """
    df = clean_data(df.drop(columns="ADR", errors="ignore"))
    df = apply_clipping_bounds(df, prepared["clipping_bounds"])
    df = engineer_features(df, **prepared["feature_config"])
    df = apply_category_grouping(df, prepared["grouping_rules"])
    for column, info in prepared["encoders"].items():
        method = info["method"]
        values = df[[column]].astype(str)
        if method == "onehot":
            encoder = info["encoder"]
            df[encoder.get_feature_names_out([column])] = encoder.transform(values)
            df = df.drop(columns=column)
        elif method == "ordinal":
            df[column] = info["encoder"].transform(values).ravel()
        elif method in ("frequency", "count"):
            df[column] = values[column].map(info["mapping"]).fillna(0).astype(float)
        elif method == "target":
            df[column] = _map_target(values[column], info["mapping"], info["prior"])
        elif method == "native":
            df[column] = values[column]
    strategy = prepared["lead_time_strategy"]
    if strategy == "log":
        df["LeadTime"] = np.log1p(df["LeadTime"])
    elif strategy == "binning":
        df["LeadTime"] = prepared["transformers"]["LeadTime"].transform(df[["LeadTime"]]).ravel()
    if prepared["previous_bookings_strategy"] == "binary" and "PreviousBookingsNotCanceled" in df:
        df["HasPreviousBookings"] = (df.pop("PreviousBookingsNotCanceled") > 0).astype(int)
    columns = prepared["scaled_columns"]
    if columns:
        scaled = prepared["scaler"].transform(df[columns])
        for i, column in enumerate(columns):
            df[column] = scaled[:, i]
    return df[prepared["feature_names"]].copy()

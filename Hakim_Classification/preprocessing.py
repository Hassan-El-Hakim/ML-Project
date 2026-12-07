import pandas as pd
import numpy as np

def load_and_prepare_data(path="./H2.csv"):
    df = pd.read_csv(path)

    # Keep the original dataset unchanged
    data = df.copy()

    # Separate target from input features
    y = data["IsCanceled"].copy()
    X = data.drop(columns=["IsCanceled"]).copy()

    print("###################################################################\n\n")
    print("Dataset shape:", data.shape)
    print("Features shape:", X.shape)
    print("Target shape:", y.shape)
    print("###################################################################\n\n")



    # Remove unnecessary spaces from categorical values
    categorical_columns = X.select_dtypes(include=["object"]).columns

    for col in categorical_columns:
        X[col] = X[col].str.strip()

    # Replace NULL strings with actual missing values
    X = X.replace(
        ["NULL", "null", "", " ","nan","NAN","NA","na"],
        np.nan
    )
    print("###################################################################\n\n")
    print("Done removing unnecessary spaces from categorical values")
    print("###################################################################\n\n")




    columns_to_drop = [
        "Company", # as 95% of its rows are NULL (LoL)
        "ReservationStatus", #(CAUSES DATA LEAKAGE directly reveals whether the booking was canceled.)
        "ReservationStatusDate" #(CAUSES DATA LEAKAGE records information about the final reservation status.)
    ]

    X = X.drop(columns=columns_to_drop)

    print("###################################################################\n\n")
    print("Features after dropping:", X.shape[1])
    print("###################################################################\n\n")



    #Identify numerical and categorical features

    numerical_columns = X.select_dtypes(
        include=["int64", "float64"]
    ).columns.tolist()

    categorical_columns = X.select_dtypes(
        include=["object"]
    ).columns.tolist()

    print("###################################################################\n\n")
    print("Numerical features:", numerical_columns)
    print("\nCategorical features:", categorical_columns)

    print("\nNumber of numerical features:", len(numerical_columns))
    print("Number of categorical features:", len(categorical_columns))
    print("###################################################################\n\n")



    from sklearn.model_selection import train_test_split

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=233,
        stratify=y
    )

    print("###################################################################\n\n")
    print("Training shape:", X_train.shape)
    print("Testing shape:", X_test.shape)

    print("\nTraining target distribution:")
    print(y_train.value_counts(normalize=True))

    print("\nTesting target distribution:")
    print(y_test.value_counts(normalize=True))
    print("###################################################################\n\n")

    return (
    X_train, X_test,
    y_train, y_test,
    numerical_columns, categorical_columns
    )



from sklearn.base import clone
from sklearn.preprocessing import StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder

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






import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = (
    BASE_DIR / "Dataset" / "cleaned_nykaa_products.csv"
)


def prepare_data():

    # Load Dataset
    df = pd.read_csv(DATASET_PATH)

    print("Dataset Loaded:", df.shape)

    # Select Features and Target
    features = [
        "Product Price",
        "Product Reviews Count",
        "Product Category"
    ]

    target = "Product Rating"

    df = df[features + [target]].copy()

    # Remove rows where target is missing
    df = df.dropna(subset=[target])

    # Remove invalid target ratings
    df = df[
        (df[target] >= 1) &
        (df[target] <= 5)
    ]

    X = df[features]
    y = df[target]

    # Identify column types
    numeric_features = [
        "Product Price",
        "Product Reviews Count"
    ]

    categorical_features = [
        "Product Category"
    ]

    # Numeric preprocessing
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median"))
        ]
    )

    # Categorical preprocessing
    categorical_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("encoder", OneHotEncoder(handle_unknown="ignore"))
        ]
    )

    # Combine preprocessing
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, numeric_features),
            ("cat", categorical_transformer, categorical_features)
        ]
    )

    # Split Dataset
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    # Fit preprocessing only on training data
    X_train = preprocessor.fit_transform(X_train)
    X_test = preprocessor.transform(X_test)

    print("\nData Preparation Completed!")
    print("Training Records:", X_train.shape[0])
    print("Testing Records:", X_test.shape[0])
    print("Total Features After Encoding:", X_train.shape[1])

    return X_train, X_test, y_train, y_test

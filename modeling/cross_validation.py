
import pandas as pd

from pathlib import Path

from sklearn.model_selection import train_test_split, KFold, cross_validate
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor


BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_PATH = BASE_DIR / "Dataset" / "cleaned_nykaa_products.csv"


def main():

    print("\n5-FOLD CROSS VALIDATION")
    print("=" * 60)

    # 1. Load and clean dataset
    df = pd.read_csv(DATASET_PATH)

    features = [
        "Product Price",
        "Product Reviews Count",
        "Product Category"
    ]

    target = "Product Rating"

    df = df[features + [target]].copy()

    df = df.dropna(subset=[target])

    df = df[
        (df[target] >= 1) &
        (df[target] <= 5)
    ]

    X = df[features]
    y = df[target]

    # 2. Create training data
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    print("Training Records:", len(X_train))
    print("Testing Records:", len(X_test))
    print("Cross Validation Folds: 5")

    # 3. Create preprocessing pipeline
    numeric_features = [
        "Product Price",
        "Product Reviews Count"
    ]

    categorical_features = [
        "Product Category"
    ]

    numeric_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ])

    categorical_transformer = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OneHotEncoder(handle_unknown="ignore"))
    ])

    preprocessor = ColumnTransformer([
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ])

    # 4. Define existing models
    models = {
        "Linear Regression": LinearRegression(),

        "Decision Tree": DecisionTreeRegressor(
            max_depth=5,
            min_samples_split=10,
            min_samples_leaf=5,
            random_state=42
        )
    }

    # 5. Configure 5-fold cross-validation
    kfold = KFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    scoring = {
        "MAE": "neg_mean_absolute_error",
        "RMSE": "neg_root_mean_squared_error",
        "R2": "r2"
    }

    results = []

    # 6. Evaluate models
    for model_name, model in models.items():

        pipeline = Pipeline([
            ("preprocessor", preprocessor),
            ("model", model)
        ])

        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=kfold,
            scoring=scoring,
            return_train_score=False
        )

        mae_scores = -scores["test_MAE"]
        rmse_scores = -scores["test_RMSE"]
        r2_scores = scores["test_R2"]

        results.append({
            "Model": model_name,
            "Mean MAE": mae_scores.mean(),
            "MAE Std": mae_scores.std(),
            "Mean RMSE": rmse_scores.mean(),
            "RMSE Std": rmse_scores.std(),
            "Mean R2": r2_scores.mean(),
            "R2 Std": r2_scores.std()
        })

        print(f"\n{model_name}")
        print("-" * 40)

        print(f"Mean MAE:  {mae_scores.mean():.4f}")
        print(f"Mean RMSE: {rmse_scores.mean():.4f}")
        print(f"Mean R2:   {r2_scores.mean():.4f}")

    # 7. Save results
    results_df = pd.DataFrame(results)

    output_path = (
        BASE_DIR / "Dataset" / "cross_validation_results.csv"
    )

    results_df.to_csv(output_path, index=False)

    print("\nCROSS VALIDATION SUMMARY")
    print("=" * 80)
    print(results_df.to_string(index=False))

    print("\nResults saved:", output_path)


if __name__ == "__main__":
    main()

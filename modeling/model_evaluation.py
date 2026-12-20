
import pandas as pd
from pathlib import Path

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


BASE_DIR = Path(__file__).resolve().parent.parent


def evaluate_models(models, X_train, X_test, y_train, y_test):

    results = []
    prediction_data = pd.DataFrame({
        "Actual Rating": y_test.to_numpy()
    })

    for model_name, model in models.items():

        # Generate predictions
        train_predictions = model.predict(X_train)
        test_predictions = model.predict(X_test)

        # Calculate training metrics
        train_mae = mean_absolute_error(
            y_train, train_predictions
        )

        train_rmse = mean_squared_error(
            y_train, train_predictions
        ) ** 0.5

        train_r2 = r2_score(
            y_train, train_predictions
        )

        # Calculate testing metrics
        test_mae = mean_absolute_error(
            y_test, test_predictions
        )

        test_rmse = mean_squared_error(
            y_test, test_predictions
        ) ** 0.5

        test_r2 = r2_score(
            y_test, test_predictions
        )

        results.append({
            "Model": model_name,
            "Train MAE": train_mae,
            "Test MAE": test_mae,
            "Train RMSE": train_rmse,
            "Test RMSE": test_rmse,
            "Train R2": train_r2,
            "Test R2": test_r2
        })

        # Store predictions for visualization
        prediction_data[
            f"{model_name} Prediction"
        ] = test_predictions

        prediction_data[
            f"{model_name} Residual"
        ] = y_test.to_numpy() - test_predictions

    # Create evaluation results
    results_df = pd.DataFrame(results)

    print("\nMODEL PERFORMANCE EVALUATION")
    print("=" * 85)
    print(results_df.to_string(index=False))

    # Save evaluation metrics
    results_df.to_csv(
        BASE_DIR / "Dataset" / "model_evaluation_results.csv",
        index=False
    )

    # Save actual vs predicted values
    prediction_data.to_csv(
        BASE_DIR / "Dataset" / "model_predictions.csv",
        index=False
    )

    print("\nEvaluation Metrics Saved Successfully!")
    print("Prediction Records Saved Successfully!")

    return results_df

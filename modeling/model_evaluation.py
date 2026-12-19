
import pandas as pd

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_models(models, X_train, X_test, y_train, y_test):

    results = []

    for model_name, model in models.items():

        # Training predictions
        train_predictions = model.predict(X_train)

        # Testing predictions
        test_predictions = model.predict(X_test)

        results.append({
            "Model": model_name,

            "Train MAE": mean_absolute_error(
                y_train, train_predictions
            ),

            "Test MAE": mean_absolute_error(
                y_test, test_predictions
            ),

            "Train R2": r2_score(
                y_train, train_predictions
            ),

            "Test R2": r2_score(
                y_test, test_predictions
            )
        })

    results_df = pd.DataFrame(results)

    print("\nMODEL TRAINING VS TESTING")
    print("=" * 65)
    print(results_df.to_string(index=False))

    return results_df


from modeling.data_preparation import prepare_data

from modeling.linear_regression import (
    train_linear_regression
)

from modeling.decision_tree import (
    train_decision_tree
)

from modeling.model_evaluation import (
    evaluate_models
)


def main():

    print("\nPREDICTIVE MODELING PIPELINE")
    print("=" * 50)

    # Step 1: Prepare Dataset
    X_train, X_test, y_train, y_test = prepare_data()

    # Step 2: Train Linear Regression
    linear_model = train_linear_regression(
        X_train, y_train
    )

    # Step 3: Train Decision Tree
    tree_model = train_decision_tree(
        X_train, y_train
    )

    # Step 4: Store Models
    models = {
        "Linear Regression": linear_model,
        "Decision Tree": tree_model
    }

    # Step 5: Evaluate Models
    results = evaluate_models(
        models,
        X_train,
        X_test,
        y_train,
        y_test
    )

    # Step 6: Save Results
    results.to_csv(
        "Dataset/model_evaluation_results.csv",
        index=False
    )

    print("\nEvaluation Results Saved Successfully!")


if __name__ == "__main__":
    main()

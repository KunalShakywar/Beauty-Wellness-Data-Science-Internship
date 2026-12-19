
from sklearn.tree import DecisionTreeRegressor


def train_decision_tree(X_train, y_train):

    model = DecisionTreeRegressor(
        max_depth=5,
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )

    model.fit(X_train, y_train)

    print("Decision Tree Model Trained Successfully!")

    return model

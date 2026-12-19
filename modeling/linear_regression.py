
from sklearn.linear_model import LinearRegression


def train_linear_regression(X_train, y_train):

    # Create Model
    model = LinearRegression()

    # Train Model
    model.fit(X_train, y_train)

    print("Linear Regression Model Trained Successfully!")

    return model

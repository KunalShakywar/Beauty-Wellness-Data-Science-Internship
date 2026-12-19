
from modeling.data_preparation import prepare_data
from modeling.linear_regression import train_linear_regression

# Prepare Dataset
X_train, X_test, y_train, y_test = prepare_data()

# Train Model
model = train_linear_regression(X_train, y_train)

# Predict Ratings
predictions = model.predict(X_test)

print("\nActual Ratings:")
print(y_test.head().values)

print("\nPredicted Ratings:")
print(predictions[:5])

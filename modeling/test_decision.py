
from modeling.data_preparation import prepare_data
from modeling.decision_tree import train_decision_tree

X_train, X_test, y_train, y_test = prepare_data()

model = train_decision_tree(X_train, y_train)

predictions = model.predict(X_test)

print("\nActual Ratings:")
print(y_test.head().values)

print("\nPredicted Ratings:")
print(predictions[:5])

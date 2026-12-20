
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_DIR = BASE_DIR / "Dataset"

# Load evaluation data
results = pd.read_csv(
    DATASET_DIR / "model_evaluation_results.csv"
)

predictions = pd.read_csv(
    DATASET_DIR / "model_predictions.csv"
)

OUTPUT_DIR = BASE_DIR / "reports" / "visualizations"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# 1. MAE and RMSE Comparison
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

models = results["Model"]

axes[0].bar(models, results["Test MAE"])
axes[0].set_title("Test MAE Comparison")
axes[0].set_ylabel("Mean Absolute Error")
axes[0].tick_params(axis="x", rotation=15)

axes[1].bar(models, results["Test RMSE"])
axes[1].set_title("Test RMSE Comparison")
axes[1].set_ylabel("Root Mean Squared Error")
axes[1].tick_params(axis="x", rotation=15)

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "error_comparison.png", dpi=300)
plt.close()


# 2. R2 Score Comparison
fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(models, results["Test R2"])
ax.axhline(y=0, linestyle="--")
ax.set_title("Test R2 Score Comparison")
ax.set_ylabel("R2 Score")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "r2_comparison.png", dpi=300)
plt.close()


# 3. Actual vs Predicted Ratings
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, model in zip(
    axes,
    ["Linear Regression", "Decision Tree"]
):
    predicted_col = f"{model} Prediction"

    ax.scatter(
        predictions["Actual Rating"],
        predictions[predicted_col],
        alpha=0.6
    )

    ax.plot([1, 5], [1, 5], linestyle="--")

    ax.set_title(f"{model}: Actual vs Predicted")
    ax.set_xlabel("Actual Rating")
    ax.set_ylabel("Predicted Rating")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "actual_vs_predicted.png", dpi=300)
plt.close()


# 4. Residual Analysis
fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, model in zip(
    axes,
    ["Linear Regression", "Decision Tree"]
):
    residual_col = f"{model} Residual"

    ax.hist(
        predictions[residual_col],
        bins=15,
        edgecolor="black"
    )

    ax.axvline(x=0, linestyle="--")
    ax.set_title(f"{model}: Residual Distribution")
    ax.set_xlabel("Prediction Error")
    ax.set_ylabel("Frequency")

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "residual_analysis.png", dpi=300)
plt.close()


print("\nVISUALIZATION GENERATION COMPLETED")
print("=" * 45)

for file in OUTPUT_DIR.iterdir():
    print("Generated:", file.name)

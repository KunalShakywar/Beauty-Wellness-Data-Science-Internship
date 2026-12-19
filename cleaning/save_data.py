from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_FILE = BASE_DIR / "Dataset" / "cleaned_nykaa_products.csv"
SUMMARY_FILE = BASE_DIR / "Dataset" / "cleaning_summary.txt"


def save_dataset(df):

    OUTPUT_FILE.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    df.to_csv(OUTPUT_FILE, index=False)

    print("Cleaned Dataset Saved:", OUTPUT_FILE)


def save_summary(df, outlier_summary):

    summary = [
        "WEEK 3 DATA CLEANING SUMMARY",
        "=" * 40,
        f"Final Records: {len(df)}",
        f"Final Columns: {len(df.columns)}",
        f"Duplicate Records: {df.duplicated().sum()}",
        "\nOutlier Detection:"
    ]

    for col, count in outlier_summary.items():
        summary.append(f"{col}: {count}")

    summary.append("\nRemaining Missing Values:")

    for col, count in df.isnull().sum().items():
        if count > 0:
            summary.append(f"{col}: {count}")

    SUMMARY_FILE.write_text(
        "\n".join(summary),
        encoding="utf-8"
    )

    print("Cleaning Summary Saved!")
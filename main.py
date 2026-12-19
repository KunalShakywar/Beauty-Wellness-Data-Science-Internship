from cleaning.load_data import load_dataset
from cleaning.text_cleaning import clean_text
from cleaning.missing_values import handle_missing_values
from cleaning.duplicate_removal import remove_duplicates
from cleaning.numeric_conversion import convert_numeric_columns
from cleaning.outlier_detection import detect_outliers
from cleaning.data_validation import validate_data
from cleaning.price_recovery import recover_prices
from cleaning.column_repair import repair_shifted_columns
from cleaning.normalization import normalize_data
from cleaning.save_data import save_dataset, save_summary


def main():

    print("\nWEEK 3 DATA CLEANING PIPELINE")
    print("=" * 40)

    # Step 1: Load Dataset
    df = load_dataset()

    # Step 2: Clean Text
    df = clean_text(df)

    # Step 3: Handle Missing Values
    df = handle_missing_values(df)

    # Step 4: Remove Duplicates
    df = remove_duplicates(df)

    # Step 5: Convert Numeric Columns
    df = convert_numeric_columns(df)

    # Step 6: Detect Outliers
    outlier_summary = detect_outliers(df)

    # Step 7: Validate Data
    df = validate_data(df)

    # Step 8: Recover Missing Prices
    df = recover_prices(df)

    # Step 9: Repair Shifted Columns
    df = repair_shifted_columns(df)

    # Step 10: Normalize Data
    df = normalize_data(df)

    # Step 11: Save Dataset
    save_dataset(df)

    # Step 12: Save Summary
    save_summary(df, outlier_summary)

    print("\nTASK 3 PIPELINE COMPLETED SUCCESSFULLY!")


if __name__ == "__main__":
    main()
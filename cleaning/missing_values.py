def handle_missing_values(df):

    categorical_columns = [
        "Product Category",
        "Product Tags",
        "Product Contents"
    ]

    for col in categorical_columns:
        df[col] = df[col].fillna("Unknown")

    for col in ["Product Rating", "Product Reviews Count"]:
        df[f"{col} Was Missing"] = df[col].isna().astype(int)

    df["Product Price Was Missing"] = (
        df["Product Price"].isna().astype(int)
    )

    print("Missing Values Handled!")
    return df
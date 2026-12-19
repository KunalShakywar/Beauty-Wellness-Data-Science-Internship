import pandas as pd

def convert_numeric_columns(df):

    numeric_columns = [
        "Product Price",
        "Product Rating",
        "Product Reviews Count"
    ]

    for col in numeric_columns:

        df[col] = (
            df[col]
            .astype("string")
            .str.replace(",", "", regex=False)
            .str.replace("₹", "", regex=False)
            .str.strip()
        )

        df[col] = pd.to_numeric(
            df[col],
            errors="coerce"
        )

    print("Numeric Conversion Completed!")

    return df
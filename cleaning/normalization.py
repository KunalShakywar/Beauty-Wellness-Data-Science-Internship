import pandas as pd

def min_max_normalization(series):

    minimum = series.min()
    maximum = series.max()

    if pd.isna(minimum) or pd.isna(maximum):
        return pd.Series(float("nan"), index=series.index)

    if maximum == minimum:
        return pd.Series(0.0, index=series.index)

    return (series - minimum) / (maximum - minimum)


def normalize_data(df):

    numeric_columns = [
        "Product Price",
        "Product Rating",
        "Product Reviews Count"
    ]

    for col in numeric_columns:

        df[f"{col} Normalized"] = min_max_normalization(
            df[col]
        )

    print("Normalization Completed!")

    return df
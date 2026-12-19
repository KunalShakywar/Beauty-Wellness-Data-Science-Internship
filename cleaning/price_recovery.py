import re
import pandas as pd

def extract_mrp(description):

    if pd.isna(description):
        return None

    match = re.search(
        r"MRP:\s*₹?\s*([0-9,]+(?:\.[0-9]+)?)",
        str(description),
        re.IGNORECASE
    )

    if match:
        return float(match.group(1).replace(",", ""))

    return None


def recover_prices(df):

    missing_mask = df["Product Price"].isna()

    extracted = df.loc[
        missing_mask, "Product Currency"
    ].apply(extract_mrp)

    valid_prices = extracted.dropna()

    df.loc[
        valid_prices.index, "Product Price"
    ] = valid_prices

    print("Prices Recovered:", len(valid_prices))

    return df
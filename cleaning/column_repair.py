def repair_shifted_columns(df):

    description = df["Product Description"].astype("string")
    currency = df["Product Currency"].astype("string")

    shifted_mask = (
        description.str.fullmatch(r"[A-Za-z]{2,3}", na=False)
        &
        currency.str.contains(
            r"\bMRP\s*:",
            case=False,
            na=False
        )
    )

    original_codes = df.loc[
        shifted_mask, "Product Description"
    ].copy()

    df.loc[
        shifted_mask, "Product Description"
    ] = df.loc[
        shifted_mask, "Product Currency"
    ].values

    df.loc[
        shifted_mask, "Product Currency"
    ] = original_codes.values

    print("Corrected Shifted Rows:", shifted_mask.sum())

    return df
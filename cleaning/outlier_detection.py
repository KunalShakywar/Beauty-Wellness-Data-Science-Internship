def detect_outliers(df):

    numeric_columns = [
        "Product Price",
        "Product Rating",
        "Product Reviews Count"
    ]

    outlier_summary = {}

    for col in numeric_columns:

        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)

        IQR = Q3 - Q1

        lower_limit = Q1 - 1.5 * IQR
        upper_limit = Q3 + 1.5 * IQR

        outliers = df[
            (df[col] < lower_limit) |
            (df[col] > upper_limit)
        ]

        outlier_summary[col] = len(outliers)

        print(f"{col}: {len(outliers)} outliers")

    return outlier_summary
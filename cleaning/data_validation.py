def validate_data(df):

    invalid_prices = df[df["Product Price"] <= 0]

    invalid_ratings = df[
        (df["Product Rating"] < 1) |
        (df["Product Rating"] > 5)
    ]

    invalid_reviews = df[
        df["Product Reviews Count"] < 0
    ]

    print("Invalid Prices:", len(invalid_prices))
    print("Invalid Ratings:", len(invalid_ratings))
    print("Invalid Reviews:", len(invalid_reviews))

    return df
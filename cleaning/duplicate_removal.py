def remove_duplicates(df):

    duplicates = df.duplicated().sum()

    print("Duplicate Records:", duplicates)

    df = df.drop_duplicates().copy()

    print("Remaining Duplicates:", df.duplicated().sum())

    return df
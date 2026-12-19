import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
INPUT_FILE = BASE_DIR / "Dataset" / "Nykaa_Product_Review.csv"

def load_dataset():
    df = pd.read_csv(INPUT_FILE)
    print("Original Dataset Shape:", df.shape)
    return df
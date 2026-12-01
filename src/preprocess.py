"""Load, clean and split the red wine data."""
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import RAW_DATA_PATH, TARGET, TEST_SIZE, RANDOM_STATE


def load_data(path=RAW_DATA_PATH) -> pd.DataFrame:
    """The UCI file uses semicolons, not commas."""
    return pd.read_csv(path, sep=";")


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Drop duplicate rows so copies of one wine cannot sit in both train and test."""
    return df.drop_duplicates().reset_index(drop=True)


def split_data(df: pd.DataFrame):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
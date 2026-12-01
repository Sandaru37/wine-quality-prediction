from src.evaluate import evaluate
from src.preprocess import clean_data, load_data, split_data
from src.train import train_baseline, train_random_forest


def test_data_loads_with_expected_columns():
    df = load_data()
    assert df.shape[1] == 12
    assert "quality" in df.columns


def test_clean_data_has_no_duplicates():
    df = clean_data(load_data())
    assert df.duplicated().sum() == 0


def test_split_sizes_add_up():
    df = clean_data(load_data())
    X_train, X_test, y_train, y_test = split_data(df)
    assert len(X_train) + len(X_test) == len(df)
    assert len(X_train) == len(y_train)


def test_model_beats_baseline():
    df = clean_data(load_data())
    X_train, X_test, y_train, y_test = split_data(df)
    base = evaluate(train_baseline(X_train, y_train), X_test, y_test)
    rf = evaluate(train_random_forest(X_train, y_train), X_test, y_test)
    assert rf["R2"] > base["R2"]
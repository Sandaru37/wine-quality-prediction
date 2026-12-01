"""Run the full pipeline: load, clean, split, train, evaluate, save."""
from src.config import METRICS_PATH
from src.evaluate import compare
from src.preprocess import clean_data, load_data, split_data
from src.train import (
    save_model,
    train_baseline,
    train_linear,
    train_random_forest,
)


def main():
    df = load_data()
    print(f"Loaded: {df.shape}")
    df = clean_data(df)
    print(f"After dropping duplicates: {df.shape}")

    X_train, X_test, y_train, y_test = split_data(df)

    models = {
        "Baseline (mean)": train_baseline(X_train, y_train),
        "Linear regression": train_linear(X_train, y_train),
        "Random forest": train_random_forest(X_train, y_train),
    }

    results = compare(models, X_test, y_test)
    print("\n", results)

    METRICS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(METRICS_PATH)

    best = results["R2"].idxmax()
    save_model(models[best])
    print(f"\nBest model by R2: {best} (saved to models/)")
    print("Pipeline completed successfully")


if __name__ == "__main__":
    main()
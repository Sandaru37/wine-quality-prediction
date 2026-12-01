"""Train a baseline and two models."""
import joblib
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.config import MODEL_PATH, RANDOM_STATE


def train_baseline(X_train, y_train):
    """Always predicts the average quality."""
    return DummyRegressor(strategy="mean").fit(X_train, y_train)


def train_linear(X_train, y_train):
    model = make_pipeline(StandardScaler(), LinearRegression())
    return model.fit(X_train, y_train)


def train_random_forest(X_train, y_train):
    model = RandomForestRegressor(
        n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1
    )
    return model.fit(X_train, y_train)


def save_model(model, path=MODEL_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
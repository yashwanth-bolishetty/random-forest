"""Data + model logic for the Random Forest student-pass classifier."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import train_test_split

FEATURES = ["Hours", "Attendance"]
TARGET = "Pass"


def load_data() -> pd.DataFrame:
    """Same sample dataset used in the notebook."""
    return pd.DataFrame({
        "Hours": [2, 3, 4, 5, 6, 7, 8, 3],
        "Attendance": [60, 65, 70, 75, 80, 85, 90, 80],
        "Pass": [0, 0, 0, 1, 1, 1, 1, 0],
    })


def train(n_estimators=100, max_depth=None, test_size=0.25, random_state=42):
    df = load_data()
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )
    rf = RandomForestClassifier(
        n_estimators=n_estimators, max_depth=max_depth, random_state=random_state
    )
    rf.fit(X_train, y_train)

    y_pred = rf.predict(X_test)
    metrics = {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred, zero_division=0),
        "f1": f1_score(y_test, y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y_test, y_pred, labels=[0, 1]),
    }
    return {
        "model": rf,
        "X_train": X_train, "X_test": X_test,
        "y_train": y_train, "y_test": y_test,
        "y_pred": y_pred,
        "metrics": metrics,
    }


def predict_one(model, hours: float, attendance: float):
    """Return (label, probability_of_pass)."""
    x = pd.DataFrame([[hours, attendance]], columns=FEATURES)
    label = int(model.predict(x)[0])
    proba = model.predict_proba(x)[0]
    p_pass = float(proba[list(model.classes_).index(1)]) if 1 in model.classes_ else 0.0
    return label, p_pass


def decision_grid(model, h_range=(0, 10), a_range=(50, 100), steps=120):
    hs = np.linspace(*h_range, steps)
    as_ = np.linspace(*a_range, steps)
    hh, aa = np.meshgrid(hs, as_)
    grid = pd.DataFrame({"Hours": hh.ravel(), "Attendance": aa.ravel()})
    if 1 in model.classes_:
        zz = model.predict_proba(grid)[:, list(model.classes_).index(1)]
    else:
        zz = np.zeros(len(grid))
    return hh, aa, zz.reshape(hh.shape)

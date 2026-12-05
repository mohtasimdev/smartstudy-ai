"""Loads the trained Random Forest and predicts study priority."""
from pathlib import Path

import joblib
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "priority_model.joblib"
FEATURES = ["difficulty", "days_remaining", "quiz_score", "completion", "importance"]
WEIGHTS = {"High": 2.0, "Medium": 1.0, "Low": 0.0}   # used to turn probabilities into one score
_model = None


def load_model():
    global _model
    if _model is None:
        if not MODEL_PATH.exists():
            raise FileNotFoundError(
                "Trained model not found. Run:  python ml/make_dataset.py  then  python ml/train.py")
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_priority(difficulty, days_remaining, quiz_score, completion, importance):
    """Returns {"label": High/Medium/Low, "score": 0..2, "probabilities": {...}}.
    score = expected priority (High=2, Medium=1, Low=0) - used to rank subjects."""
    model = load_model()
    X = pd.DataFrame([[difficulty, days_remaining, quiz_score, completion, importance]], columns=FEATURES)
    proba = model.predict_proba(X)[0]
    classes = list(model.classes_)
    return {
        "label": classes[int(proba.argmax())],
        "score": round(float(sum(p * WEIGHTS[c] for p, c in zip(proba, classes))), 3),
        "probabilities": {c: round(float(p), 3) for c, p in zip(classes, proba)},
    }

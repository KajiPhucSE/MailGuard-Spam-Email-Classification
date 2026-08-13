"""Load and run the TF-IDF + Logistic Regression/Naive Bayes web models."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib

from .preprocessing import prepare_legacy_text


class LegacySpamPredictor:
    """Expose both classifiers behind the response contract used by the web UI."""

    def __init__(self, vectorizer: Any, logistic_model: Any, naive_bayes_model: Any):
        self.vectorizer = vectorizer
        self.logistic_model = logistic_model
        self.naive_bayes_model = naive_bayes_model
        self._validate_feature_dimensions()

    @classmethod
    def load(cls, model_dir: str | Path) -> "LegacySpamPredictor":
        directory = Path(model_dir)
        return cls(
            vectorizer=joblib.load(directory / "tfidf_vectorizer.pkl"),
            logistic_model=joblib.load(directory / "logistic_spam_model.pkl"),
            naive_bayes_model=joblib.load(directory / "naive_bayes_spam_model.pkl"),
        )

    def _validate_feature_dimensions(self) -> None:
        feature_count = len(self.vectorizer.vocabulary_)
        for name, model in (
            ("logistic regression", self.logistic_model),
            ("naive bayes", self.naive_bayes_model),
        ):
            model_features = getattr(model, "n_features_in_", feature_count)
            if model_features != feature_count:
                raise ValueError(
                    f"{name} expects {model_features} features, "
                    f"but vectorizer provides {feature_count}"
                )

    def predict(self, raw_text: object) -> dict[str, object]:
        cleaned = prepare_legacy_text(raw_text)
        vector = self.vectorizer.transform([cleaned])

        lr_pred = int(self.logistic_model.predict(vector)[0])
        lr_prob = float(self.logistic_model.predict_proba(vector)[0][1])
        nb_pred = int(self.naive_bayes_model.predict(vector)[0])
        nb_prob = float(self.naive_bayes_model.predict_proba(vector)[0][1])

        return {
            "cleaned_text": cleaned[:300],
            "logistic_regression": {
                "label": "SPAM" if lr_pred == 1 else "HAM",
                "probability": round(lr_prob, 4),
            },
            "naive_bayes": {
                "label": "SPAM" if nb_pred == 1 else "HAM",
                "probability": round(nb_prob, 4),
            },
        }

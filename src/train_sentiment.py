"""Phase 2: Train and compare sentiment pipelines on train/val splits ONLY.

Run as a module from the repo root so pickled function paths stay stable:
    python -m src.train_sentiment

NOTE: data/processed/test.csv is intentionally NOT loaded here.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from src.text_utils import clean_tweet_text

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
VAL_PATH = ROOT / "data" / "processed" / "val.csv"
MODEL_OUT = ROOT / "models" / "sentiment_pipeline.joblib"
REPORT_OUT = ROOT / "reports" / "sentiment_val_metrics.json"

RANDOM_STATE = 42
LABELS = ["negative", "neutral", "positive"]
PROBE_SENTENCES = [
    "the flight was not good",
    "not happy at all",
    "What time does my flight leave?",
]


def build_candidates() -> dict[str, Pipeline]:
    """Return candidate scikit-learn Pipelines (fit strictly on train)."""
    vectorizer_kwargs = {
        "preprocessor": clean_tweet_text,
        "ngram_range": (1, 2),
        "min_df": 2,
        "max_features": 20000,
        "sublinear_tf": True,
        "token_pattern": r"(?u)\b\w+\b",
    }

    return {
        "baseline_unigram_stopwords": Pipeline(
            [
                (
                    "tfidf",
                    TfidfVectorizer(
                        max_features=5000,
                        ngram_range=(1, 1),
                        stop_words="english",
                    ),
                ),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "lr_negation_bigrams": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_kwargs)),
                (
                    "clf",
                    LogisticRegression(C=2.0, max_iter=1000, random_state=RANDOM_STATE),
                ),
            ]
        ),
        "lr_negation_bigrams_balanced": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_kwargs)),
                (
                    "clf",
                    LogisticRegression(
                        C=1.0,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "calibrated_linear_svc": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_kwargs)),
                (
                    "clf",
                    CalibratedClassifierCV(
                        LinearSVC(C=0.5, random_state=RANDOM_STATE),
                        cv=5,
                    ),
                ),
            ]
        ),
    }


def main() -> None:
    train_df = pd.read_csv(TRAIN_PATH)
    val_df = pd.read_csv(VAL_PATH)

    X_train, y_train = train_df["text"].astype(str), train_df["airline_sentiment"].astype(str)
    X_val, y_val = val_df["text"].astype(str), val_df["airline_sentiment"].astype(str)

    candidates = build_candidates()
    results: dict[str, dict] = {}
    fitted_models: dict[str, Pipeline] = {}

    print(f"Training {len(candidates)} sentiment pipelines on {len(X_train)} rows...")
    print(f"Evaluating strictly on validation set ({len(X_val)} rows). Test set untouched.\n")

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        preds = pipe.predict(X_val)
        acc = float(accuracy_score(y_val, preds))
        macro_f1 = float(f1_score(y_val, preds, average="macro"))
        report = classification_report(
            y_val, preds, labels=LABELS, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_val, preds, labels=LABELS).tolist()

        probe_out = []
        probe_probs = pipe.predict_proba(PROBE_SENTENCES)
        classes = list(pipe.classes_)
        for text, probs in zip(PROBE_SENTENCES, probe_probs):
            prob_map = {c: round(float(p), 4) for c, p in zip(classes, probs)}
            pred = max(prob_map, key=prob_map.get)
            probe_out.append({"text": text, "prediction": pred, "probabilities": prob_map})

        results[name] = {
            "val_accuracy": round(acc, 4),
            "val_macro_f1": round(macro_f1, 4),
            "classification_report": report,
            "confusion_matrix_labels": LABELS,
            "confusion_matrix": cm,
            "probe_predictions": probe_out,
        }

        print(f"--- {name} ---")
        print(f"  val_accuracy: {acc:.4f} | val_macro_f1: {macro_f1:.4f}")
        for p in probe_out:
            print(f"  probe: {p['text']!r} -> {p['prediction']} ({p['probabilities']})")
        print()

    winner_name = max(results, key=lambda k: results[k]["val_macro_f1"])
    winner_pipe = fitted_models[winner_name]

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(winner_pipe, MODEL_OUT)
    payload = {
        "random_state": RANDOM_STATE,
        "selection_metric": "val_macro_f1",
        "selected_model": winner_name,
        "train_rows": int(len(X_train)),
        "val_rows": int(len(X_val)),
        "candidates": results,
    }
    REPORT_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"Selected winner by val_macro_f1: {winner_name} "
        f"(val_macro_f1={results[winner_name]['val_macro_f1']:.4f}, "
        f"val_accuracy={results[winner_name]['val_accuracy']:.4f})"
    )
    print(f"Saved pipeline to {MODEL_OUT}")
    print(f"Saved validation report to {REPORT_OUT}")


if __name__ == "__main__":
    main()

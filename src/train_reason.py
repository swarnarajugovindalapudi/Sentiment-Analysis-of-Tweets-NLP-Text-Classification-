"""Phase 3: Train and compare complaint-reason pipelines on negative tweets.

Run as a module from the repo root:
    python -m src.train_reason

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

from src.reason_mapping import REASON_MERGE_MAP, TEAM_ROUTING_MAP, map_reason
from src.text_utils import clean_tweet_text

ROOT = Path(__file__).resolve().parent.parent
TRAIN_PATH = ROOT / "data" / "processed" / "train.csv"
VAL_PATH = ROOT / "data" / "processed" / "val.csv"
MODEL_OUT = ROOT / "models" / "reason_pipeline.joblib"
REPORT_OUT = ROOT / "reports" / "reason_val_metrics.json"

RANDOM_STATE = 42


def build_candidates() -> dict[str, Pipeline]:
    vectorizer_kwargs = {
        "preprocessor": clean_tweet_text,
        "ngram_range": (1, 2),
        "min_df": 2,
        "max_features": 20000,
        "sublinear_tf": True,
        "token_pattern": r"(?u)\b\w+\b",
    }
    return {
        "lr_reason_default": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_kwargs)),
                ("clf", LogisticRegression(C=2.0, max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        "lr_reason_balanced": Pipeline(
            [
                ("tfidf", TfidfVectorizer(**vectorizer_kwargs)),
                (
                    "clf",
                    LogisticRegression(
                        C=1.5,
                        class_weight="balanced",
                        max_iter=1000,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "calibrated_linear_svc_reason": Pipeline(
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


def load_negative(path: Path) -> tuple[pd.Series, pd.Series]:
    df = pd.read_csv(path)
    neg = df[(df["airline_sentiment"] == "negative") & (df["negativereason"].notna())].copy()
    neg["merged_reason"] = neg["negativereason"].map(map_reason)
    return neg["text"].astype(str), neg["merged_reason"].astype(str)


def main() -> None:
    X_train, y_train = load_negative(TRAIN_PATH)
    X_val, y_val = load_negative(VAL_PATH)
    labels = sorted(y_train.unique().tolist())

    train_counts = {k: int(v) for k, v in y_train.value_counts().to_dict().items()}
    val_counts = {k: int(v) for k, v in y_val.value_counts().to_dict().items()}

    candidates = build_candidates()
    results: dict[str, dict] = {}
    fitted_models: dict[str, Pipeline] = {}

    print(f"Training {len(candidates)} reason pipelines on {len(X_train)} negative train rows...")
    print(f"Merged class counts (train): {train_counts}\n")

    for name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted_models[name] = pipe

        preds = pipe.predict(X_val)
        acc = float(accuracy_score(y_val, preds))
        macro_f1 = float(f1_score(y_val, preds, average="macro"))
        report = classification_report(
            y_val, preds, labels=labels, output_dict=True, zero_division=0
        )
        cm = confusion_matrix(y_val, preds, labels=labels).tolist()

        results[name] = {
            "val_accuracy": round(acc, 4),
            "val_macro_f1": round(macro_f1, 4),
            "classification_report": report,
            "confusion_matrix_labels": labels,
            "confusion_matrix": cm,
        }
        print(f"--- {name} ---")
        print(f"  val_accuracy: {acc:.4f} | val_macro_f1: {macro_f1:.4f}\n")

    winner_name = max(results, key=lambda k: results[k]["val_macro_f1"])
    winner_pipe = fitted_models[winner_name]

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(winner_pipe, MODEL_OUT)
    payload = {
        "random_state": RANDOM_STATE,
        "selection_metric": "val_macro_f1",
        "selected_model": winner_name,
        "train_negative_rows": int(len(X_train)),
        "val_negative_rows": int(len(X_val)),
        "merged_classes": labels,
        "merge_map": REASON_MERGE_MAP,
        "team_routing_map": TEAM_ROUTING_MAP,
        "train_class_counts": train_counts,
        "val_class_counts": val_counts,
        "candidates": results,
    }
    REPORT_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(
        f"Selected winner by val_macro_f1: {winner_name} "
        f"(val_macro_f1={results[winner_name]['val_macro_f1']:.4f}, "
        f"val_accuracy={results[winner_name]['val_accuracy']:.4f})"
    )
    print(f"Saved reason pipeline to {MODEL_OUT}")
    print(f"Saved validation report to {REPORT_OUT}")


if __name__ == "__main__":
    main()

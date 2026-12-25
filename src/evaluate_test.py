"""Phase 6: One-time final evaluation on the untouched test split.

Run as a module from the repo root:
    python -m src.evaluate_test

Evaluates:
  1. models/sentiment_pipeline.joblib on all test.csv rows.
  2. models/reason_pipeline.joblib on negative test.csv rows (merged labels).
  3. src.triage (heuristic_v1) tier & human-review distributions on test.csv.

Writes reports/test_metrics.json.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score

from src.reason_mapping import map_reason
from src.triage import (
    PRIORITY_METHOD,
    REASON_REVIEW_THRESHOLD,
    SENTIMENT_REVIEW_THRESHOLD,
    triage_dataframe,
)

ROOT = Path(__file__).resolve().parent.parent
TEST_PATH = ROOT / "data" / "processed" / "test.csv"
SENTIMENT_MODEL_PATH = ROOT / "models" / "sentiment_pipeline.joblib"
REASON_MODEL_PATH = ROOT / "models" / "reason_pipeline.joblib"
REPORT_OUT = ROOT / "reports" / "test_metrics.json"

SENTIMENT_LABELS = ["negative", "neutral", "positive"]


def main() -> None:
    test_df = pd.read_csv(TEST_PATH)
    sentiment_pipe = joblib.load(SENTIMENT_MODEL_PATH)
    reason_pipe = joblib.load(REASON_MODEL_PATH)

    # 1. Sentiment evaluation
    X_test = test_df["text"].astype(str)
    y_sent = test_df["airline_sentiment"].astype(str)
    sent_preds = sentiment_pipe.predict(X_test)
    sent_report = classification_report(
        y_sent, sent_preds, labels=SENTIMENT_LABELS, output_dict=True, zero_division=0
    )
    sent_cm = confusion_matrix(y_sent, sent_preds, labels=SENTIMENT_LABELS).tolist()

    # 2. Reason evaluation (negative test rows only)
    neg_df = test_df[
        (test_df["airline_sentiment"] == "negative") & (test_df["negativereason"].notna())
    ].copy()
    neg_df["merged_reason"] = neg_df["negativereason"].map(map_reason)
    reason_labels = sorted(neg_df["merged_reason"].unique().tolist())
    reason_preds = reason_pipe.predict(neg_df["text"].astype(str))
    reason_report = classification_report(
        neg_df["merged_reason"].astype(str),
        reason_preds,
        labels=reason_labels,
        output_dict=True,
        zero_division=0,
    )
    reason_cm = confusion_matrix(
        neg_df["merged_reason"].astype(str), reason_preds, labels=reason_labels
    ).tolist()

    # 3. End-to-end triage heuristic summary
    triaged = triage_dataframe(test_df, sentiment_pipe, reason_pipe, text_col="text")
    tier_counts = {k: int(v) for k, v in triaged["priority_tier"].value_counts().to_dict().items()}
    team_counts = {k: int(v) for k, v in triaged["owner_team"].value_counts().to_dict().items()}
    review_count = int(triaged["needs_human_review"].sum())

    payload = {
        "test_rows": int(len(test_df)),
        "sentiment": {
            "accuracy": round(float(accuracy_score(y_sent, sent_preds)), 4),
            "macro_f1": round(float(f1_score(y_sent, sent_preds, average="macro")), 4),
            "weighted_f1": round(float(f1_score(y_sent, sent_preds, average="weighted")), 4),
            "labels": SENTIMENT_LABELS,
            "classification_report": sent_report,
            "confusion_matrix": sent_cm,
        },
        "reason": {
            "negative_test_rows": int(len(neg_df)),
            "accuracy": round(float(accuracy_score(neg_df["merged_reason"], reason_preds)), 4),
            "macro_f1": round(float(f1_score(neg_df["merged_reason"], reason_preds, average="macro")), 4),
            "weighted_f1": round(float(f1_score(neg_df["merged_reason"], reason_preds, average="weighted")), 4),
            "labels": reason_labels,
            "classification_report": reason_report,
            "confusion_matrix": reason_cm,
        },
        "triage_heuristic": {
            "priority_method": PRIORITY_METHOD,
            "note": "Rule-based heuristic, not a learned ground-truth urgency label.",
            "thresholds": {
                "sentiment_review_threshold": SENTIMENT_REVIEW_THRESHOLD,
                "reason_review_threshold": REASON_REVIEW_THRESHOLD,
            },
            "priority_tier_counts": tier_counts,
            "owner_team_counts": team_counts,
            "needs_human_review_count": review_count,
            "needs_human_review_rate": round(review_count / len(triaged), 4),
        },
    }

    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print(f"=== FINAL TEST EVALUATION ({len(test_df)} rows) ===")
    print(
        f"Sentiment -> accuracy: {payload['sentiment']['accuracy']:.4f} | "
        f"macro_f1: {payload['sentiment']['macro_f1']:.4f} | "
        f"weighted_f1: {payload['sentiment']['weighted_f1']:.4f}"
    )
    print(
        f"Reason ({len(neg_df)} neg rows) -> accuracy: {payload['reason']['accuracy']:.4f} | "
        f"macro_f1: {payload['reason']['macro_f1']:.4f} | "
        f"weighted_f1: {payload['reason']['weighted_f1']:.4f}"
    )
    print(f"Triage tiers ({PRIORITY_METHOD}): {tier_counts}")
    print(
        f"Human review queue: {review_count} / {len(triaged)} "
        f"({payload['triage_heuristic']['needs_human_review_rate']:.1%})"
    )
    print(f"Saved report to {REPORT_OUT}")


if __name__ == "__main__":
    main()

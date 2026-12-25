"""Phase 1: Data audit, PII removal, deduplication, and stratified split.

Reads data/Tweets.csv, drops PII/location columns, handles exact duplicate
texts deterministically, creates a 70/15/15 stratified train/val/test split
with a fixed seed, and writes:
  - data/processed/train.csv
  - data/processed/val.csv
  - data/processed/test.csv
  - reports/data_audit.json

NOTE: data/processed/test.csv is written here and must NOT be used for
modeling decisions or hyperparameter tuning. It is reserved for final
evaluation in Phase 6.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = ROOT / "data" / "Tweets.csv"
PROCESSED_DIR = ROOT / "data" / "processed"
REPORT_PATH = ROOT / "reports" / "data_audit.json"

RANDOM_STATE = 42
PII_COLUMNS = ["name", "tweet_coord", "tweet_location", "user_timezone"]
# Keep only columns needed for modeling, triage analytics, and error analysis.
KEEP_COLUMNS = [
    "tweet_id",
    "airline",
    "airline_sentiment",
    "airline_sentiment_confidence",
    "negativereason",
    "negativereason_confidence",
    "retweet_count",
    "text",
    "tweet_created",
]


def main() -> None:
    df_raw = pd.read_csv(RAW_DATA_PATH)

    raw_rows = int(len(df_raw))
    raw_cols = list(df_raw.columns)
    raw_sentiment_counts = df_raw["airline_sentiment"].value_counts().to_dict()
    raw_airline_counts = df_raw["airline"].value_counts().to_dict()
    raw_neg_reason_counts = (
        df_raw.loc[df_raw["airline_sentiment"] == "negative", "negativereason"]
        .value_counts(dropna=False)
        .to_dict()
    )
    date_min = str(df_raw["tweet_created"].min())
    date_max = str(df_raw["tweet_created"].max())

    # 1. Drop PII / location fields.
    dropped_pii = [c for c in PII_COLUMNS if c in df_raw.columns]
    df = df_raw[KEEP_COLUMNS].copy()

    # 2. Audit and remove exact duplicate texts.
    dup_mask_all = df["text"].duplicated(keep=False)
    rows_in_duplicate_groups = int(dup_mask_all.sum())
    extra_duplicate_rows = int(df["text"].duplicated(keep="first").sum())

    label_counts_per_text = df.groupby("text")["airline_sentiment"].nunique()
    conflicting_texts = set(label_counts_per_text[label_counts_per_text > 1].index)
    conflicting_rows_dropped = int(df["text"].isin(conflicting_texts).sum())

    # Drop conflicting exact duplicates entirely so noisy contradictions don't bias training.
    df = df[~df["text"].isin(conflicting_texts)].copy()

    # For agreeing duplicates, keep the row with the highest confidence (tie-break by tweet_id).
    df = df.sort_values(
        by=["airline_sentiment_confidence", "tweet_id"],
        ascending=[False, True],
    )
    rows_before_dedup = len(df)
    df = df.drop_duplicates(subset=["text"], keep="first").copy()
    agreeing_duplicates_dropped = int(rows_before_dedup - len(df))

    # Restore deterministic row order by tweet_id before splitting.
    df = df.sort_values("tweet_id").reset_index(drop=True)

    # 3. Stratified 70% train / 15% val / 15% test split.
    train_df, temp_df = train_test_split(
        df,
        test_size=0.30,
        stratify=df["airline_sentiment"],
        random_state=RANDOM_STATE,
    )
    val_df, test_df = train_test_split(
        temp_df,
        test_size=0.50,
        stratify=temp_df["airline_sentiment"],
        random_state=RANDOM_STATE,
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_PATH.parent.mkdir(parents=True, exist_ok=True)

    train_df.to_csv(PROCESSED_DIR / "train.csv", index=False)
    val_df.to_csv(PROCESSED_DIR / "val.csv", index=False)
    test_df.to_csv(PROCESSED_DIR / "test.csv", index=False)

    # Sanity check: zero exact text overlap between splits.
    train_texts = set(train_df["text"])
    val_texts = set(val_df["text"])
    test_texts = set(test_df["text"])

    audit = {
        "random_state": RANDOM_STATE,
        "raw": {
            "rows": raw_rows,
            "columns": raw_cols,
            "date_min": date_min,
            "date_max": date_max,
            "sentiment_counts": {k: int(v) for k, v in raw_sentiment_counts.items()},
            "airline_counts": {k: int(v) for k, v in raw_airline_counts.items()},
            "negative_reason_counts": {
                str(k): int(v) for k, v in raw_neg_reason_counts.items()
            },
        },
        "privacy": {
            "dropped_pii_columns": dropped_pii,
            "kept_columns": KEEP_COLUMNS,
        },
        "deduplication": {
            "rows_in_duplicate_text_groups": rows_in_duplicate_groups,
            "extra_duplicate_rows_raw": extra_duplicate_rows,
            "conflicting_unique_texts": len(conflicting_texts),
            "conflicting_rows_dropped": conflicting_rows_dropped,
            "agreeing_duplicate_rows_dropped": agreeing_duplicates_dropped,
            "clean_rows_total": int(len(df)),
        },
        "splits": {
            "train": {
                "rows": int(len(train_df)),
                "sentiment_counts": {
                    k: int(v)
                    for k, v in train_df["airline_sentiment"].value_counts().to_dict().items()
                },
            },
            "val": {
                "rows": int(len(val_df)),
                "sentiment_counts": {
                    k: int(v)
                    for k, v in val_df["airline_sentiment"].value_counts().to_dict().items()
                },
            },
            "test": {
                "rows": int(len(test_df)),
                "sentiment_counts": {
                    k: int(v)
                    for k, v in test_df["airline_sentiment"].value_counts().to_dict().items()
                },
            },
            "overlap_train_val": len(train_texts & val_texts),
            "overlap_train_test": len(train_texts & test_texts),
            "overlap_val_test": len(val_texts & test_texts),
        },
        "train_negative_reason_counts": {
            str(k): int(v)
            for k, v in train_df.loc[
                train_df["airline_sentiment"] == "negative", "negativereason"
            ]
            .value_counts(dropna=False)
            .to_dict()
            .items()
        },
    }

    REPORT_PATH.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print(f"Raw rows: {raw_rows}")
    print(f"Dropped PII columns: {dropped_pii}")
    print(
        f"Duplicates -> conflicting texts: {len(conflicting_texts)} "
        f"({conflicting_rows_dropped} rows dropped), "
        f"agreeing duplicates dropped: {agreeing_duplicates_dropped}"
    )
    print(f"Clean rows: {len(df)}")
    print(f"Split sizes -> train: {len(train_df)}, val: {len(val_df)}, test: {len(test_df)}")
    print(
        f"Text overlaps -> train/val: {audit['splits']['overlap_train_val']}, "
        f"train/test: {audit['splits']['overlap_train_test']}, "
        f"val/test: {audit['splits']['overlap_val_test']}"
    )
    print(f"Wrote splits to {PROCESSED_DIR} and audit report to {REPORT_PATH}")


if __name__ == "__main__":
    main()

"""Airline Complaint Triage — Streamlit App (Phase 5).

Run from the repository root:
    streamlit run src/app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import joblib
import pandas as pd
import streamlit as st

from src.triage import (
    PRIORITY_METHOD,
    REASON_REVIEW_THRESHOLD,
    SENTIMENT_MODEL_PATH,
    SENTIMENT_REVIEW_THRESHOLD,
    REASON_MODEL_PATH,
    VAL_PATH,
    triage_dataframe,
)

st.set_page_config(page_title="Airline Complaint Triage", page_icon="✈️", layout="wide")


@st.cache_resource
def load_models():
    sentiment_pipe = joblib.load(SENTIMENT_MODEL_PATH)
    reason_pipe = joblib.load(REASON_MODEL_PATH)
    return sentiment_pipe, reason_pipe


def apply_review_thresholds(df: pd.DataFrame, sent_thresh: float, reason_thresh: float) -> pd.DataFrame:
    """Recompute human-review flags using live sidebar confidence thresholds."""
    out = df.copy()
    flags = []
    whys = []
    for row in out.itertuples(index=False):
        reasons = []
        if row.sentiment_confidence < sent_thresh:
            reasons.append(f"low sentiment conf ({row.sentiment_confidence:.2f} < {sent_thresh:.2f})")
        if row.sentiment == "negative":
            if pd.notna(row.reason_confidence) and row.reason_confidence < reason_thresh:
                reasons.append(f"low reason conf ({row.reason_confidence:.2f} < {reason_thresh:.2f})")
            if row.reason == "Unspecified / Can't Tell":
                reasons.append("reason is Unspecified / Can't Tell")
        flags.append(len(reasons) > 0)
        whys.append("; ".join(reasons))
    out["needs_human_review"] = flags
    out["review_reason"] = whys
    return out


st.title("Airline Complaint Triage")
st.caption(
    f"Decide which airline messages need action first, why, and which team should handle them. "
    f"Priority scores use **{PRIORITY_METHOD}** (a transparent rule-based heuristic, not a learned truth). "
    f"Dataset license: CC BY-NC-SA 4.0 (CrowdFlower / Figure Eight via Kaggle)."
)

sentiment_pipe, reason_pipe = load_models()

with st.sidebar:
    st.header("Review Gate Settings")
    sent_thresh = st.slider(
        "Sentiment confidence threshold",
        min_value=0.30,
        max_value=0.95,
        value=float(SENTIMENT_REVIEW_THRESHOLD),
        step=0.05,
        help="Messages below this sentiment confidence are routed to human review.",
    )
    reason_thresh = st.slider(
        "Reason confidence threshold",
        min_value=0.20,
        max_value=0.90,
        value=float(REASON_REVIEW_THRESHOLD),
        step=0.05,
        help="Negative messages below this reason confidence are routed to human review.",
    )
    st.divider()
    st.markdown(
        "**Heuristic rule (`heuristic_v1`):**\n"
        "- Base severity by complaint reason (0–45)\n"
        "- Scaled negative sentiment confidence (+0–25)\n"
        "- Repeat wording (+15) & churn/legal wording (+15)"
    )

tab_single, tab_batch, tab_review, tab_analytics = st.tabs(
    ["Single Message", "Batch Queue", "Human Review Queue", "Analytics"]
)

# ---------------------------------------------------------------------------
# Tab 1: Single Message Triage
# ---------------------------------------------------------------------------
with tab_single:
    st.subheader("Triage a single message")
    examples = [
        "My flight was cancelled again and I need a refund! Never flying with you.",
        "the flight was not good",
        "not happy at all",
        "What time does my flight leave?",
        "Thanks for getting us in early today, great crew!",
    ]
    selected_example = st.selectbox("Quick example (optional):", [""] + examples)
    user_text = st.text_area(
        "Customer message:",
        value=selected_example,
        height=90,
        placeholder="Paste an airline tweet or customer message...",
    )

    if st.button("Triage Message", type="primary"):
        if not user_text.strip():
            st.warning("Please enter a message first.")
        else:
            single_df = pd.DataFrame({"text": [user_text.strip()]})
            res = triage_dataframe(single_df, sentiment_pipe, reason_pipe, text_col="text")
            res = apply_review_thresholds(res, sent_thresh, reason_thresh)
            row = res.iloc[0]

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Sentiment", row["sentiment"].upper(), f"{row['sentiment_confidence']:.1%} conf")
            c2.metric("Priority Tier", row["priority_tier"], f"Score {row['priority_score']}/100")
            c3.metric("Complaint Reason", row["reason"], f"{row['reason_confidence']:.1%} conf" if pd.notna(row["reason_confidence"]) else "N/A")
            c4.metric("Owner Team", row["owner_team"])

            st.info(f"**Why this score:** {row['priority_explanation']}")
            if row["needs_human_review"]:
                st.warning(f"**Flagged for Human Review:** {row['review_reason']}")
            else:
                st.success("Confident prediction — eligible for automated queue routing.")

# ---------------------------------------------------------------------------
# Shared Batch Data Loader (for Tabs 2, 3, and 4)
# ---------------------------------------------------------------------------
with tab_batch:
    st.subheader("Batch CSV Upload & Ranked Queue")
    uploaded = st.file_uploader(
        "Upload a CSV containing a `text` column (optional: `airline` column)",
        type=["csv"],
    )
    use_sample = st.checkbox(
        "Use bundled validation sample (`data/processed/val.csv`, 2,160 rows — never `test.csv`)",
        value=(uploaded is None),
    )

    raw_batch = None
    if uploaded is not None:
        raw_batch = pd.read_csv(uploaded)
        if "text" not in raw_batch.columns:
            st.error("Uploaded CSV must contain a `text` column.")
            raw_batch = None
    elif use_sample and VAL_PATH.exists():
        raw_batch = pd.read_csv(VAL_PATH)

    triaged_batch = None
    if raw_batch is not None:
        with st.spinner(f"Triaging {len(raw_batch):,} messages..."):
            triaged_batch = triage_dataframe(raw_batch, sentiment_pipe, reason_pipe, text_col="text")
            triaged_batch = apply_review_thresholds(triaged_batch, sent_thresh, reason_thresh)
            triaged_batch = triaged_batch.sort_values("priority_score", ascending=False).reset_index(drop=True)

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Messages", f"{len(triaged_batch):,}")
        k2.metric("P1 - Urgent", f"{(triaged_batch['priority_tier'] == 'P1 - Urgent').sum():,}")
        k3.metric("P2 - High", f"{(triaged_batch['priority_tier'] == 'P2 - High').sum():,}")
        review_n = int(triaged_batch["needs_human_review"].sum())
        k4.metric("Needs Human Review", f"{review_n:,}", f"{review_n / len(triaged_batch):.1%}")

        f1, f2, f3 = st.columns(3)
        tiers = sorted(triaged_batch["priority_tier"].unique().tolist())
        sel_tiers = f1.multiselect("Priority Tier", tiers, default=tiers)
        teams = sorted(triaged_batch["owner_team"].unique().tolist())
        sel_teams = f2.multiselect("Owner Team", teams, default=teams)
        if "airline" in triaged_batch.columns:
            airlines = sorted(triaged_batch["airline"].dropna().unique().tolist())
            sel_airlines = f3.multiselect("Airline", airlines, default=airlines)
        else:
            sel_airlines = None

        filtered = triaged_batch[
            triaged_batch["priority_tier"].isin(sel_tiers)
            & triaged_batch["owner_team"].isin(sel_teams)
        ]
        if sel_airlines is not None:
            filtered = filtered[filtered["airline"].isin(sel_airlines)]

        display_cols = [
            c
            for c in [
                "priority_score",
                "priority_tier",
                "sentiment",
                "sentiment_confidence",
                "reason",
                "reason_confidence",
                "owner_team",
                "needs_human_review",
                "airline",
                "text",
                "priority_explanation",
            ]
            if c in filtered.columns
        ]
        st.dataframe(filtered[display_cols], use_container_width=True, height=420)
        st.download_button(
            "Download Ranked Queue CSV",
            data=filtered[display_cols].to_csv(index=False).encode("utf-8"),
            file_name="airline_triage_queue.csv",
            mime="text/csv",
        )
    else:
        st.info("Upload a CSV or enable the bundled validation sample to view the ranked queue.")

# ---------------------------------------------------------------------------
# Tab 3: Human Review Queue
# ---------------------------------------------------------------------------
with tab_review:
    st.subheader("Human Review Queue (Low-Confidence & Unspecified)")
    if triaged_batch is None:
        st.info("Load a batch in the **Batch Queue** tab first.")
    else:
        review_df = triaged_batch[triaged_batch["needs_human_review"]].copy()
        st.write(
            f"**{len(review_df):,}** of **{len(triaged_batch):,}** messages "
            f"(**{len(review_df) / len(triaged_batch):.1%}**) are flagged using "
            f"sentiment `< {sent_thresh:.2f}` or reason `< {reason_thresh:.2f}` "
            f"or reason `Unspecified / Can't Tell`."
        )
        review_cols = [
            c
            for c in [
                "priority_score",
                "sentiment",
                "sentiment_confidence",
                "reason",
                "reason_confidence",
                "review_reason",
                "owner_team",
                "airline",
                "text",
            ]
            if c in review_df.columns
        ]
        st.dataframe(review_df[review_cols], use_container_width=True, height=440)

# ---------------------------------------------------------------------------
# Tab 4: Analytics by Airline & Reason
# ---------------------------------------------------------------------------
with tab_analytics:
    st.subheader("Analytics by Airline, Reason & Owner Team")
    if triaged_batch is None:
        st.info("Load a batch in the **Batch Queue** tab first.")
    else:
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Messages by Sentiment**")
            st.bar_chart(triaged_batch["sentiment"].value_counts())
        with c2:
            st.markdown("**Predicted Messages by Owner Team**")
            st.bar_chart(triaged_batch["owner_team"].value_counts())

        neg_only = triaged_batch[triaged_batch["sentiment"] == "negative"]
        c3, c4 = st.columns(2)
        with c3:
            st.markdown("**Negative Complaints by Reason**")
            if len(neg_only) > 0:
                st.bar_chart(neg_only["reason"].value_counts())
            else:
                st.write("No negative messages in this batch.")
        with c4:
            st.markdown("**Priority Tier Distribution (`heuristic_v1`)**")
            st.bar_chart(triaged_batch["priority_tier"].value_counts())

        if "airline" in triaged_batch.columns:
            st.markdown("**Airline × Sentiment Breakdown**")
            airline_sent = pd.crosstab(triaged_batch["airline"], triaged_batch["sentiment"])
            st.bar_chart(airline_sent)

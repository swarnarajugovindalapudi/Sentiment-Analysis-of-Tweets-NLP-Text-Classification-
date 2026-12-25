"""Phase 4: Transparent priority-scoring heuristic and human-review routing.

IMPORTANT: Priority scores are produced by an explicit, documented rule
("heuristic_v1") — NOT a learned ground-truth urgency label. Every score
includes a human-readable breakdown explaining why it got that score.

Run directly to verify on val.csv and write reports/triage_val_summary.json:
    python -m src.triage
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import joblib
import pandas as pd

from src.reason_mapping import get_owner_team

ROOT = Path(__file__).resolve().parent.parent
SENTIMENT_MODEL_PATH = ROOT / "models" / "sentiment_pipeline.joblib"
REASON_MODEL_PATH = ROOT / "models" / "reason_pipeline.joblib"
VAL_PATH = ROOT / "data" / "processed" / "val.csv"
REPORT_OUT = ROOT / "reports" / "triage_val_summary.json"

PRIORITY_METHOD = "heuristic_v1"

# Human-review thresholds (confidence gating)
SENTIMENT_REVIEW_THRESHOLD = 0.60
REASON_REVIEW_THRESHOLD = 0.45

# Base severity points (0-45) — documented heuristic, not learned truth.
REASON_SEVERITY: dict[str, int] = {
    "Cancelled Flight": 45,
    "Baggage Issues": 40,
    "Late Flight": 32,
    "Flight Booking Problems": 30,
    "Flight Attendant Complaints": 28,
    "Customer Service & Lines": 25,
    "Bad Flight": 22,
    "Unspecified / Can't Tell": 18,
}

REPEAT_PATTERNS: list[str] = [
    r"\bagain\b",
    r"\bsecond time\b",
    r"\b2nd time\b",
    r"\bthird time\b",
    r"\bstill waiting\b",
    r"\bover \d+ (?:hr|hour|hours)\b",
    r"\b\d+ hours\b",
    r"\bmultiple times\b",
    r"\bevery time\b",
]

CHURN_PATTERNS: list[str] = [
    r"\bnever fly\b",
    r"\bnever flying\b",
    r"\blast time\b",
    r"\bswitch(?:ing)? to\b",
    r"\bcancel(?:led|ing|ed)? my\b",
    r"\brefund\b",
    r"\bcomplaint\b",
    r"\blawyer\b",
    r"\bdot\b",
    r"\bfile a\b",
]

_REPEAT_RE = re.compile("|".join(REPEAT_PATTERNS), flags=re.IGNORECASE)
_CHURN_RE = re.compile("|".join(CHURN_PATTERNS), flags=re.IGNORECASE)


def _matched_phrases(text: str, regex: re.Pattern[str]) -> list[str]:
    return sorted({m.group(0).lower() for m in regex.finditer(str(text))})


def _priority_tier(score: int) -> str:
    if score >= 70:
        return "P1 - Urgent"
    if score >= 45:
        return "P2 - High"
    if score >= 20:
        return "P3 - Normal"
    return "P4 - Low"


def score_priority(
    text: str,
    sentiment: str,
    sentiment_conf: float,
    reason: str | None,
) -> tuple[int, str, str]:
    """Return (score_0_100, tier, explanation) using heuristic_v1."""
    parts: list[str] = []
    score = 0.0

    if sentiment == "negative":
        base = REASON_SEVERITY.get(reason or "Unspecified / Can't Tell", 18)
        conf_boost = round(25.0 * sentiment_conf, 1)
        score += base + conf_boost
        parts.append(f"reason base={base} ({reason})")
        parts.append(f"neg confidence=+{conf_boost}")
    elif sentiment == "neutral":
        score += 5
        parts.append("neutral base=5")
    else:
        parts.append("positive base=0")

    repeat_hits = _matched_phrases(text, _REPEAT_RE)
    churn_hits = _matched_phrases(text, _CHURN_RE)
    escalation_boost = 0
    if repeat_hits:
        escalation_boost += 15
        parts.append(f"repeat signal=+15 ({', '.join(repeat_hits)})")
    if churn_hits:
        escalation_boost += 15
        parts.append(f"churn/legal signal=+15 ({', '.join(churn_hits)})")
    escalation_boost = min(escalation_boost, 30)
    score += escalation_boost

    final_score = int(max(0, min(100, round(score))))
    explanation = f"[{PRIORITY_METHOD}] " + "; ".join(parts)
    return final_score, _priority_tier(final_score), explanation


def review_flags(
    sentiment: str,
    sentiment_conf: float,
    reason: str | None,
    reason_conf: float | None,
) -> tuple[bool, list[str]]:
    """Determine whether a message needs human review and list the reasons."""
    reasons: list[str] = []
    if sentiment_conf < SENTIMENT_REVIEW_THRESHOLD:
        reasons.append(f"low sentiment confidence ({sentiment_conf:.2f} < {SENTIMENT_REVIEW_THRESHOLD:.2f})")
    if sentiment == "negative":
        if reason_conf is not None and reason_conf < REASON_REVIEW_THRESHOLD:
            reasons.append(f"low reason confidence ({reason_conf:.2f} < {REASON_REVIEW_THRESHOLD:.2f})")
        if reason == "Unspecified / Can't Tell":
            reasons.append("reason is Unspecified / Can't Tell")
    return (len(reasons) > 0), reasons


def triage_dataframe(
    df: pd.DataFrame,
    sentiment_pipe,
    reason_pipe,
    text_col: str = "text",
) -> pd.DataFrame:
    """Run full triage pipeline over a DataFrame containing a text column."""
    texts = df[text_col].astype(str).tolist()
    sent_classes = list(sentiment_pipe.classes_)
    sent_probs_all = sentiment_pipe.predict_proba(texts)

    sentiments: list[str] = []
    sent_confs: list[float] = []
    for probs in sent_probs_all:
        idx = int(probs.argmax())
        sentiments.append(str(sent_classes[idx]))
        sent_confs.append(float(probs[idx]))

    neg_indices = [i for i, s in enumerate(sentiments) if s == "negative"]
    reasons: list[str] = ["N/A"] * len(texts)
    reason_confs: list[float | None] = [None] * len(texts)
    owner_teams: list[str] = ["No Action / Monitor"] * len(texts)

    if neg_indices:
        neg_texts = [texts[i] for i in neg_indices]
        reason_classes = list(reason_pipe.classes_)
        reason_probs_all = reason_pipe.predict_proba(neg_texts)
        for pos, row_idx in enumerate(neg_indices):
            probs = reason_probs_all[pos]
            idx = int(probs.argmax())
            pred_reason = str(reason_classes[idx])
            reasons[row_idx] = pred_reason
            reason_confs[row_idx] = float(probs[idx])
            owner_teams[row_idx] = get_owner_team(pred_reason)

    scores, tiers, explanations, needs_review, review_why = [], [], [], [], []
    for i, text in enumerate(texts):
        s_val = sentiments[i]
        s_conf = sent_confs[i]
        r_val = reasons[i] if s_val == "negative" else None
        r_conf = reason_confs[i]
        sc, tr, exp = score_priority(text, s_val, s_conf, r_val)
        flag, why = review_flags(s_val, s_conf, r_val, r_conf)
        scores.append(sc)
        tiers.append(tr)
        explanations.append(exp)
        needs_review.append(flag)
        review_why.append("; ".join(why) if why else "")

    out = df.copy()
    out["sentiment"] = sentiments
    out["sentiment_confidence"] = [round(c, 4) for c in sent_confs]
    out["reason"] = reasons
    out["reason_confidence"] = [round(c, 4) if c is not None else None for c in reason_confs]
    out["owner_team"] = owner_teams
    out["priority_score"] = scores
    out["priority_tier"] = tiers
    out["priority_method"] = PRIORITY_METHOD
    out["priority_explanation"] = explanations
    out["needs_human_review"] = needs_review
    out["review_reason"] = review_why
    return out


def main() -> None:
    sentiment_pipe = joblib.load(SENTIMENT_MODEL_PATH)
    reason_pipe = joblib.load(REASON_MODEL_PATH)
    val_df = pd.read_csv(VAL_PATH)

    triaged = triage_dataframe(val_df, sentiment_pipe, reason_pipe, text_col="text")
    tier_counts = {k: int(v) for k, v in triaged["priority_tier"].value_counts().to_dict().items()}
    review_count = int(triaged["needs_human_review"].sum())
    review_rate = round(review_count / len(triaged), 4)
    team_counts = {k: int(v) for k, v in triaged["owner_team"].value_counts().to_dict().items()}

    summary = {
        "priority_method": PRIORITY_METHOD,
        "note": "Priority score is a transparent rule-based heuristic, not a learned ground-truth label.",
        "thresholds": {
            "sentiment_review_threshold": SENTIMENT_REVIEW_THRESHOLD,
            "reason_review_threshold": REASON_REVIEW_THRESHOLD,
        },
        "val_rows": int(len(triaged)),
        "priority_tier_counts": tier_counts,
        "needs_human_review_count": review_count,
        "needs_human_review_rate": review_rate,
        "owner_team_counts": team_counts,
    }
    REPORT_OUT.parent.mkdir(parents=True, exist_ok=True)
    REPORT_OUT.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"Triaged {len(triaged)} validation rows using {PRIORITY_METHOD}.")
    print(f"Priority tiers: {tier_counts}")
    print(f"Human review queue: {review_count} / {len(triaged)} ({review_rate:.1%})")
    print(f"Saved summary to {REPORT_OUT}")


if __name__ == "__main__":
    main()

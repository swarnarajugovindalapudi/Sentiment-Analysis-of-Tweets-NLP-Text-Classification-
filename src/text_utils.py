"""Lightweight, NLTK-free text cleaning utilities for airline tweets.

Designed to:
- Strip URLs and @mentions (privacy & noise reduction).
- Keep negation signal intact (e.g., "don't" -> "do not", "not", "never").
- Preserve question marks as a dedicated token ("qmark") so question tweets
  remain distinguishable from complaints.
"""

from __future__ import annotations

import re

_URL_RE = re.compile(r"http\S+|www\.\S+", flags=re.IGNORECASE)
_MENTION_RE = re.compile(r"@\w+")
_HASHTAG_SYMBOL_RE = re.compile(r"#(\w+)")
_SMART_APOS_RE = re.compile(r"[\u2018\u2019`]")
_NON_WORD_RE = re.compile(r"[^\w\s?]")
_WHITESPACE_RE = re.compile(r"\s+")

# Common English negation contractions expanded before punctuation stripping.
_NEGATION_CONTRACTIONS = [
    (re.compile(r"\bcan't\b", re.IGNORECASE), "can not"),
    (re.compile(r"\bwon't\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bshan't\b", re.IGNORECASE), "shall not"),
    (re.compile(r"\bain't\b", re.IGNORECASE), "is not"),
    (re.compile(r"(\w+)n't\b", re.IGNORECASE), r"\1 not"),
]


def clean_tweet_text(text: str) -> str:
    """Clean a single tweet while preserving negations and question signal."""
    s = str(text)
    s = _SMART_APOS_RE.sub("'", s)
    s = _URL_RE.sub(" ", s)
    s = _MENTION_RE.sub(" ", s)
    s = _HASHTAG_SYMBOL_RE.sub(r"\1", s)
    s = s.lower()

    for pattern, repl in _NEGATION_CONTRACTIONS:
        s = pattern.sub(repl, s)

    s = _NON_WORD_RE.sub(" ", s)
    s = s.replace("?", " qmark ")
    s = _WHITESPACE_RE.sub(" ", s).strip()
    return s

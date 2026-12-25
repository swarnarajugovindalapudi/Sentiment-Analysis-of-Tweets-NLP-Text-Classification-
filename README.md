# Airline Complaint Triage

[![Streamlit App](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://swarna-raju-sentiment-ai.streamlit.app/)

**Live Application:** [https://swarna-raju-sentiment-ai.streamlit.app/](https://swarna-raju-sentiment-ai.streamlit.app/)

An end-to-end NLP triage tool that helps an airline support team decide **which customer messages need action first, why, and which team should handle them**.

Built on the **Twitter US Airline Sentiment** dataset (February 2015, 6 US airlines). Every number in this README comes directly from the scripts and JSON reports in this repository (`reports/`).

## What It Does
1. **Sentiment classification** (`negative` / `neutral` / `positive`) using a scikit-learn `Pipeline` that keeps negations (`not`, `no`, `never`, expanded `n't`) and question cues (`?` → `qmark`) instead of stripping them with stopwords.
2. **Complaint-reason classification** for negative messages across **8 merged categories**, mapped to owner teams (`Customer Support`, `Flight Operations`, `Rebooking & Disruptions`, `Baggage Claims`, `Reservations & Billing`, `In-Flight Quality`, `Cabin Crew Relations`, `General Triage`).
3. **Priority scoring (`heuristic_v1`)**: a **transparent, rule-based heuristic (not a learned truth)** combining reason severity (0–45), scaled negative sentiment confidence (+0–25), repeat-issue wording (+15), and churn/legal wording (+15). Every score includes its exact explanation.
4. **Human review queue** for low-confidence predictions (`sentiment_confidence < 0.60`, `reason_confidence < 0.45`, or reason `Unspecified / Can't Tell`), with live threshold sliders in the UI.
5. **Streamlit app (`src/app.py`)** supporting single-message triage, batch CSV upload & ranked queue export, human review queue filtering, and analytics by airline, reason, and owner team.

## Project Structure
```text
├── data/
│   ├── Tweets.csv                    # Raw source data (CC BY-NC-SA 4.0)
│   └── processed/                    # Clean PII-free train/val/test splits
├── models/
│   ├── sentiment_pipeline.joblib     # Final sentiment pipeline
│   └── reason_pipeline.joblib        # Final complaint-reason pipeline
├── notebooks/
│   └── 01_data_exploration.ipynb     # Original exploratory notebook (legacy; superseded by src/)
├── reports/
│   ├── data_audit.json               # Split & deduplication counts
│   ├── sentiment_val_metrics.json    # Validation comparison for sentiment models
│   ├── reason_val_metrics.json       # Validation comparison for reason models
│   ├── triage_val_summary.json       # Heuristic & review-queue summary on val.csv
│   └── test_metrics.json             # Final one-time evaluation on test.csv
├── src/
│   ├── app.py                        # Streamlit triage dashboard
│   ├── prepare_data.py               # PII removal, dedup, stratified split
│   ├── text_utils.py                 # Negation-preserving text cleaner
│   ├── reason_mapping.py             # Merged reason & owner-team map
│   ├── train_sentiment.py            # Sentiment training & val comparison
│   ├── train_reason.py               # Reason training & val comparison
│   ├── triage.py                     # Heuristic priority & review gate
│   └── evaluate_test.py              # One-time final test evaluation
├── DATA_LICENSE.md                   # Dataset attribution (CC BY-NC-SA 4.0)
├── LICENSE                           # Code license (MIT)
├── README.md                         # Project documentation
└── requirements.txt                  # Pinned Python dependencies
```

## Data Preparation & Privacy (`src/prepare_data.py`)
Source: `data/Tweets.csv` — **14,640 rows** (`2015-02-16` to `2015-02-24`). See [DATA_LICENSE.md](DATA_LICENSE.md) for **CC BY-NC-SA 4.0** attribution.
- Dropped PII/location columns from processed splits: `name`, `tweet_coord`, `tweet_location`, `user_timezone`.
- Deduplicated exact duplicate `text` rows before splitting:
  - **25** conflicting unique texts (**57** rows dropped).
  - **181** agreeing duplicate rows dropped (kept highest `airline_sentiment_confidence`).
  - **14,402** clean rows total.
- Stratified **70% / 15% / 15%** split (`random_state=42`) with **0** exact text overlaps between splits:
  - `data/processed/train.csv`: **10,081** rows
  - `data/processed/val.csv`: **2,160** rows
  - `data/processed/test.csv`: **2,161** rows (locked until final evaluation)

## Rare-Class Merge (`src/reason_mapping.py`)
Justified using `train.csv` counts (`6,355` negative rows) and support-desk ownership:
- `Lost Luggage` (523) + `Damaged Luggage` (56) → **`Baggage Issues`** (579) → *Baggage Claims*
- `Customer Service Issue` (2,034) + `longlines` (115) → **`Customer Service & Lines`** (2,149) → *Customer Support*

## Validation Results (`reports/*_val_metrics.json`)
All preprocessing and TF-IDF vectorization are fit **inside `sklearn.pipeline.Pipeline` on `train.csv` only**.

### Sentiment Model Selection (`val.csv`, 2,160 rows)
| Model | Val Accuracy | Val Macro F1 | `"the flight was not good"` | `"not happy at all"` | `"What time does my flight leave?"` |
| --- | ---: | ---: | --- | --- | --- |
| `baseline_unigram_stopwords` | 0.7755 | 0.6959 | `positive` (0.4515) | `positive` (0.6020) | `negative` (0.6690) |
| `lr_negation_bigrams` | 0.8074 | 0.7360 | `negative` (0.8994) | `negative` (0.8569) | `neutral` (0.7504) |
| **`lr_negation_bigrams_balanced`** *(selected)* | **0.8060** | **0.7562** | `negative` (0.7057) | `negative` (0.6491) | `neutral` (0.7708) |
| `calibrated_linear_svc` | 0.8153 | 0.7492 | `negative` (0.9219) | `negative` (0.8388) | `neutral` (0.8470) |

### Complaint Reason Model Selection (`val.csv`, 1,362 negative rows)
| Model | Val Accuracy | Val Macro F1 |
| --- | ---: | ---: |
| `lr_reason_default` | 0.6211 | 0.5238 |
| `lr_reason_balanced` | 0.6013 | 0.5645 |
| **`calibrated_linear_svc_reason`** *(selected)* | **0.6424** | **0.5754** |

## Final Test Results (`reports/test_metrics.json`, untouched `test.csv`)

### Sentiment (`lr_negation_bigrams_balanced`, 2,161 rows)
- **Accuracy:** `0.7811` | **Macro F1:** `0.7324` | **Weighted F1:** `0.7847`
- `negative`: P `0.8829`, R `0.8304`, F1 `0.8558` (support 1,362)
- `neutral`: P `0.5928`, R `0.6499`, F1 `0.6200` (support 457)
- `positive`: P `0.6860`, R `0.7602`, F1 `0.7212` (support 342)

### Complaint Reason (`calibrated_linear_svc_reason`, 1,362 negative rows)
- **Accuracy:** `0.6278` | **Macro F1:** `0.5714` | **Weighted F1:** `0.6163`
- `Cancelled Flight`: F1 `0.7592` (n=127)
- `Late Flight`: F1 `0.6939` (n=270)
- `Customer Service & Lines`: F1 `0.6845` (n=435)
- `Baggage Issues`: F1 `0.6838` (n=117)
- `Bad Flight`: F1 `0.4733` (n=83)
- `Flight Attendant Complaints`: F1 `0.4370` (n=81)
- `Flight Booking Problems`: F1 `0.4333` (n=76)
- `Unspecified / Can't Tell`: F1 `0.4062` (n=173)

### Triage Heuristic Summary on `test.csv` (`heuristic_v1`)
- **Priority tiers:** `P1 - Urgent`: **45** | `P2 - High`: **741** | `P3 - Normal`: **498** | `P4 - Low`: **877**
- **Human review queue:** **980 / 2,161 (45.4%)** flagged at default thresholds (`sentiment < 0.60`, `reason < 0.45`, or `Unspecified / Can't Tell`).

## How to Reproduce
```bash
# Install pinned dependencies (tested on Python 3.10.11)
pip install -r requirements.txt

# 1. Clean, drop PII, deduplicate, and create train/val/test splits
python src/prepare_data.py

# 2. Train & compare sentiment models on train/val
python -m src.train_sentiment

# 3. Train & compare complaint-reason models on negative train/val
python -m src.train_reason

# 4. Verify triage heuristic on val.csv
python -m src.triage

# 5. One-time evaluation on untouched test.csv
python -m src.evaluate_test

# 6. Launch the Streamlit app
streamlit run src/app.py
```

## Limitations
- **Dataset age & scope:** Tweets are from February 2015 across 6 US airlines; language and airline issues evolve over time.
- **Heuristic priority score:** `heuristic_v1` is a transparent rule, not trained on historical SLA/escalation outcomes.
- **Review queue volume:** Default confidence thresholds flag ~45% of test messages for human review — a real workload vs. auto-routing accuracy trade-off.
- **Overlapping complaint reasons:** Vague complaints (`Unspecified / Can't Tell`, `Bad Flight`, `Flight Attendant Complaints`) are harder to distinguish with TF-IDF alone.
- **License:** Dataset is **CC BY-NC-SA 4.0** (non-commercial use only without separate permission).

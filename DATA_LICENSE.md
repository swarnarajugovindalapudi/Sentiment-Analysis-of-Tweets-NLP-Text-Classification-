# Dataset License & Attribution

This project uses the **Twitter US Airline Sentiment** dataset (`data/Tweets.csv`).

- **Original Creator:** CrowdFlower (later Figure Eight, now part of Appen) — *Data for Everyone* library (collected February 2015).
- **Distribution:** Kaggle — [Twitter US Airline Sentiment](https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment).
- **License:** [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/).

## License Summary
- **Attribution (BY):** Credit the original creators, link to the license, and note changes made.
- **NonCommercial (NC):** Do not use this dataset for commercial purposes without separate permission.
- **ShareAlike (SA):** Derivatives built upon the dataset must be distributed under the same license.

## Changes Made in This Repository
Processed splits created by `src/prepare_data.py` (`data/processed/train.csv`, `val.csv`, `test.csv`):
1. Dropped user-identifying and location columns: `name`, `tweet_coord`, `tweet_location`, `user_timezone`.
2. Removed exact duplicate `text` rows (keeping the highest `airline_sentiment_confidence` row when labels agree, and dropping exact texts with conflicting sentiment labels).
3. Added a fixed, stratified 70% / 15% / 15% train / validation / test split (`random_state=42`).

> Note: `data/Tweets.csv` still contains the original raw file unmodified. Avoid redistributing raw PII fields in public deployments or demos.

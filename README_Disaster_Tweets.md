# NLP with Disaster Tweets

End-to-end text classification pipeline for the Kaggle competition [Natural Language Processing with Disaster Tweets](https://www.kaggle.com/competitions/nlp-getting-started): data-aware cleaning, leakage-safe validation, and a TF-IDF + Logistic Regression model, with every experiment (including the ones that did not help) logged.

**Final result:** 5-fold CV F1 **0.7598** | Kaggle leaderboard F1 **[add Kaggle score after submitting]**

## Problem

Given a tweet, predict whether it is about a real disaster (1) or not (0). The difficulty is context: the word "fire" appears in "forest fire near the lake" and in "this album is fire".

- **Task:** binary classification
- **Metric:** F1 score of the disaster class (higher is better)
- **Data:** 7,613 training tweets, 3,263 test tweets (columns: `id`, `keyword`, `location`, `text`, `target`)
- **Target balance:** 57% not-disaster / 43% disaster

> The competition data is not included in this repository, as per the competition rules. Download it from the [competition page](https://www.kaggle.com/competitions/nlp-getting-started/data).

## Results

| Measure | F1 (disaster class) |
|---|---|
| Always predict "disaster" (floor) | 0.6011 |
| TF-IDF + Logistic Regression, defaults (C=1), 5-fold CV | 0.7511 |
| **TF-IDF + Logistic Regression, tuned (C=3), 5-fold CV** | **0.7598** |
| **Kaggle leaderboard** | **[add Kaggle score after submitting]** |

Out-of-fold performance of the final model: precision 0.817 and recall 0.710 on the disaster class, accuracy 0.807.

## Approach

### 1. Exploratory Data Analysis

- **Keywords are strong but not always intuitive.** The `keyword` column has 221 values with disaster rates from 0.00 to 1.00. Words like `derailment`, `wreckage` and `debris` are almost always real disasters, while `aftershock`, `blazing`, `ruin` and `body bag` were almost never (jokes, slang and product listings).
- **Tweet shape carries signal.** 66% of disaster tweets contain a link vs 41% of non-disaster tweets; non-disaster tweets use more `@mentions` (0.43 vs 0.28 per tweet); disaster tweets are longer (108 vs 96 characters).
- **`location` is not usable.** 33% is missing, 83% of the unique values appear only once, and missing vs present location has the same disaster rate (0.42 vs 0.43).
- **Duplicates and label noise.** 110 exact duplicate texts; after normalizing links, mentions and punctuation there are 774 extra copies in 344 groups, and 82 of those groups contain conflicting labels.
- **Near-copies are common in both train and test.** 14.7% of training tweets have a near-copy in train, and 14.3% of test tweets have one in train. This measurement used text only (no test labels) and decided the validation strategy.

### 2. Preprocessing

- Cleaning (a fixed rule, learns nothing from the data): decode HTML codes, remove links and `@mentions`, drop the `#` sign but keep the hashtag word, lowercase, remove emoji and punctuation.
- Link, mention, hashtag and length counts were extracted **before** cleaning, so that information was not lost.
- `location` was dropped; duplicates and conflicting labels were kept (the test set has the same kind of near-copies, so removing them would make train differ from test).

### 3. Validation

- 5-fold `StratifiedKFold` with shuffling (keeps the 57/43 balance in every fold).
- I chose random folds over `GroupKFold` after measuring overlap: on average 13.5% of validation tweets have a near-copy in the training part of the fold (11.1% to 15.7%), close to the 14.3% for the real test set. `GroupKFold` would have made validation harder than the test.
- TF-IDF is inside a scikit-learn `Pipeline`, so each fold learns its vocabulary only from its own training part.

### 4. Modeling

Changes were made one at a time and compared fold by fold on the same splits.

## Experiment Log

| # | Model | Features | CV F1 | Notes |
|---|---|---|---|---|
| 0 | Always predict "disaster" | - | 0.6011 | Floor |
| 1 | Logistic Regression (C=1) | cleaned text, TF-IDF | 0.7511 (std 0.0121) | Baseline |
| 2 | Logistic Regression (C=0.3) | same | 0.7210 | Too regularized |
| 3 | **Logistic Regression (C=3)** | same | **0.7598 (std 0.0098)** | Best; beat C=1 in 5 of 5 folds |
| 4 | Logistic Regression (C=10) | same | 0.7486 | Starts to overfit (train F1 0.964) |
| 5 | Logistic Regression (C=30) | same | 0.7408 | Overfits (train F1 0.980) |
| 6 | C=3 + keyword added to text | text + keyword | 0.7625 | Gain came from one fold; 88% of keywords already appear in the text. Not adopted |
| 7 | C=3 + bigrams | unigrams + bigrams | 0.7551 | Vocabulary 14.7k to 72.4k; worse in 3 of 5 folds. Not adopted |
| 8 | C=3 + decision threshold | same | 0.7598 | 0.5 was best; 0.40 to 0.50 are flat (0.7595, 0.7593, 0.7598). Not adopted |
| 9 | C=3 + link/mention/hashtag/length counts | text + 4 numeric | 0.7627 | +0.0029, better in 4 of 5 folds, but within noise. Not adopted |
| 10 | Linear SVM (C=0.1 / 0.3 / 1) | cleaned text, TF-IDF | 0.7508 / 0.7561 / 0.7473 | Not better than Logistic Regression |
| 11 | Complement Naive Bayes (alpha=0.3 / 1) | cleaned text, TF-IDF | 0.7585 / 0.7560 | Higher fold-to-fold variance (std 0.0180). Not adopted |

**Final model:** TF-IDF + Logistic Regression (C=3) on cleaned text.

## Model Interpretation

- **Confusion matrix (out-of-fold):** 3,821 correct non-disaster, 521 false alarms, 948 missed disasters, 2,323 correct disasters. The model is biased toward "not a disaster" (about 1.8x more misses than false alarms).
- **Learned words.** Toward disaster: `hiroshima`, `fires`, `wildfire`, `california`, `bombing`, `storm`, `earthquake`, `derailment`. Toward non-disaster: `love`, `new`, `body`, `bags`, `blew`, `panic`, `song`. It also picks up style (`in` leans disaster; `you`, `my`, `myself` lean non-disaster).
- **Label noise.** Tweets in conflicting-label groups are 4.0% of training data but 8.9% of the model's errors. That explains only a small part of the errors (about 131 of 1,469). Several of the most confident "errors" looked like questionable labels (for example, ordinary conversation labeled as a disaster).

## Honest Notes

- **Plateau.** Logistic Regression, Linear SVM and Naive Bayes, with several settings, all landed between 0.747 and 0.763. Counting words (bag-of-words) seems to be the limit here, plus a ceiling from label noise.
- **Random folds flatter performance on brand-new tweets.** Since about 13.5% of validation tweets have a near-copy in training, CV partly rewards memorization. The test set has the same kind of overlap (14.3%), so this should be close to the leaderboard setting, but it would overstate performance on completely unseen tweets.
- **The model learns event names** (`hiroshima`, `california`), which helps on this dataset but would not generalize to future events.
- **Selection bias.** I tried many configurations on the same folds and picked the best, so the CV score is slightly optimistic.
- **No leaderboard-based tuning.** I did not submit several variants to choose the best one on the test set.

## What I Would Improve Next

- A transformer or sentence-embedding model that reads context instead of counting words.
- Nested cross-validation to measure the selection bias directly.
- Treat conflicting-label tweets explicitly (for example, drop them from training only, or down-weight them).
- A stronger check for generalization to unseen events (for example, grouping by event keywords).

## Skills Demonstrated

Exploratory data analysis for text, text cleaning, TF-IDF, preventing data leakage with pipelines, designing validation from measured data overlap, precision/recall/F1 analysis, error analysis, label noise detection, and honest reporting of negative results.

## Tech Stack

Python, pandas, NumPy, scikit-learn, Kaggle Notebooks.

## How to Run

1. Download the data from the [competition page](https://www.kaggle.com/competitions/nlp-getting-started/data).
2. Open the notebook (`.ipynb`) in this repository in Kaggle or Jupyter.
3. Update the data paths if needed and run all cells from top to bottom.

---

*Built by Sahil as part of a hands-on Kaggle learning path in Data Science and Machine Learning.*

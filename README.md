# ML-Based Network Bot Detection System

## Overview
This project trains a machine learning classifier to distinguish automated
("bot") traffic sessions from genuine human traffic, based on aggregate
behavioural features of each session (request rate, timing regularity,
error rate, and similar signals) rather than raw packet contents.

It demonstrates a full, small-scale ML workflow: synthetic data generation,
feature design, model training with a baseline for comparison, evaluation,
and a CLI for scoring new sessions.

**Cost: this project is entirely free to run.** Everything here is classic
machine learning (scikit-learn) trained on your own CPU in seconds - no GPU,
no cloud compute, and no paid APIs are used anywhere in this repository.

---

## Important: the training data is synthetic
There is no real captured network traffic in this repository. `generate_data.py`
produces a synthetic, labelled dataset that blends three hand-designed
behavioural patterns (human, crawler bot, brute-force bot) with randomised
noise so the classes overlap realistically - see [Design notes](#design-notes)
below. This is a demonstration of the technique, not a validated detector for
production traffic. See [Limitations](#limitations).

---

## How it works
Each row represents one client "session" - a window of activity from one
source - described by 10 behavioural features:

| Feature | Description |
|---|---|
| `requests_per_minute` | Request rate for the session |
| `avg_interval_seconds` | Mean time between consecutive requests |
| `interval_std_seconds` | How regular/irregular that timing is (bots tend to be very regular) |
| `session_duration_seconds` | Total length of the session |
| `unique_endpoint_ratio` | Unique paths hit ÷ total requests |
| `error_rate` | Fraction of requests resulting in an error response |
| `avg_payload_bytes` | Mean request payload size |
| `night_ratio` | Fraction of requests made 00:00-06:00 |
| `known_bot_user_agent` | Whether the user-agent string matches a known bot/library signature |
| `missing_referrer_ratio` | Fraction of requests with no referrer header |

Two models are trained on these features and compared:
- **Logistic regression** - a simple, fast, linear baseline (on standardised features)
- **Random forest** - the model actually saved and used by `detect.py`

---

## Results
From a single run against the bundled data generator (6,000 sessions, 25% held out for testing, `--seed 42` throughout - see [Reproducing these numbers](#reproducing-these-numbers)):

| Model | Accuracy | Bot precision | Bot recall | ROC AUC |
|---|---|---|---|---|
| Logistic Regression | 96.2% | 0.96 | 0.92 | 0.958 |
| Random Forest | 96.1% | 0.96 | 0.91 | 0.955 |

The two models perform almost identically here - a reminder that a complex
model isn't automatically better than a simple one on tabular data like this.
Random forest is used for `detect.py` because it also gives feature
importances for free.

**Top features by importance (random forest):**
1. `missing_referrer_ratio` (0.32)
2. `interval_std_seconds` (0.23) - i.e. how mechanically regular the timing is
3. `avg_interval_seconds` (0.16)
4. `requests_per_minute` (0.12)

Timing regularity and request rate dominating the signal matches real-world
intuition: the clearest tell for automation is a client that doesn't behave
like a human with variable "think time" between actions.

---

## Repository Contents
| File | Description |
|------|-------------|
| `features.py` | Shared feature schema used by every other script |
| `generate_data.py` | Builds the synthetic labelled dataset |
| `train.py` | Trains + evaluates both models, saves the random forest and metrics |
| `detect.py` | Scores a CSV of new sessions with the trained model |
| `data/` | Generated CSVs (not committed - see Setup) |
| `models/` | Trained model + metrics (not committed - see Setup) |
| `tests/` | Unit tests for features, data generation, and the training pipeline |

---

## Requirements
- Python 3.9+
- `pip install -r requirements.txt` (pandas, numpy, scikit-learn, joblib - all free and open-source)

## Setup
```
pip install -r requirements.txt
python generate_data.py      # writes data/synthetic_traffic.csv
python train.py               # trains both models, saves models/bot_detector.joblib
```

## Detecting bots in new sessions
```
python detect.py --input path/to/sessions.csv
```
The input CSV must have the same 10 feature columns listed above (see
`features.py`). Add `--out results.csv` to save every session's bot
probability, or `--threshold 0.8` to flag more conservatively.

## Reproducing these numbers
```
python generate_data.py --seed 42
python train.py --seed 42
```
`train.py` writes the full classification report, ROC AUC, confusion matrix,
and feature importances to `models/metrics.json`.

## Running the tests
```
python -m unittest discover -s tests
```

---

## Design notes
- The dataset blends three archetypes (`generate_data.py`): human sessions,
  broad/fast "crawler" bots, and narrow/very-fast "brute-force" bots, each
  with its own distribution over the 10 features.
- Gaussian noise is added to every feature, and ~3% of labels are flipped
  after generation, so the classes overlap the way real, imperfectly-labelled
  security data does. An earlier version without this noise trivially hit
  100% accuracy on both models - a strong signal that the problem was too
  easy to be a meaningful demonstration, so the noise was added deliberately.

## Limitations
- The dataset is synthetic. A real deployment would need real labelled
  traffic and a feature-extraction pipeline to turn raw logs into these
  same session-level features (this repo starts from the features directly).
- Only three traffic archetypes are modelled; real bot behaviour is far more
  varied, and sophisticated bots that deliberately mimic human timing would
  likely evade several of these features.
- No temporal/sequence modelling - each session is scored independently of
  any others from the same source.

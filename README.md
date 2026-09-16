# ML-Based Network Bot Detection System

A hands-on project I built to learn the **end-to-end machine learning pipeline** — data → features → training → evaluation → inference — by applying it to a security-relevant problem: telling automated ("bot") traffic apart from genuine human traffic.

> **Why this exists:** I wanted to understand a supervised-ML workflow by building every stage myself rather than just reading about it. I picked bot detection because it maps onto the kind of behavioural-analysis work I care about in security, and because it's a clean binary-classification problem to learn on. This is a **learning project** — the goal was understanding the pipeline, not shipping a production detector.

---

## The pipeline, stage by stage

The whole point was to build and understand each stage. `features.py` defines a shared feature schema that every other script imports, so the pipeline stays consistent end to end.

1. **Data generation — `generate_data.py`**
   Produces a synthetic, labelled dataset blending three hand-designed behavioural archetypes (human, crawler bot, brute-force bot). *Learning point:* how labelled training data is structured, and why a dataset that's too clean makes the whole exercise meaningless (see Design notes).
2. **Feature design — `features.py`**
   Ten behavioural, session-level features (request rate, timing regularity, error rate, etc.) rather than raw packets. *Learning point:* feature engineering is where domain knowledge enters the model — the model is only as good as what you describe each session with.
3. **Training + a baseline — `train.py`**
   Trains two models and compares them: a **logistic regression** baseline and a **random forest**. *Learning point:* always compare against a simple baseline before assuming a complex model is worth it.
4. **Evaluation — `train.py` → `models/metrics.json`**
   Writes a full classification report, ROC AUC, confusion matrix, and feature importances. *Learning point:* accuracy alone lies — precision, recall, and AUC tell you what the model actually does on each class.
5. **Inference — `detect.py`**
   A CLI that scores a CSV of new sessions with the trained model and flags likely bots. *Learning point:* how a trained model actually gets used after training, and the input-validation/edge-case handling a usable tool needs.

---

## Important: the training data is synthetic

There is no real captured network traffic in this repository. `generate_data.py` produces a synthetic, labelled dataset that blends three hand-designed behavioural patterns with randomised noise so the classes overlap realistically. This is a demonstration of the technique for learning purposes, **not** a validated detector for production traffic. See [Limitations](#limitations).

---

## The features

Each row is one client "session" — a window of activity from one source — described by 10 behavioural features:

| Feature | Description |
|---|---|
| `requests_per_minute` | Request rate for the session |
| `avg_interval_seconds` | Mean time between consecutive requests |
| `interval_std_seconds` | How regular/irregular that timing is (bots tend to be very regular) |
| `session_duration_seconds` | Total length of the session |
| `unique_endpoint_ratio` | Unique paths hit ÷ total requests |
| `error_rate` | Fraction of requests resulting in an error response |
| `avg_payload_bytes` | Mean request payload size |
| `night_ratio` | Fraction of requests made 00:00–06:00 |
| `known_bot_user_agent` | Whether the user-agent matches a known bot/library signature |
| `missing_referrer_ratio` | Fraction of requests with no referrer header |

---

## Results

From a single run against the bundled data generator (6,000 sessions, 25% held out for testing, `--seed 42` throughout):

| Model | Accuracy | Bot precision | Bot recall | ROC AUC |
|---|---|---|---|---|
| Logistic Regression | 96.2% | 0.96 | 0.92 | 0.958 |
| Random Forest | 96.1% | 0.96 | 0.91 | 0.955 |

The two models perform almost identically — which was one of the most useful things I took from this: a complex model isn't automatically better than a simple one on tabular data. Random forest is the one `detect.py` uses, mainly because it also gives feature importances for free.

**Top features by importance (random forest):**
1. `missing_referrer_ratio` (0.32)
2. `interval_std_seconds` (0.23) — how mechanically regular the timing is
3. `avg_interval_seconds` (0.16)
4. `requests_per_minute` (0.12)

Timing regularity and request rate dominating matches real-world intuition: the clearest tell for automation is a client that doesn't behave like a human with variable "think time" between actions.

---

## What I took away from building it

- **Baseline first.** A logistic-regression baseline matched a random forest here — proof that reaching for a fancier model isn't automatically the right call.
- **A dataset can be *too* easy.** My first version, with no noise, hit 100% accuracy on both models — a red flag that the problem was trivial, not that the model was brilliant. Adding Gaussian noise and flipping ~3% of labels made it a meaningful test (see Design notes).
- **Accuracy isn't the whole story.** Splitting performance into precision, recall, and AUC per class showed me what "96%" actually hides.
- **Features carry the model.** The feature-importance results lined up with domain intuition, which made the abstract idea of "signal" concrete.
- **Where I'm still shallow:** hyperparameter tuning, proper cross-validation, and the deeper maths behind the models are the next things I want to learn — this project got me comfortable with the *shape* of the pipeline first.

---

## Repository contents

| File | Description |
|------|-------------|
| `features.py` | Shared feature schema used by every other script |
| `generate_data.py` | Builds the synthetic labelled dataset |
| `train.py` | Trains + evaluates both models, saves the random forest and metrics |
| `detect.py` | Scores a CSV of new sessions with the trained model |
| `tests/` | Unit tests for features, data generation, detection, and the training pipeline |
| `data/`, `models/` | Generated CSVs and trained model/metrics (not committed — see Setup) |

## Requirements

- Python 3.9+
- `pip install -r requirements.txt` (pandas, numpy, scikit-learn, joblib — all free and open-source). Classic ML on CPU: no GPU, no cloud, no paid APIs.

## Setup

```
pip install -r requirements.txt
python generate_data.py      # writes data/synthetic_traffic.csv
python train.py              # trains both models, saves models/bot_detector.joblib
```

## Detecting bots in new sessions

```
python detect.py --input path/to/sessions.csv
```

The input CSV must have the same 10 feature columns listed above (see `features.py`). Add `--out results.csv` to save every session's bot probability, or `--threshold 0.8` to flag more conservatively.

## Reproducing the numbers

```
python generate_data.py --seed 42
python train.py --seed 42
```

`train.py` writes the full classification report, ROC AUC, confusion matrix, and feature importances to `models/metrics.json`.

## Running the tests

```
python -m unittest discover -s tests
```

---

## Design notes

- The dataset blends three archetypes (`generate_data.py`): human sessions, broad/fast "crawler" bots, and narrow/very-fast "brute-force" bots, each with its own distribution over the 10 features.
- Gaussian noise is added to every feature, and ~3% of labels are flipped after generation, so the classes overlap the way real, imperfectly-labelled security data does. An earlier version without this noise trivially hit 100% accuracy — a strong signal the problem was too easy to be a meaningful demonstration, so the noise was added deliberately.

## Limitations

- The dataset is synthetic. A real deployment would need real labelled traffic and a feature-extraction pipeline to turn raw logs into these same session-level features (this repo starts from the features directly).
- Only three traffic archetypes are modelled; real bot behaviour is far more varied, and sophisticated bots that deliberately mimic human timing would likely evade several of these features.
- No temporal/sequence modelling — each session is scored independently of any others from the same source.

"""
Generates a synthetic, labelled dataset of network traffic sessions for training
the bot-detection model.

This is SYNTHETIC data created for demonstration purposes - it is not captured
from real traffic. Each row represents one client "session" (a window of
activity from one source) described by aggregate behavioural features, with
three underlying patterns blended together:

  - human: irregular timing, moderate request rate, business-hours weighted
  - crawler bot: fast, very regular timing, roams broadly across endpoints
  - brute-force bot: extremely fast and regular, hammers one/few endpoints,
    high error rate

Usage:
    python generate_data.py [--rows 6000] [--out data/synthetic_traffic.csv] [--seed 42]
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from features import FEATURE_COLUMNS, LABEL_COLUMN


def _human_sessions(n, rng):
    return pd.DataFrame({
        "requests_per_minute": rng.gamma(3, 3, n).clip(0.1, 60),
        "avg_interval_seconds": rng.gamma(4, 6, n).clip(0.5, 300),
        "interval_std_seconds": rng.gamma(5, 4, n).clip(0.5, 200),
        "session_duration_seconds": rng.gamma(3, 180, n).clip(5, 7200),
        "unique_endpoint_ratio": rng.beta(4, 3, n),
        "error_rate": rng.beta(1.2, 20, n),
        "avg_payload_bytes": rng.normal(4500, 1800, n).clip(200, 20000),
        "night_ratio": rng.beta(1.5, 6, n),
        "known_bot_user_agent": rng.binomial(1, 0.01, n),
        "missing_referrer_ratio": rng.beta(1.5, 6, n),
    })


def _crawler_bot_sessions(n, rng):
    return pd.DataFrame({
        "requests_per_minute": rng.gamma(6, 12, n).clip(5, 400),
        "avg_interval_seconds": rng.gamma(2, 1.2, n).clip(0.05, 30),
        "interval_std_seconds": rng.gamma(1.2, 0.6, n).clip(0.01, 15),
        "session_duration_seconds": rng.gamma(2, 400, n).clip(5, 14400),
        "unique_endpoint_ratio": rng.beta(6, 2, n),
        "error_rate": rng.beta(2, 10, n),
        "avg_payload_bytes": rng.normal(2200, 900, n).clip(100, 15000),
        "night_ratio": rng.beta(3, 3, n),
        "known_bot_user_agent": rng.binomial(1, 0.55, n),
        "missing_referrer_ratio": rng.beta(6, 2, n),
    })


def _bruteforce_bot_sessions(n, rng):
    return pd.DataFrame({
        "requests_per_minute": rng.gamma(10, 25, n).clip(20, 900),
        "avg_interval_seconds": rng.gamma(1.5, 0.3, n).clip(0.01, 8),
        "interval_std_seconds": rng.gamma(1.0, 0.15, n).clip(0.005, 5),
        "session_duration_seconds": rng.gamma(2, 90, n).clip(2, 3600),
        "unique_endpoint_ratio": rng.beta(1.5, 10, n),
        "error_rate": rng.beta(8, 3, n),
        "avg_payload_bytes": rng.normal(800, 300, n).clip(50, 5000),
        "night_ratio": rng.beta(3, 3, n),
        "known_bot_user_agent": rng.binomial(1, 0.35, n),
        "missing_referrer_ratio": rng.beta(7, 2, n),
    })


def generate(n_rows=6000, seed=42, noise_level=0.4, label_noise=0.03):
    rng = np.random.default_rng(seed)

    n_human = int(n_rows * 0.70)
    n_crawler = int(n_rows * 0.18)
    n_bruteforce = n_rows - n_human - n_crawler

    human = _human_sessions(n_human, rng)
    human[LABEL_COLUMN] = 0

    crawler = _crawler_bot_sessions(n_crawler, rng)
    crawler[LABEL_COLUMN] = 1

    bruteforce = _bruteforce_bot_sessions(n_bruteforce, rng)
    bruteforce[LABEL_COLUMN] = 1

    df = pd.concat([human, crawler, bruteforce], ignore_index=True)

    # add measurement noise to every numeric feature so the classes overlap
    # realistically - the raw archetypes above are too cleanly separable on
    # their own, which would make the classification problem trivial
    for col in FEATURE_COLUMNS:
        if col == "known_bot_user_agent":
            continue
        noise = rng.normal(0, noise_level * df[col].std(), size=len(df))
        df[col] = (df[col] + noise).clip(lower=0)

    # flip a small fraction of labels to simulate imperfect ground truth -
    # real analysts don't always agree, and some sessions are genuinely ambiguous
    flip_mask = rng.random(len(df)) < label_noise
    df.loc[flip_mask, LABEL_COLUMN] = 1 - df.loc[flip_mask, LABEL_COLUMN]

    df = df.sample(frac=1, random_state=seed).reset_index(drop=True)
    return df[FEATURE_COLUMNS + [LABEL_COLUMN]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int, default=6000)
    parser.add_argument("--out", default="data/synthetic_traffic.csv")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = generate(n_rows=args.rows, seed=args.seed)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)

    n_bot = int(df[LABEL_COLUMN].sum())
    print(f"[+] Wrote {len(df)} rows ({n_bot} bot, {len(df) - n_bot} human) to {out_path}")


if __name__ == "__main__":
    main()

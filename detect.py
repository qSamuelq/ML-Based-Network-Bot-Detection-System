"""
Scores a CSV of traffic sessions with a trained bot-detection model and
reports which ones are flagged as likely bots.

Usage:
    python detect.py --input data/new_sessions.csv [--model models/bot_detector.joblib] [--threshold 0.5]
"""
import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from features import select_features


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, help="CSV of sessions to score (same feature columns as training data)")
    parser.add_argument("--model", default="models/bot_detector.joblib")
    parser.add_argument("--threshold", type=float, default=0.5, help="Probability above which a session is flagged as a bot")
    parser.add_argument("--out", default=None, help="Optional path to write full results as CSV")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():

        raise SystemExit(f"[!] {model_path} not found. Run 'python train.py' first to create it.")


    model = joblib.load(model_path)

    input_path = Path(args.input)
    if not input_path.exists():
        raise SystemExit(f"[!] {input_path} not found.")

    try:
        df = pd.read_csv(input_path)
    except pd.errors.EmptyDataError:
        raise SystemExit(f"[!] {input_path} is empty or not a valid CSV.")
    X = select_features(df)


    if len(X) == 0:
        probs = np.array([])
    else:
        probs = model.predict_proba(X)[:, 1]

    results = df.copy()
    results["bot_probability"] = probs
    results["flagged_as_bot"] = probs >= args.threshold

    flagged = results[results["flagged_as_bot"]].sort_values("bot_probability", ascending=False)


    print(f"[+] Scored {len(results)} sessions - {len(flagged)} flagged as likely bots (threshold={args.threshold})")
    if len(flagged):
        print(flagged[["bot_probability"]].to_string())

    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(out_path, index=False)
        print(f"[+] Full results written to {out_path}")


if __name__ == "__main__":
    main()

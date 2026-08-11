"""
Trains a bot-detection classifier on the synthetic traffic dataset and saves
the trained model plus evaluation metrics.

Trains two models for comparison:
  - a logistic regression baseline (scaled features)
  - a random forest (the model that gets saved for use by detect.py)

Usage:
    python train.py [--data data/synthetic_traffic.csv] [--model-out models/bot_detector.joblib]
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from features import FEATURE_COLUMNS, LABEL_COLUMN, select_features


def load_dataset(path):
    df = pd.read_csv(path)
    if LABEL_COLUMN not in df.columns:
        raise ValueError(f"{path} has no '{LABEL_COLUMN}' column - was it generated with generate_data.py?")
    return select_features(df), df[LABEL_COLUMN]


def evaluate(name, model, X_test, y_test):
    preds = model.predict(X_test)
    probs = model.predict_proba(X_test)[:, 1]
    report = classification_report(y_test, preds, target_names=["human", "bot"], output_dict=True)
    auc = roc_auc_score(y_test, probs)
    cm = confusion_matrix(y_test, preds)

    print(f"\n=== {name} ===")
    print(classification_report(y_test, preds, target_names=["human", "bot"]))
    print(f"ROC AUC: {auc:.3f}")
    print(f"Confusion matrix [[TN FP] [FN TP]]:\n{cm}")

    return {"report": report, "roc_auc": auc, "confusion_matrix": cm.tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", default="data/synthetic_traffic.csv")
    parser.add_argument("--model-out", default="models/bot_detector.joblib")
    parser.add_argument("--metrics-out", default="models/metrics.json")
    parser.add_argument("--test-size", type=float, default=0.25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    data_path = Path(args.data)
    if not data_path.exists():
        raise SystemExit(f"[!] {data_path} not found. Run 'python generate_data.py' first to create it.")

    X, y = load_dataset(data_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.seed, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    baseline = LogisticRegression(max_iter=1000, random_state=args.seed)
    baseline.fit(X_train_scaled, y_train)
    baseline_metrics = evaluate("Logistic Regression (baseline)", baseline, X_test_scaled, y_test)

    forest = RandomForestClassifier(
        n_estimators=300, max_depth=12, min_samples_leaf=3, random_state=args.seed, n_jobs=-1
    )
    forest.fit(X_train, y_train)
    forest_metrics = evaluate("Random Forest", forest, X_test, y_test)

    importances = sorted(zip(FEATURE_COLUMNS, forest.feature_importances_), key=lambda x: -x[1])
    print("\n=== Feature importances (Random Forest) ===")
    for feat, imp in importances:
        print(f"  {feat:<28} {imp:.3f}")

    model_out = Path(args.model_out)
    model_out.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(forest, model_out)
    print(f"\n[+] Saved trained model to {model_out}")

    metrics_out = Path(args.metrics_out)
    with open(metrics_out, "w", encoding="utf-8") as f:
        json.dump(
            {
                "logistic_regression": baseline_metrics,
                "random_forest": forest_metrics,
                "feature_importances": {feat: float(imp) for feat, imp in importances},
            },
            f,
            indent=2,
        )
    print(f"[+] Saved metrics to {metrics_out}")


if __name__ == "__main__":
    main()

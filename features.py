"""Shared feature schema used by data generation, training, and detection."""

FEATURE_COLUMNS = [
    "requests_per_minute",
    "avg_interval_seconds",
    "interval_std_seconds",
    "session_duration_seconds",
    "unique_endpoint_ratio",
    "error_rate",
    "avg_payload_bytes",
    "night_ratio",
    "known_bot_user_agent",
    "missing_referrer_ratio",
]

LABEL_COLUMN = "is_bot"


def select_features(df):
    """Return only the model's feature columns, in a fixed order."""
    missing = [c for c in FEATURE_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Input data is missing required columns: {missing}")
    return df[FEATURE_COLUMNS]

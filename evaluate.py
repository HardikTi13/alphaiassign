"""
Evaluation metrics for prediction interval quality.

Implements coverage, average width, and Winkler score as specified
in the AlphaI challenge.
"""

import json
import numpy as np


def coverage(predictions: list[dict], confidence: float = 0.95) -> float:
    """
    Compute the fraction of predictions where actual price fell inside
    the predicted interval.

    Parameters
    ----------
    predictions : list[dict]
        Each dict must have keys: 'lower', 'upper', 'actual'.
    confidence : float
        Target confidence level (for reporting only).

    Returns
    -------
    float
        Observed coverage (0.0 to 1.0). Target: close to `confidence`.
    """
    if not predictions:
        return 0.0

    hits = sum(
        1 for p in predictions
        if p["lower"] <= p["actual"] <= p["upper"]
    )
    return hits / len(predictions)


def average_width(predictions: list[dict]) -> float:
    """
    Compute the mean width of prediction intervals.

    Returns
    -------
    float
        Mean interval width in dollars. Lower is better (at same coverage).
    """
    if not predictions:
        return 0.0

    widths = [p["upper"] - p["lower"] for p in predictions]
    return float(np.mean(widths))


def winkler_score(predictions: list[dict], alpha: float = 0.05) -> float:
    """
    Compute the mean Winkler score across all predictions.

    The Winkler score rewards narrow intervals and penalizes misses:
    - If actual is inside [lower, upper]: score = width
    - If actual < lower: score = width + (2/alpha) * (lower - actual)
    - If actual > upper: score = width + (2/alpha) * (actual - upper)

    Parameters
    ----------
    predictions : list[dict]
        Each dict must have keys: 'lower', 'upper', 'actual'.
    alpha : float
        Significance level (default: 0.05 for 95% interval).

    Returns
    -------
    float
        Mean Winkler score. Lower is better.
    """
    if not predictions:
        return 0.0

    scores = []
    for p in predictions:
        lower = p["lower"]
        upper = p["upper"]
        actual = p["actual"]
        width = upper - lower

        if actual < lower:
            score = width + (2 / alpha) * (lower - actual)
        elif actual > upper:
            score = width + (2 / alpha) * (actual - upper)
        else:
            score = width

        scores.append(score)

    return float(np.mean(scores))


def evaluate(predictions: list[dict], alpha: float = 0.05) -> dict:
    """
    Run all evaluation metrics on a list of predictions.

    Parameters
    ----------
    predictions : list[dict]
        Each dict must have keys: 'lower', 'upper', 'actual'.
    alpha : float
        Significance level (default: 0.05 for 95% CI).

    Returns
    -------
    dict
        {
            'coverage_95': float,
            'avg_width': float,
            'mean_winkler_95': float,
            'n_predictions': int,
        }
    """
    return {
        "coverage_95": coverage(predictions, confidence=1 - alpha),
        "avg_width": average_width(predictions),
        "mean_winkler_95": winkler_score(predictions, alpha=alpha),
        "n_predictions": len(predictions),
    }


def load_predictions_from_jsonl(filepath: str) -> list[dict]:
    """Load predictions from a JSONL file."""
    predictions = []
    with open(filepath, "r") as f:
        for line in f:
            line = line.strip()
            if line:
                predictions.append(json.loads(line))
    return predictions


if __name__ == "__main__":
    # Quick test with synthetic predictions
    test_preds = [
        {"lower": 100, "upper": 110, "actual": 105},  # Hit
        {"lower": 100, "upper": 110, "actual": 115},  # Miss (above)
        {"lower": 100, "upper": 110, "actual": 95},   # Miss (below)
        {"lower": 100, "upper": 110, "actual": 100},   # Hit (boundary)
        {"lower": 100, "upper": 110, "actual": 110},   # Hit (boundary)
    ]
    metrics = evaluate(test_preds)
    print("Test metrics:")
    for k, v in metrics.items():
        print(f"  {k}: {v}")

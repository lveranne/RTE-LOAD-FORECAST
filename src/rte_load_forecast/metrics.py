import numpy as np


def wape(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Weighted Absolute Percentage Error (lower is better)."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    denom = np.sum(np.abs(y_true))
    if denom == 0:
        return float("nan")
    return float(np.sum(np.abs(y_true - y_pred)) / denom)


def peak_hour_mae(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    hours: np.ndarray,
    peak_hours: tuple[int, ...] = (8, 9, 10, 18, 19, 20),
) -> float:
    """Mean Absolute Error (MW) restricted to morning & evening peak hours."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    mask = np.isin(np.asarray(hours), peak_hours)
    if not np.any(mask):
        return float("nan")
    return float(np.mean(np.abs(y_true[mask] - y_pred[mask])))


def asymmetric_imbalance_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    shortage_eur_per_mwh: float = 120.0,
    surplus_eur_per_mwh: float = 45.0,
) -> float:
    """Mean EUR/h imbalance cost penalizing shortages more than surpluses."""
    error = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    costs = np.where(
        error > 0,
        error * shortage_eur_per_mwh,
        np.abs(error) * surplus_eur_per_mwh,
    )
    return float(np.mean(costs))

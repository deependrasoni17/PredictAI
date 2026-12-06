
import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def nasa_score(y_true, y_pred):
    """
    NASA asymmetric scoring function.

    Overestimating RUL is penalized more heavily
    than underestimating RUL.
    """

    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)

    errors = y_pred - y_true

    penalties = np.where(
        errors < 0,
        np.expm1(-errors / 13),
        np.expm1(errors / 10)
    )

    return float(np.sum(penalties))


def regression_metrics(y_true, y_pred):

    return {
        "MAE": mean_absolute_error(y_true, y_pred),

        "RMSE": np.sqrt(
            mean_squared_error(y_true, y_pred)
        ),

        "R2": r2_score(y_true, y_pred),

        "NASA_Score": nasa_score(y_true, y_pred)
    }

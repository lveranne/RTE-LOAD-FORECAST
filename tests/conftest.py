import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from rte_load_forecast.pipeline import REQUIRED_FEATURES, build_pipeline


@pytest.fixture
def sample_features() -> pd.DataFrame:
    rng = np.random.default_rng(42)
    n = 20
    return pd.DataFrame(
        {
            "temperature_2m": rng.uniform(0.0, 15.0, size=n),
            "wind_speed_100m": rng.uniform(2.0, 20.0, size=n),
            "shortwave_radiation": rng.uniform(0.0, 400.0, size=n),
            "cloud_cover": rng.integers(0, 100, size=n).astype(float),
            "relative_humidity_2m": rng.integers(40, 95, size=n).astype(float),
            "consommation_lag_24h": rng.uniform(45000.0, 65000.0, size=n),
            "consommation_lag_168h": rng.uniform(45000.0, 65000.0, size=n),
            "is_holiday": ["0"] * 18 + ["1"] * 2,
            "day_of_week": [str(i % 7) for i in range(n)],
        }
    )[REQUIRED_FEATURES]


@pytest.fixture
def fitted_pipeline(sample_features: pd.DataFrame):
    rng = np.random.default_rng(42)
    y = sample_features["consommation_lag_24h"] + rng.normal(
        0, 500, size=len(sample_features)
    )
    pipe = build_pipeline(Ridge(alpha=1.0))
    pipe.fit(sample_features, y)
    return pipe

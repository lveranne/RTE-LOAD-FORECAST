import numpy as np


def test_prediction_contract(fitted_pipeline, sample_features):
    preds = fitted_pipeline.predict(sample_features)
    assert preds.shape == (len(sample_features),)
    assert np.isfinite(preds).all()
    assert (preds > 0).all()

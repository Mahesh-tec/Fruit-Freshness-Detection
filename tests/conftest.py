"""Shared fixtures. Point FRUIT_MODEL_DIR at a folder with best.weights.h5, inference_meta.json,
results.json (and optionally split.csv / test_predictions.csv from the same training run)."""
import os
import sys

import pandas as pd
import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)
MODEL_DIR = os.environ.get("FRUIT_MODEL_DIR", os.path.join(ROOT, "models"))
HAS_WEIGHTS = os.path.exists(os.path.join(MODEL_DIR, "best.weights.h5"))
needs_weights = pytest.mark.skipif(not HAS_WEIGHTS, reason=f"no best.weights.h5 in {MODEL_DIR}")


@pytest.fixture(scope="session")
def predictor():
    from src.inference import Predictor
    return Predictor(os.path.join(MODEL_DIR, "best.weights.h5"), os.path.join(MODEL_DIR, "inference_meta.json"))


@pytest.fixture(scope="session")
def test_images():
    """Up to 9 labelled test images (one per class where possible) from the run's split.csv."""
    p = os.path.join(MODEL_DIR, "split.csv")
    if not os.path.exists(p):
        pytest.skip("split.csv not in model dir")
    df = pd.read_csv(p)
    df = df[(df.split == "test") & df.path.map(os.path.exists)]
    if df.empty:
        pytest.skip("test images from split.csv not found on this machine")
    return df.groupby(["fruit", "rotten"]).head(1).head(9).reset_index(drop=True)

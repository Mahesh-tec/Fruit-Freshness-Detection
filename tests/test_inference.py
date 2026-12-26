"""Unit tests for the improved model's inference path (what the app and CLI call)."""
import json
import os
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from conftest import MODEL_DIR, ROOT, needs_weights

pytestmark = needs_weights


def test_weights_load_and_classes_match_meta(predictor):
    meta = json.load(open(os.path.join(MODEL_DIR, "inference_meta.json")))
    assert predictor.trained
    assert [f.lower() for f in predictor.fruits] == meta["fruits"]
    assert predictor.size == meta["img_size"]


def test_preprocess_matches_training(predictor):
    x = predictor.preprocess(Image.new("RGB", (500, 300), (200, 30, 30)))
    assert tuple(x.shape) == (1, predictor.size, predictor.size, 3)
    v = x.numpy()
    assert v.min() >= 0 and v.max() <= 255 and v.max() > 1, "model expects raw 0-255 pixels, not 1/255 scaled"


def test_prediction_schema_and_probabilities(predictor, test_images):
    r = predictor.predict(test_images.path[0])
    for k in ("fruit", "fruit_conf", "fruit_probs", "freshness", "p_rotten", "freshness_conf", "unsure",
              "latency_ms"):
        assert k in r
    assert r["fruit"] in predictor.fruits and r["freshness"] in ("Fresh", "Rotten")
    assert abs(sum(r["fruit_probs"].values()) - 1) < 1e-4
    assert 0 <= r["p_rotten"] <= 1 and 0.5 <= r["freshness_conf"] <= 1
    assert r["fruit_conf"] == max(r["fruit_probs"].values())


@pytest.mark.parametrize("logit,expected", [(6.0, "Rotten"), (-6.0, "Fresh")])
def test_freshness_label_mapping(predictor, monkeypatch, logit, expected):
    """Regression test for the original app's inverted label: positive rotten logit must read 'Rotten'."""
    monkeypatch.setattr(predictor, "_logits", lambda x: (np.zeros(len(predictor.fruits)), logit))
    r = predictor.predict(Image.new("RGB", (64, 64)))
    assert r["freshness"] == expected
    assert (r["p_rotten"] > 0.5) == (expected == "Rotten")


def test_unsure_flag_on_ambiguous_output(predictor, monkeypatch):
    monkeypatch.setattr(predictor, "_logits", lambda x: (np.zeros(len(predictor.fruits)), 0.0))
    assert predictor.predict(Image.new("RGB", (64, 64)))["unsure"]


def test_flip_tta_is_symmetric(predictor):
    img = Image.fromarray(np.random.default_rng(0).integers(0, 255, (128, 128, 3), dtype=np.uint8))
    a = predictor.predict(img)["p_rotten"]
    b = predictor.predict(img.transpose(Image.FLIP_LEFT_RIGHT))["p_rotten"]
    assert abs(a - b) < 1e-3


@pytest.mark.parametrize("head", ["fruit", "rotten"])
def test_gradcam_both_heads(predictor, test_images, head):
    cam = predictor.gradcam(test_images.path[0], head)
    assert cam.shape == (predictor.size, predictor.size)
    assert np.isfinite(cam).all() and cam.min() >= 0 and cam.max() <= 1
    ov = predictor.overlay(test_images.path[0], cam)
    assert ov.shape == (predictor.size, predictor.size, 3) and ov.dtype == np.uint8


def test_app_matches_training_notebook(predictor, test_images):
    """The app must reproduce the notebook's saved test predictions (same weights, preprocessing, TTA, T)."""
    p = os.path.join(MODEL_DIR, "test_predictions.csv")
    if not os.path.exists(p):
        pytest.skip("test_predictions.csv not in model dir")
    nb = pd.read_csv(p).drop_duplicates("path").set_index("path")  # paper split repeats padded copies
    for path in test_images.path:
        if path in nb.index:
            r = predictor.predict(path)
            assert abs(r["p_rotten"] - nb.loc[path, "p_rotten"]) < 0.01, path
            assert r["fruit"].lower() == nb.loc[path, "pred_fruit"], path


def test_cli_predict_with_gradcam(test_images, tmp_path):
    out = subprocess.run([sys.executable, os.path.join(ROOT, "src", "predict.py"), "--image", test_images.path[0],
                          "--weights", os.path.join(MODEL_DIR, "best.weights.h5"),
                          "--meta", os.path.join(MODEL_DIR, "inference_meta.json"),
                          "--gradcam", "--output_dir", str(tmp_path)], capture_output=True, text=True, cwd=ROOT)
    assert out.returncode == 0, out.stderr[-2000:]
    assert "Fruit     :" in out.stdout and "Freshness :" in out.stdout
    assert len(list(tmp_path.glob("gradcam_*.png"))) == 2

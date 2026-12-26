"""
Inference for the improved model: calibrated probabilities, explicit P(rotten), an 'unsure' flag,
and Grad-CAM for both heads. Used by app.py, src/predict.py, the tests and the evaluation script.

Fixes vs. the original app (see gap analysis):
* freshness label: the head outputs P(rotten); training encodes rotten = 1. The original app treated a
  sigmoid >= 0.5 as "Rotten" while its training code encoded fresh = 1, which inverts the label.
* input: raw [0, 255] pixels, resized exactly like in training; the model applies its own preprocessing.
* probabilities are temperature-scaled on validation data, so "95% confident" means ~95% right.
"""
import json
import os
import time

import numpy as np
import tensorflow as tf
from PIL import Image

from . import FRUIT_CLASSES
from .improved_model import build_model

DEFAULT_WEIGHTS = os.path.join("models", "best.weights.h5")
DEFAULT_META = os.path.join("models", "inference_meta.json")


class Predictor:
    def __init__(self, weights_path=DEFAULT_WEIGHTS, meta_path=DEFAULT_META, config=None, tta=True,
                 min_conf=0.70):
        """`config`: training CONFIG (results.json["config"]); needed when the run changed FILM/BASELINE."""
        meta = json.load(open(meta_path)) if os.path.exists(meta_path) else {}
        cfg = dict(config or {})
        if not cfg and os.path.exists(os.path.join(os.path.dirname(meta_path), "results.json")):
            cfg = json.load(open(os.path.join(os.path.dirname(meta_path), "results.json")))["config"]
        self.fruits = [f.capitalize() for f in meta.get("fruits", [c.lower() for c in FRUIT_CLASSES])]
        self.size = int(meta.get("img_size", cfg.get("IMG_SIZE", 224)))
        self.T_fruit = float(meta.get("T_fruit", 1.0))
        self.T_rotten = float(meta.get("T_rotten", 1.0))
        self.threshold = 0.5  # validation-tuned threshold did not help on test; keep 0.5
        self.tta, self.min_conf = tta, min_conf
        self.model, self.cam_model = build_model(
            len(self.fruits), backbone=meta.get("backbone", cfg.get("BACKBONE", "resnet152v2")),
            img_size=self.size, film=cfg.get("FILM", True), baseline=cfg.get("BASELINE", False),
            weighting=cfg.get("WEIGHTING", "uncertainty"), alpha=cfg.get("ALPHA", 0.5),
            paper_bn=cfg.get("PAPER_BN", False), weights=None)
        if weights_path and os.path.exists(weights_path):
            self.model.load_weights(weights_path)
            self.trained = True
        else:
            self.trained = False

    # ---------- preprocessing (identical to training: decode -> resize(antialias) -> float 0..255) ----
    def preprocess(self, img):
        if isinstance(img, (str, os.PathLike)):
            img = Image.open(img)
        arr = np.asarray(img.convert("RGB"))
        x = tf.image.resize(arr, (self.size, self.size), antialias=True)
        x = tf.cast(tf.cast(x, tf.uint8), tf.float32)
        return x[None]

    def _logits(self, x):
        o = self.model(x, training=False)
        f, r = o["fruit"].numpy()[0], float(o["rotten"].numpy()[0, 0])
        if self.tta:
            o2 = self.model(tf.image.flip_left_right(x), training=False)
            f, r = (f + o2["fruit"].numpy()[0]) / 2, (r + float(o2["rotten"].numpy()[0, 0])) / 2
        return f, r

    def predict(self, img):
        t0 = time.perf_counter()
        x = self.preprocess(img)
        f, r = self._logits(x)
        z = f / self.T_fruit
        pf = np.exp(z - z.max()); pf /= pf.sum()
        p_rot = float(1 / (1 + np.exp(-r / self.T_rotten)))
        k = int(pf.argmax())
        is_rotten = p_rot >= self.threshold
        fresh_conf = p_rot if is_rotten else 1 - p_rot
        return dict(
            fruit=self.fruits[k], fruit_conf=float(pf[k]),
            fruit_probs={c: float(p) for c, p in zip(self.fruits, pf)},
            freshness="Rotten" if is_rotten else "Fresh", p_rotten=p_rot, freshness_conf=float(fresh_conf),
            unsure=bool(pf[k] < self.min_conf or fresh_conf < self.min_conf),
            latency_ms=(time.perf_counter() - t0) * 1000,
        )

    # ---------- Grad-CAM for one head, explaining the predicted class ----------
    def gradcam(self, img, head="fruit"):
        x = tf.convert_to_tensor(self.preprocess(img))
        with tf.GradientTape() as tape:
            fmap, fruit, rotten = self.cam_model(x, training=False)
            tape.watch(fmap)
            if head == "fruit":
                score = fruit[0, tf.argmax(fruit[0])]
            else:
                score = rotten[0, 0] if rotten[0, 0] >= 0 else -rotten[0, 0]
        g = tape.gradient(score, fmap)[0]
        cam = tf.nn.relu(tf.reduce_sum(tf.reduce_mean(g, (0, 1)) * fmap[0], -1)).numpy()
        cam = tf.image.resize(cam[..., None], (self.size, self.size)).numpy()[..., 0]
        return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    def overlay(self, img, cam, alpha=0.45):
        import matplotlib.cm as cm
        if isinstance(img, (str, os.PathLike)):
            img = Image.open(img)
        base = np.asarray(img.convert("RGB").resize((self.size, self.size)), dtype=np.float32)
        heat = cm.jet(cam)[..., :3] * 255
        return ((1 - alpha) * base + alpha * heat).clip(0, 255).astype(np.uint8)

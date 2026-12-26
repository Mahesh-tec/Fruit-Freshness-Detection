"""End-to-end tests of the Streamlit app: UI flow (AppTest) and the running web server (HTTP)."""
import os
import shutil
import socket
import subprocess
import sys
import time

import pytest
import requests
from streamlit.testing.v1 import AppTest

from conftest import MODEL_DIR, ROOT, needs_weights

APP = os.path.join(ROOT, "app.py")


def _app(monkeypatch, model_dir, sample_dir):
    monkeypatch.setenv("FRUIT_MODEL_DIR", str(model_dir))
    monkeypatch.setenv("FRUIT_SAMPLE_DIR", str(sample_dir))
    at = AppTest.from_file(APP, default_timeout=300)
    at.run()
    assert not at.exception, at.exception
    return at


def test_app_starts_without_errors(monkeypatch, tmp_path):
    at = _app(monkeypatch, MODEL_DIR, tmp_path)
    assert any("Fresh vs Rotten" in m.value for m in at.markdown)
    assert [o for o in at.radio[0].options][:2] == ["📁 Upload Image", "📷 Live Camera Feed"]


def test_app_reports_missing_weights(monkeypatch, tmp_path, test_images):
    shutil.copy(test_images.path[0], tmp_path / "x.jpg")
    at = _app(monkeypatch, tmp_path / "no_model", tmp_path)
    at.radio[0].set_value("🧪 Sample Image").run()
    at.button[0].click().run()
    assert any("not found" in e.value for e in at.error)


@needs_weights
def test_app_classifies_every_sample(monkeypatch, tmp_path, test_images):
    """Drive the UI like a user: pick each labelled sample, click Classify, read both result cards."""
    from src.inference import Predictor
    ref = Predictor(os.path.join(MODEL_DIR, "best.weights.h5"), os.path.join(MODEL_DIR, "inference_meta.json"))
    names = []
    for i, r in test_images.iterrows():
        name = f"{i:02d}_{'rotten' if r.rotten else 'fresh'}_{r.fruit}.jpg"
        shutil.copy(r.path, tmp_path / name); names.append((name, r.path))
    at = _app(monkeypatch, MODEL_DIR, tmp_path)
    at.radio[0].set_value("🧪 Sample Image").run()
    for name, path in names:
        at.selectbox[0].set_value(name).run()
        at.button[0].click().run()
        assert not at.exception, at.exception
        html = " ".join(m.value for m in at.markdown)
        exp = ref.predict(path)
        assert f"id='fruit-label'>{exp['fruit']}<" in html
        assert f"id='freshness-label'>{exp['freshness']}<" in html
        assert any("Inference time" in c.value for c in at.caption)
        assert len(at.image) >= 3, "input image plus two Grad-CAM overlays"


def _free_port():
    s = socket.socket(); s.bind(("127.0.0.1", 0)); p = s.getsockname()[1]; s.close(); return p


@pytest.fixture(scope="module")
def server():
    port = _free_port()
    env = dict(os.environ, FRUIT_MODEL_DIR=MODEL_DIR)
    proc = subprocess.Popen([sys.executable, "-m", "streamlit", "run", APP, "--server.headless", "true",
                             "--server.port", str(port), "--browser.gatherUsageStats", "false"],
                            cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    base = f"http://127.0.0.1:{port}"
    for _ in range(120):
        try:
            if requests.get(base + "/_stcore/health", timeout=2).status_code == 200:
                break
        except requests.ConnectionError:
            time.sleep(1)
    yield base
    proc.terminate(); proc.wait(20)


def test_server_health(server):
    r = requests.get(server + "/_stcore/health", timeout=10)
    assert r.status_code == 200 and r.text.strip() == "ok"


def test_server_serves_page(server):
    r = requests.get(server + "/", timeout=10)
    assert r.status_code == 200 and "<div id=\"root\"" in r.text

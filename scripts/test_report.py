"""Run the automated test suite and write a readable test report (Markdown + JUnit XML).

Usage: FRUIT_MODEL_DIR=models python scripts/test_report.py --out test_results
"""
import argparse
import datetime
import os
import platform
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DESCRIBE = {
    "test_weights_load_and_classes_match_meta": "Trained weights load; class list and image size match the training run",
    "test_preprocess_matches_training": "App preprocessing matches training (raw 0-255 pixels, same resize)",
    "test_prediction_schema_and_probabilities": "Prediction has all fields; probabilities are valid",
    "test_freshness_label_mapping": "Positive rotten score shows 'Rotten', negative shows 'Fresh' (original app had this inverted)",
    "test_unsure_flag_on_ambiguous_output": "Ambiguous outputs are flagged 'unsure'",
    "test_flip_tta_is_symmetric": "Flip test-time augmentation gives the same answer for mirrored images",
    "test_gradcam_both_heads": "Grad-CAM heatmaps for both heads are valid and overlay correctly",
    "test_app_matches_training_notebook": "App reproduces the training notebook's saved test predictions",
    "test_cli_predict_with_gradcam": "Command-line predictor runs and saves two Grad-CAM images",
    "test_app_starts_without_errors": "Web app page loads without errors",
    "test_app_reports_missing_weights": "Web app shows a clear error when weights are missing",
    "test_app_classifies_every_sample": "Web app UI: pick each labelled sample, click Classify, both result cards and Grad-CAMs appear",
    "test_server_health": "Running web server answers its health check",
    "test_server_serves_page": "Running web server serves the app page",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="test_results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    xml = os.path.join(os.path.abspath(a.out), "junit.xml")
    t0 = datetime.datetime.now()
    rc = subprocess.call([sys.executable, "-m", "pytest", "tests", "-v", "-p", "no:cacheprovider",
                          "-W", "ignore::DeprecationWarning", f"--junitxml={xml}"], cwd=ROOT)
    rows, n = [], dict(passed=0, failed=0, skipped=0)
    for tc in ET.parse(xml).getroot().iter("testcase"):
        name = tc.get("name"); base = name.split("[")[0]
        st = "failed" if tc.find("failure") is not None or tc.find("error") is not None else \
             "skipped" if tc.find("skipped") is not None else "passed"
        n[st] += 1
        note = ""
        if st != "passed":
            el = tc.find("failure") if tc.find("failure") is not None else tc.find("error") \
                if tc.find("error") is not None else tc.find("skipped")
            note = (el.get("message") or "").splitlines()[0][:120] if el is not None else ""
        icon = {"passed": "PASS", "failed": "FAIL", "skipped": "SKIP"}[st]
        rows.append(f"| {tc.get('classname').split('.')[-1]} | {name} | {DESCRIBE.get(base, '')} | {icon} "
                    f"| {float(tc.get('time', 0)):.1f}s | {note} |")
    md = [f"# Automated test report\n",
          f"Date: {t0:%Y-%m-%d %H:%M} · Python {platform.python_version()} · "
          f"model folder: `{os.environ.get('FRUIT_MODEL_DIR', 'models')}`\n",
          f"**{n['passed']} passed, {n['failed']} failed, {n['skipped']} skipped**\n",
          "| File | Test | What it checks | Result | Time | Note |", "|---|---|---|---|---|---|"] + rows
    open(os.path.join(a.out, "test_report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md))
    sys.exit(rc)


if __name__ == "__main__":
    main()

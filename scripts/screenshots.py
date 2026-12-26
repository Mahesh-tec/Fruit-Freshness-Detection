"""Screenshot the running app classifying one fresh and one rotten sample.
Usage: python scripts/screenshots.py --url http://localhost:8501 --out test_results"""
import argparse
import os

from playwright.sync_api import sync_playwright

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://localhost:8501")
ap.add_argument("--samples", default=os.environ.get("FRUIT_SAMPLE_DIR", os.path.join(ROOT, "samples")))
ap.add_argument("--out", default="test_results")
ap.add_argument("--chrome", default=os.environ.get("CHROME_PATH"), help="optional browser executable")
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
samples = sorted(os.listdir(a.samples))
picks = [s for s in samples if "fresh" in s][:1] + [s for s in samples if "rotten" in s][:1]
with sync_playwright() as p:
    b = p.chromium.launch(executable_path=a.chrome, args=["--no-sandbox"]) if a.chrome else p.chromium.launch()
    pg = b.new_page(viewport={"width": 1100, "height": 1900})
    for s in picks:
        pg.goto(a.url, wait_until="networkidle")
        pg.get_by_text("Sample Image").click()
        box = pg.get_by_role("combobox").first          # works for old (baseweb) and new (react-aria) selectboxes
        box.click()
        box.fill(os.path.splitext(s)[0])
        pg.get_by_role("option", name=s).first.click()
        pg.get_by_role("button", name="Classify").click()
        pg.get_by_text("Freshness head").first.wait_for(timeout=180000)
        pg.wait_for_timeout(1500)
        out = os.path.join(a.out, f"app_screenshot_{os.path.splitext(s)[0]}.png")
        pg.screenshot(path=out, full_page=True)
        print(s, "->", pg.locator("#fruit-label").inner_text(), "/", pg.locator("#freshness-label").inner_text(), "->", out)
    b.close()

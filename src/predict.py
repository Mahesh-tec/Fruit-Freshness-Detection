"""
Command-line prediction with the improved model.
Usage:
    python src/predict.py --image path/to/sample.jpg [--gradcam]
"""
import argparse
import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))


def main():
    ap = argparse.ArgumentParser(description="Predict fruit type and freshness (improved multi-task model)")
    ap.add_argument("--image", required=True)
    ap.add_argument("--weights", default="models/best.weights.h5")
    ap.add_argument("--meta", default="models/inference_meta.json")
    ap.add_argument("--gradcam", action="store_true")
    ap.add_argument("--output_dir", default="results")
    a = ap.parse_args()

    from src.inference import Predictor
    p = Predictor(a.weights, a.meta)
    if not p.trained:
        sys.exit(f"Weights not found at {a.weights}; copy best.weights.h5 from the Kaggle run output.")
    r = p.predict(a.image)
    print(f"Fruit     : {r['fruit']} ({r['fruit_conf'] * 100:.2f}%)")
    print(f"Freshness : {r['freshness']} (P(rotten) = {r['p_rotten'] * 100:.2f}%)")
    if r["unsure"]:
        print("Warning   : low confidence, check manually")
    if a.gradcam:
        from PIL import Image
        os.makedirs(a.output_dir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(a.image))[0]
        for head in ("fruit", "rotten"):
            out = os.path.join(a.output_dir, f"gradcam_{stem}_{head}.png")
            Image.fromarray(p.overlay(a.image, p.gradcam(a.image, head))).save(out)
            print("Saved", out)


if __name__ == "__main__":
    main()

# Improved app: running and testing

This version of the app serves the **improved multi-task model** (two-stage fine-tuning, uncertainty task
weighting, temperature-calibrated confidence, flip test-time augmentation) trained with
`improved_multitask_freshness.ipynb` (Run G / Run B).

## What changed vs. the original app
| Area | Original | Improved |
|---|---|---|
| Model | `models/ResNet152.keras` (not published) | `models/best.weights.h5` + `inference_meta.json` + `results.json` from your training run |
| Freshness label | sigmoid ≥ 0.5 shown as "Rotten" while training encoded fresh = 1 (inverted) | head outputs P(rotten) explicitly; tested both ways |
| Preprocessing | `/255` scaling | same resize and raw 0–255 pixels as training (the model normalises inside) |
| Confidence | raw softmax | temperature-scaled on validation; "unsure" warning below 70% |
| Grad-CAM | fruit head | both heads (fruit and freshness) |
| New files | — | `src/improved_model.py`, `src/inference.py`, `scripts/evaluate_app.py`, `scripts/test_report.py`, `scripts/screenshots.py`, `tests/` |

## Run the app
```bash
pip install -r requirements.txt
# copy best.weights.h5, inference_meta.json, results.json (and split.csv, test_predictions.csv) into models/
streamlit run app.py            # or: FRUIT_MODEL_DIR=/path/to/run streamlit run app.py
python src/predict.py --image some_fruit.jpg --gradcam
```
Optional: put a few `.jpg` files in `samples/` (or set `FRUIT_SAMPLE_DIR`) to enable the "Sample Image" mode.

## Test
```bash
FRUIT_MODEL_DIR=models python scripts/test_report.py --out test_results     # 16 automated tests -> test_report.md
python scripts/evaluate_app.py --model_dir models --out test_results        # test-set accuracy through the app
python scripts/screenshots.py --out test_results                            # needs a running app + playwright
```
On Kaggle, `RunApp_tests.ipynb` does all of this in one Run All.

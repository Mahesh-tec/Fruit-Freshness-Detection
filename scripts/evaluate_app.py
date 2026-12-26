"""
Evaluate the deployed app's inference path (src/inference.Predictor) on the held-out test split.

It runs the exact code the web app runs (same preprocessing, flip-TTA and temperature scaling), so the
numbers are the app's accuracy, not just the notebook's.

Usage:
  python scripts/evaluate_app.py --model_dir models --split models/split.csv --out test_results
  # if the split was made on another machine, map its image paths:
  python scripts/evaluate_app.py ... --path_from /kaggle/input/... --path_to /data/fresh-and-stale
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from src.inference import Predictor  # noqa: E402


def confusion(y, p, labels):
    m = pd.crosstab(pd.Categorical(y, labels), pd.Categorical(p, labels), dropna=False)
    m.index.name, m.columns.name = "true", "predicted"
    return m


def md_table(m):
    head = "| true \\ predicted | " + " | ".join(map(str, m.columns)) + " |"
    sep = "|---" * (len(m.columns) + 1) + "|"
    return "\n".join([head, sep] + [f"| {i} | " + " | ".join(str(int(v)) for v in r) + " |" for i, r in m.iterrows()])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_dir", default="models")
    ap.add_argument("--split", default=None, help="split.csv from the training run (default: model_dir/split.csv)")
    ap.add_argument("--subset", default="test")
    ap.add_argument("--path_from", default=None)
    ap.add_argument("--path_to", default=None)
    ap.add_argument("--limit", type=int, default=0, help="evaluate only N images (quick check)")
    ap.add_argument("--out", default="test_results")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    pred = Predictor(os.path.join(a.model_dir, "best.weights.h5"), os.path.join(a.model_dir, "inference_meta.json"))
    assert pred.trained, "best.weights.h5 not found in " + a.model_dir
    df = pd.read_csv(a.split or os.path.join(a.model_dir, "split.csv"))
    df = df[df.split == a.subset].reset_index(drop=True)
    if a.path_from:
        df["path"] = df.path.str.replace(a.path_from, a.path_to, regex=False)
    if a.limit:
        df = df.sample(min(a.limit, len(df)), random_state=0).reset_index(drop=True)

    rows, t0 = [], time.time()
    for i, r in df.iterrows():
        o = pred.predict(r.path)
        rows.append(dict(path=r.path, fruit=r.fruit.capitalize(), rotten=int(r.rotten),
                         pred_fruit=o["fruit"], pred_rotten=int(o["freshness"] == "Rotten"),
                         p_rotten=o["p_rotten"], fruit_conf=o["fruit_conf"], unsure=o["unsure"],
                         latency_ms=o["latency_ms"]))
        if (i + 1) % 250 == 0:
            print(f"{i + 1}/{len(df)} images, {time.time() - t0:.0f}s", flush=True)
    R = pd.DataFrame(rows)
    R["fruit_ok"] = R.fruit == R.pred_fruit
    R["fresh_ok"] = R.rotten == R.pred_rotten
    R["joint_ok"] = R.fruit_ok & R.fresh_ok
    R.to_csv(os.path.join(a.out, "app_test_predictions.csv"), index=False)

    try:
        from sklearn.metrics import roc_auc_score
        auc = float(roc_auc_score(R.rotten, R.p_rotten)) if R.rotten.nunique() == 2 else None
    except ImportError:
        auc = None
    tp = int(((R.rotten == 1) & (R.pred_rotten == 1)).sum()); fn = int(((R.rotten == 1) & (R.pred_rotten == 0)).sum())
    fp = int(((R.rotten == 0) & (R.pred_rotten == 1)).sum()); tn = int(((R.rotten == 0) & (R.pred_rotten == 0)).sum())
    lat = R.latency_ms.iloc[min(5, len(R) - 1):]  # skip warm-up calls
    S = dict(
        images=len(R), fruit_acc=R.fruit_ok.mean(), freshness_acc=R.fresh_ok.mean(), joint_acc=R.joint_ok.mean(),
        freshness_auc=auc, rotten_recall=tp / max(tp + fn, 1), rotten_precision=tp / max(tp + fp, 1),
        rotten_called_fresh=fn, fresh_called_rotten=fp,
        unsure_rate=R.unsure.mean(), acc_when_confident=R[~R.unsure].joint_ok.mean() if (~R.unsure).any() else None,
        latency_ms_median=float(lat.median()), latency_ms_p95=float(lat.quantile(0.95)),
        per_fruit={f: dict(n=int(len(g)), fruit_acc=float(g.fruit_ok.mean()), freshness_acc=float(g.fresh_ok.mean()))
                   for f, g in R.groupby("fruit")},
    )
    S = json.loads(json.dumps(S, default=float))
    json.dump(S, open(os.path.join(a.out, "app_test_metrics.json"), "w"), indent=2)
    cf = confusion(R.fruit, R.pred_fruit, pred.fruits)
    cr = confusion(np.where(R.rotten == 1, "Rotten", "Fresh"), np.where(R.pred_rotten == 1, "Rotten", "Fresh"),
                   ["Fresh", "Rotten"])
    cf.to_csv(os.path.join(a.out, "confusion_fruit.csv")); cr.to_csv(os.path.join(a.out, "confusion_freshness.csv"))

    pct = lambda v: "n/a" if v is None else f"{100 * v:.2f}%"
    md = [f"# App test-set evaluation\n", f"Model: `{a.model_dir}` · subset: `{a.subset}` · images: {S['images']}\n",
          "| Metric | Value |", "|---|---|",
          f"| Fruit accuracy | {pct(S['fruit_acc'])} |", f"| Freshness accuracy | {pct(S['freshness_acc'])} |",
          f"| Joint accuracy (both right) | {pct(S['joint_acc'])} |",
          f"| Freshness ROC-AUC | {'n/a' if auc is None else f'{auc:.4f}'} |",
          f"| Rotten recall / precision | {pct(S['rotten_recall'])} / {pct(S['rotten_precision'])} |",
          f"| Rotten called fresh / fresh called rotten | {fn} / {fp} |",
          f"| Flagged 'unsure' | {pct(S['unsure_rate'])} |",
          f"| Joint accuracy on confident predictions | {pct(S['acc_when_confident'])} |",
          f"| Latency per image (median / p95) | {S['latency_ms_median']:.0f} ms / {S['latency_ms_p95']:.0f} ms |",
          "\n## Per fruit\n", "| Fruit | Images | Fruit acc | Freshness acc |", "|---|---|---|---|"]
    md += [f"| {f} | {v['n']} | {pct(v['fruit_acc'])} | {pct(v['freshness_acc'])} |" for f, v in S["per_fruit"].items()]
    md += ["\n## Confusion matrix: fruit\n", md_table(cf), "\n## Confusion matrix: freshness\n", md_table(cr)]
    open(os.path.join(a.out, "app_test_report.md"), "w").write("\n".join(md) + "\n")
    print("\n".join(md[:14]))


if __name__ == "__main__":
    main()

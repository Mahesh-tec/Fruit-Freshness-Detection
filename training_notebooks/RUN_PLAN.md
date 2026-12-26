# How to run the experiments (Kaggle, GPU P100 or T4)

1. New Kaggle notebook, Accelerator = GPU, Internet on.
2. Add dataset: "Fresh and Stale Classification" (swoyam2609/fresh-and-stale-classification).
3. Upload `improved_multitask_freshness.ipynb`, edit the CONFIG cell, Run All. Results land in /kaggle/working/run/results.json.

Run each row below as a separate notebook version (change only CONFIG). Use `test_calibrated` numbers for the improved runs.

| Run | PROTOCOL | BACKBONE | Other settings | Purpose |
| --- | --- | --- | --- | --- |
| A | paper | resnet152v2 | BASELINE=True | Reproduce the paper (expect about 97% freshness) |
| B | paper | resnet152v2 | defaults | Same model and split, our training: the direct "beats 97.27%" result |
| C | paper | efficientnetv2s | defaults | Stronger backbone, same split |
| D | paper | efficientnetv2s | IMG_SIZE=320 | Higher resolution |
| E | clean | resnet152v2 | BASELINE=True | Paper recipe without leakage |
| F | clean | best of B to D | defaults | Honest headline number |
| G | clean | same as F | FILM=False | Ablation: fruit-conditioned head |
| H | clean | same as F | WEIGHTING=fixed, ALPHA=0.7 | Ablation: learned vs fixed loss weights |

Repeat A, B, E, F with SEED=1 and SEED=2 and report mean and standard deviation.

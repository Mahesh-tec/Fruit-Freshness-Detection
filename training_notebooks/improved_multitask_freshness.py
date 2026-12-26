# %% [markdown]
# # Improved multi-task fruit type + freshness model (built on Hossen et al., ICCIT 2025)
#
# Starts from the authors' Keras pipeline (`notebooks/fruit_freshness_multitask_xai.ipynb`) and changes
# only what limits freshness accuracy or makes the evaluation unreliable:
#
# | # | Base code | This notebook |
# |---|---|---|
# | 1 | Loss weights fruit 0.7 / freshness 0.3 | Learned uncertainty weighting (Kendall et al., 2018), or any fixed alpha |
# | 2 | Pixels scaled to [0, 1] for every backbone | Each backbone gets its own preprocessing, inside the model |
# | 3 | Batch 4, 8 epochs, last 30 layers unfrozen | Batch 32, two-stage fine-tuning, cosine LR, AdamW, BatchNorm kept in inference mode |
# | 4 | Class weights computed but never used | Per-sample weights for every fruit x freshness cell |
# | 5 | Freshness head ignores the fruit type | Fruit-conditioned (FiLM) freshness head: rot looks different on each produce type |
# | 6 | Fixed 0.5 threshold, single view | Threshold and temperature tuned on validation, flip test-time augmentation |
# | 7 | Augmented copies made before the split (leakage) | `PROTOCOL="paper"` reproduces their split for a direct comparison; `PROTOCOL="clean"` groups near-duplicates first |
# | 8 | Freshness label: training fresh=1, app treats output>=0.5 as rotten | One explicit target, `rotten` = 1, used everywhere |
#
# Run on Kaggle with GPU, dataset "fresh-and-stale-classification" attached.
# To compare fairly with the paper's 97.27%, run the paper's own model with `BASELINE=True` on the same split.

# %%
import argparse, json, math, os, random, sys, time
from collections import defaultdict

import numpy as np
import pandas as pd
import tensorflow as tf
import keras
from keras import layers
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

CONFIG = dict(
    DATA_ROOT="/kaggle/input/fresh-and-stale-classification",
    OUT="/kaggle/working/run",
    PROTOCOL="paper",          # "paper" = their 70/15/15 split incl. their balancing; "clean" = near-duplicate-aware split
    BACKBONE="resnet152v2",    # resnet152v2 | efficientnetv2s | efficientnetv2b0 | convnext_tiny | densenet121
    IMG_SIZE=224,              # try 299 or 320: small rot spots are easier to see
    WEIGHTS="imagenet",        # None only for smoke tests
    BASELINE=False,            # True = the paper's recipe (0.7/0.3, [0,1] input, batch 4, 8 epochs, no FiLM)
    WEIGHTING="uncertainty",   # "uncertainty" | "fixed"
    ALPHA=0.5,                 # fruit weight when WEIGHTING="fixed"
    FILM=True,                 # fruit-conditioned freshness head
    BATCH=32,
    HEAD_EPOCHS=3,             # stage 1: backbone frozen
    FT_EPOCHS=20,              # stage 2: fine-tune top of backbone
    UNFREEZE_FRAC=0.5,         # fraction of backbone layers (from the top) unfrozen in stage 2
    HEAD_LR=1e-3, FT_LR=1e-4, WEIGHT_DECAY=1e-4,
    LABEL_SMOOTHING=0.05,
    PATIENCE=5,
    TTA=True,
    SEED=42,
    MAX_PER_CLASS=0,           # >0 subsamples each fruit x freshness cell (debugging / CPU runs)
    FAST=False,                # True = quick preset for CPU or short GPU sessions (see below)
    CACHE=True,                # keep decoded, resized images in RAM after the first epoch
    PAPER_BN=False,            # True = exact replica of the base code: backbone BatchNorm keeps updating (batch 4)
)
if "ipykernel" not in sys.modules:  # allow `python improved_multitask_freshness.py --BACKBONE efficientnetv2s ...`
    p = argparse.ArgumentParser()
    for k, v in CONFIG.items():
        p.add_argument(f"--{k}", default=v, type=(lambda s: None if s == "None" else s) if v is None
                       else (lambda s: s.lower() in ("1", "true", "yes")) if isinstance(v, bool) else type(v))
    CONFIG.update({k: (None if v == "None" else v) for k, v in vars(p.parse_args()).items()})
C = CONFIG
if C["FAST"]:  # ~15 min per run on a T4: same backbone, 160 px, at most 600 images per cell, fewer epochs.
    # Applied before BASELINE so a FAST baseline (run A) and FAST improved run (run B) use the same data.
    C.update(IMG_SIZE=160, HEAD_EPOCHS=2, FT_EPOCHS=8, UNFREEZE_FRAC=0.3, PATIENCE=3,
             MAX_PER_CLASS=C["MAX_PER_CLASS"] or 600)
if C["BASELINE"]:
    C.update(WEIGHTING="fixed", ALPHA=0.7, FILM=False, BATCH=4, HEAD_EPOCHS=0, FT_EPOCHS=8, TTA=False,
             FT_LR=5e-4, UNFREEZE_FRAC=None)
os.makedirs(C["OUT"], exist_ok=True)
random.seed(C["SEED"]); np.random.seed(C["SEED"]); tf.random.set_seed(C["SEED"])
GPU = bool(tf.config.list_physical_devices("GPU"))
if GPU and not C["BASELINE"]:
    keras.mixed_precision.set_global_policy("mixed_float16")
print(json.dumps(C, indent=1), "GPU:", GPU)

# %% [markdown]
# ## 1. Load the dataset (same folder parsing as the authors' `normalize_fruit_name`)

# %%
FIX = {"tamto": "tomato", "patato": "potato", "bittergroud": "bittergourd", "apsicum": "capsicum",
       "apples": "apple", "oranges": "orange", "bananas": "banana", "tomatos": "tomato",
       "potatos": "potato", "cucumbers": "cucumber"}
TARGET_FRUITS = ["apple", "banana", "bittergourd", "capsicum", "cucumber", "okra", "orange", "potato", "tomato"]


def parse_folder(name):
    n = name.lower().strip()
    if n.startswith("fresh"):
        return FIX.get(n[5:].strip(), n[5:].strip()), 0
    if n.startswith("rotten") or n.startswith("stale"):
        k = 6 if n.startswith("rotten") else 5
        return FIX.get(n[k:].strip(), n[k:].strip()), 1
    return None


def load_index(root):
    rows = []
    for sub in ("Train", "Test"):
        base = os.path.join(root, "dataset", sub)
        if not os.path.isdir(base):
            continue
        for folder in sorted(os.listdir(base)):
            parsed = parse_folder(folder)
            if parsed is None:
                continue
            fruit, rotten = parsed
            for f in sorted(os.listdir(os.path.join(base, folder))):
                if f.lower().endswith((".png", ".jpg", ".jpeg", ".bmp")):
                    rows.append(dict(path=os.path.join(base, folder, f), fruit=fruit, rotten=rotten))
    df = pd.DataFrame(rows)
    df = df[df.fruit.isin(TARGET_FRUITS)].reset_index(drop=True)
    if df.empty:
        raise FileNotFoundError(f"No images under {root}/dataset/(Train|Test)")
    return df


def find_data_root(root):
    """Kaggle mounts datasets at /kaggle/input/<slug> or /kaggle/input/datasets/<owner>/<slug>: search for dataset/Train."""
    if os.path.isdir(os.path.join(root, "dataset", "Train")):
        return root
    for base in ("/kaggle/input", os.path.dirname(root.rstrip("/"))):
        for dirpath, dirnames, _ in os.walk(base):
            if os.path.basename(dirpath) == "dataset" and "Train" in dirnames:
                return os.path.dirname(dirpath)
            if dirpath.count(os.sep) - base.count(os.sep) > 4:
                dirnames[:] = []
    raise FileNotFoundError(f"No dataset/Train folder found under {root} or /kaggle/input")


C["DATA_ROOT"] = find_data_root(C["DATA_ROOT"])
print("Using data from", C["DATA_ROOT"])
df_all = load_index(C["DATA_ROOT"])
if C["MAX_PER_CLASS"]:
    df_all = pd.concat([g.sample(min(len(g), C["MAX_PER_CLASS"]), random_state=C["SEED"])
                        for _, g in df_all.groupby(["fruit", "rotten"])]).reset_index(drop=True)
FRUITS = sorted(df_all.fruit.unique())
print(len(df_all), "images"); print(df_all.groupby(["fruit", "rotten"]).size().unstack())

# %% [markdown]
# ## 2. Split
# `paper`: the authors' `apply_smart_balancing` + `create_stratified_splits`, reproduced exactly
# (cap 3,000 per fruit; minority fruits padded to 800 with copies; random stratified 70/15/15).
# `clean`: every original image kept once; near-duplicates (perceptual hash within 6 bits) stay in one split.

# %%
def paper_balancing(df, seed=42):
    out = []
    for fruit in df.fruit.unique():
        d = df[df.fruit == fruit].copy()
        if len(d) >= 800:
            n = min(3000, len(d))
            fresh, rot = d[d.rotten == 0], d[d.rotten == 1]
            n_fresh = max(1, int(n * len(fresh) / len(d))); n_rot = n - n_fresh
            out.append(pd.concat([fresh.sample(min(n_fresh, len(fresh)), random_state=seed),
                                  rot.sample(min(n_rot, len(rot)), random_state=seed)]).assign(copy=0))
        else:
            need = 800 - len(d)
            reps = [d.assign(copy=0)]
            per = max(1, need // len(d))
            reps += [d.assign(copy=i + 1) for i in range(per)]
            extra = need - per * len(d)
            if extra > 0:
                reps.append(d.iloc[np.arange(extra) % len(d)].assign(copy=per + 1))
            out.append(pd.concat(reps))
    return pd.concat(out, ignore_index=True)


def paper_split(df, seed=42):
    key = df.fruit + "_" + df.rotten.astype(str)
    tr, tmp = train_test_split(df.index, test_size=0.3, stratify=key, random_state=seed)
    va, te = train_test_split(tmp, test_size=0.5, stratify=key[tmp], random_state=seed)
    s = pd.Series("train", index=df.index); s[va] = "val"; s[te] = "test"
    return s


def phash_groups(paths, max_dist=6):
    import imagehash
    from PIL import Image
    hs = []
    for p in paths:
        with Image.open(p) as im:
            hs.append(int(str(imagehash.phash(im.convert("RGB"))), 16))
    parent = list(range(len(hs)))
    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]; a = parent[a]
        return a
    k = max_dist + 1
    bounds = [int(b) for b in np.linspace(0, 64, k + 1)]
    for c in range(k):  # pigeonhole: hashes within max_dist bits share one identical chunk
        lo, hi = bounds[c], bounds[c + 1]
        buckets = defaultdict(list)
        for i, h in enumerate(hs):
            buckets[(h >> lo) & ((1 << (hi - lo)) - 1)].append(i)
        for idx in buckets.values():
            for x in range(len(idx)):
                for y in idx[x + 1:]:
                    if bin(hs[idx[x]] ^ hs[y]).count("1") <= max_dist:
                        ra, rb = find(idx[x]), find(y)
                        if ra != rb:
                            parent[max(ra, rb)] = min(ra, rb)
    return np.array([find(i) for i in range(len(hs))])


def clean_split(df, seed=42):
    groups = phash_groups(df.path.tolist())
    y = (df.fruit + "_" + df.rotten.astype(str)).values
    s = np.array(["train"] * len(df), dtype=object)
    rest, te = next(StratifiedGroupKFold(7, shuffle=True, random_state=seed).split(df, y, groups))
    s[te] = "test"
    _, va = next(StratifiedGroupKFold(6, shuffle=True, random_state=seed + 1).split(rest, y[rest], groups[rest]))
    s[rest[va]] = "val"
    return pd.Series(s, index=df.index), groups


if C["PROTOCOL"] == "paper":
    df = paper_balancing(df_all, C["SEED"])
    df["split"] = paper_split(df, C["SEED"])
    leaked = df[df.split == "test"].path.isin(df[df.split == "train"].path).sum()
    print(f"Paper protocol: {leaked} of {(df.split == 'test').sum()} test rows are copies of training images")
else:
    df = df_all.assign(copy=0)
    df["split"], df["group"] = clean_split(df, C["SEED"])
    print("Clean protocol: groups crossing splits =", int((df.groupby("group").split.nunique() > 1).sum()))
df.to_csv(os.path.join(C["OUT"], "split.csv"), index=False)
print(df.split.value_counts())

# %% [markdown]
# ## 3. Input pipeline: raw [0, 255] images in, backbone-specific preprocessing inside the model.
# Per-sample weights balance every fruit x freshness cell (the class weights the base code never applied).

# %%
S, F2I = C["IMG_SIZE"], {f: i for i, f in enumerate(FRUITS)}
AUTOTUNE = tf.data.AUTOTUNE


def make_ds(d, training):
    cell = d.fruit + "_" + d.rotten.astype(str)
    w = (len(d) / (cell.nunique() * cell.map(cell.value_counts()))).astype("float32").values
    if C["BASELINE"]:
        w = np.ones(len(d), "float32")  # the base code trained without weights
    ds = tf.data.Dataset.from_tensor_slices((d.path.values, d.fruit.map(F2I).values.astype("int32"),
                                             d.rotten.values.astype("float32"), w))
    def load(p, f, r, w):
        img = tf.io.decode_image(tf.io.read_file(p), channels=3, expand_animations=False)
        img = tf.cast(tf.image.resize(img, (S, S), antialias=True), tf.uint8)  # uint8 keeps the RAM cache small
        y = {"fruit": tf.one_hot(f, len(FRUITS)), "rotten": tf.reshape(r, (1,))}
        return img, y, w

    ds = ds.map(load, num_parallel_calls=AUTOTUNE)
    if C["CACHE"]:  # decode + resize JPEGs once instead of every epoch
        ds = ds.cache()
    if training:
        ds = ds.shuffle(min(len(d), 4096), seed=C["SEED"], reshuffle_each_iteration=True)
    ds = ds.map(lambda x, y, w: (tf.cast(x, tf.float32), y, w), num_parallel_calls=AUTOTUNE)
    return ds.batch(C["BATCH"]).prefetch(AUTOTUNE)


tr_df, va_df, te_df = (df[df.split == s].reset_index(drop=True) for s in ("train", "val", "test"))
ds_tr, ds_va, ds_te = make_ds(tr_df, True), make_ds(va_df, False), make_ds(te_df, False)

# %% [markdown]
# ## 4. Model: backbone -> shared trunk -> fruit head -> fruit-conditioned (FiLM) freshness head

# %%
A = keras.applications
BACKBONES = {  # constructor, preprocessing to apply to [0,255] input
    "resnet152v2": (A.ResNet152V2, lambda x: layers.Rescaling(1 / 127.5, offset=-1)(x)),
    "efficientnetv2s": (A.EfficientNetV2S, lambda x: x),      # includes its own preprocessing
    "efficientnetv2b0": (A.EfficientNetV2B0, lambda x: x),
    "convnext_tiny": (A.ConvNeXtTiny, lambda x: x),           # includes its own preprocessing
    "densenet121": (A.DenseNet121, lambda x: layers.Normalization(
        mean=[0.485 * 255, 0.456 * 255, 0.406 * 255], variance=[(0.229 * 255) ** 2, (0.224 * 255) ** 2,
                                                                  (0.225 * 255) ** 2])(x)),
}


class MultiTaskModel(keras.Model):
    """Functional model with a custom loss: uncertainty-weighted or fixed-weight sum of the two tasks."""

    def __init__(self, *args, weighting="uncertainty", alpha=0.5, smoothing=0.05, **kw):
        super().__init__(*args, **kw)
        self.weighting, self.alpha, self.smoothing = weighting, alpha, smoothing
        self.s_fruit = self.add_weight(shape=(), initializer="zeros", name="log_var_fruit",
                                       trainable=weighting == "uncertainty")
        self.s_rotten = self.add_weight(shape=(), initializer="zeros", name="log_var_rotten",
                                        trainable=weighting == "uncertainty")

    def compute_loss(self, x=None, y=None, y_pred=None, sample_weight=None, training=True):
        w = tf.ones_like(y["rotten"][:, 0]) if sample_weight is None else tf.cast(sample_weight, "float32")
        lf = keras.losses.categorical_crossentropy(y["fruit"], tf.cast(y_pred["fruit"], "float32"),
                                                   from_logits=True, label_smoothing=self.smoothing)
        lr = keras.losses.binary_crossentropy(y["rotten"], tf.cast(y_pred["rotten"], "float32"), from_logits=True)
        lf, lr = tf.reduce_sum(lf * w) / tf.reduce_sum(w), tf.reduce_sum(lr * w) / tf.reduce_sum(w)
        if self.weighting == "uncertainty":
            loss = tf.exp(-self.s_fruit) * lf + self.s_fruit + tf.exp(-self.s_rotten) * lr + self.s_rotten
        else:
            loss = self.alpha * lf + (1 - self.alpha) * lr
        if self.losses:
            loss += tf.add_n(self.losses)
        return loss


def build_model():
    ctor, prep = BACKBONES[C["BACKBONE"]]
    inp = keras.Input((S, S, 3), name="image")
    x = inp
    if not C["BASELINE"]:  # augmentation on GPU, active only in training
        for l in [layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.06),
                  layers.RandomZoom(0.15), layers.RandomTranslation(0.1, 0.1),
                  layers.RandomContrast(0.2), layers.RandomBrightness(0.15, value_range=(0, 255))]:
            x = l(x)
    x = layers.Rescaling(1 / 255.0)(x) if C["BASELINE"] else prep(x)  # baseline keeps the paper's [0,1] input
    backbone = ctor(include_top=False, weights=C["WEIGHTS"], input_shape=(S, S, 3))
    # BatchNorm stays in inference mode, also when unfrozen. PAPER_BN=True reproduces the base code, where the
    # unfrozen BatchNorm layers keep updating their statistics on batches of 4 images.
    fmap = backbone(x) if C["PAPER_BN"] else backbone(x, training=False)
    g = layers.GlobalAveragePooling2D()(fmap)
    h = layers.Dense(512, activation="relu")(g)
    h = layers.BatchNormalization()(h)
    h = layers.Dropout(0.5 if C["BASELINE"] else 0.4)(h)
    shared = layers.Dense(256, activation="relu", name="shared")(h)

    f = layers.Dense(128, activation="relu")(shared)
    f = layers.Dropout(0.3)(f)
    fruit = layers.Dense(len(FRUITS), dtype="float32", name="fruit")(f)

    r = shared
    if C["FILM"]:
        p_fruit = layers.Softmax()(fruit)
        gamma = layers.Dense(256, kernel_initializer="zeros", name="film_gamma")(p_fruit)
        beta = layers.Dense(256, kernel_initializer="zeros", name="film_beta")(p_fruit)
        r = layers.Add()([layers.Multiply()([r, layers.Lambda(lambda t: 1.0 + t)(gamma)]), beta])
    r = layers.Dense(64, activation="relu")(r)
    r = layers.Dropout(0.3)(r)
    rotten = layers.Dense(1, dtype="float32", name="rotten")(r)  # logit of P(rotten)

    model = MultiTaskModel(inp, {"fruit": fruit, "rotten": rotten}, weighting=C["WEIGHTING"],
                           alpha=C["ALPHA"], smoothing=0.0 if C["BASELINE"] else C["LABEL_SMOOTHING"])
    cam_model = keras.Model(inp, [fmap, fruit, rotten])  # shares weights; used for Grad-CAM
    return model, backbone, cam_model


model, backbone, cam_model = build_model()
print(f"{model.count_params() / 1e6:.1f}M parameters")

# %% [markdown]
# ## 5. Training: stage 1 trains the heads with the backbone frozen; stage 2 unfreezes the top of the backbone.
# Model selection uses validation joint accuracy (fruit AND freshness right).

# %%
def predict_logits(ds, tta=False):
    F, R = [], []
    for xb, _, _ in ds:
        o = model(xb, training=False)
        f, r = o["fruit"].numpy(), o["rotten"].numpy()[:, 0]
        if tta:
            o2 = model(tf.image.flip_left_right(xb), training=False)
            f, r = (f + o2["fruit"].numpy()) / 2, (r + o2["rotten"].numpy()[:, 0]) / 2
        F.append(f); R.append(r)
    return np.concatenate(F), np.concatenate(R)


class JointAccCheckpoint(keras.callbacks.Callback):
    def __init__(self, path, patience):
        super().__init__(); self.path, self.patience, self.best, self.bad = path, patience, -1, 0

    def on_epoch_end(self, epoch, logs=None):
        F, R = predict_logits(ds_va)
        joint = np.mean((F.argmax(1) == va_df.fruit.map(F2I).values) & ((R >= 0) == va_df.rotten.values.astype(bool)))
        logs["val_joint_acc"] = joint
        s = (f" w_fruit={float(tf.exp(-model.s_fruit)):.2f} w_rotten={float(tf.exp(-model.s_rotten)):.2f}"
             if C["WEIGHTING"] == "uncertainty" else "")
        print(f"  val_joint_acc={joint:.4f}{s}")
        if joint > self.best:
            self.best, self.bad = joint, 0
            self.model.save_weights(self.path)
        else:
            self.bad += 1
            if self.bad >= self.patience:
                self.model.stop_training = True


def compile_(lr, steps):
    sched = keras.optimizers.schedules.CosineDecay(lr * 0.1, steps, alpha=0.01, warmup_target=lr,
                                                   warmup_steps=max(1, steps // 20)) if not C["BASELINE"] else lr
    opt = (keras.optimizers.Adam(sched) if C["BASELINE"]
           else keras.optimizers.AdamW(sched, weight_decay=C["WEIGHT_DECAY"], clipnorm=5.0))
    model.compile(optimizer=opt, metrics={"fruit": [keras.metrics.CategoricalAccuracy(name="acc")],
                                          "rotten": [keras.metrics.BinaryAccuracy(name="acc", threshold=0.0)]})


ckpt = os.path.join(C["OUT"], "best.weights.h5")
cb = JointAccCheckpoint(ckpt, C["PATIENCE"])
hist = []
steps_per_epoch = math.ceil(len(tr_df) / C["BATCH"])

if C["BASELINE"]:  # paper: last 30 backbone layers trainable from the start
    for l in backbone.layers[:-30]:
        l.trainable = False
else:
    backbone.trainable = False
if C["HEAD_EPOCHS"]:
    compile_(C["HEAD_LR"], C["HEAD_EPOCHS"] * steps_per_epoch)
    hist.append(model.fit(ds_tr, validation_data=ds_va, epochs=C["HEAD_EPOCHS"], callbacks=[cb]).history)

if not C["BASELINE"]:
    backbone.trainable = True
    cut = int(len(backbone.layers) * (1 - C["UNFREEZE_FRAC"]))
    for l in backbone.layers[:cut]:
        l.trainable = False
    for l in backbone.layers:
        if isinstance(l, layers.BatchNormalization):
            l.trainable = False
cb.bad = 0
compile_(C["FT_LR"], C["FT_EPOCHS"] * steps_per_epoch)
hist.append(model.fit(ds_tr, validation_data=ds_va, epochs=C["FT_EPOCHS"], callbacks=[cb]).history)
model.load_weights(ckpt)
pd.concat([pd.DataFrame(h) for h in hist], ignore_index=True).to_csv(os.path.join(C["OUT"], "history.csv"))

# %% [markdown]
# ## 6. Calibrate on validation (temperature + freshness threshold), then evaluate once on test

# %%
def fit_T(logits, y, binary):
    grid = np.exp(np.linspace(np.log(0.25), np.log(8), 80))
    def nll(T):
        z = logits / T
        if binary:
            p = 1 / (1 + np.exp(-z)); return -np.mean(y * np.log(p + 1e-12) + (1 - y) * np.log(1 - p + 1e-12))
        z = z - z.max(1, keepdims=True); lp = z - np.log(np.exp(z).sum(1, keepdims=True))
        return -np.mean(lp[np.arange(len(y)), y])
    return float(min(grid, key=nll))


def ece(conf, correct, bins=15):
    e, edges = 0.0, np.linspace(0, 1, bins + 1)
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(e)


def report(F, R, d, T_f=1.0, T_r=1.0, thr=0.5):
    yf, yr = d.fruit.map(F2I).values, d.rotten.values.astype(int)
    pf = np.exp(F / T_f - (F / T_f).max(1, keepdims=True)); pf /= pf.sum(1, keepdims=True)
    pr = 1 / (1 + np.exp(-R / T_r))
    okf, okr = pf.argmax(1) == yf, (pr >= thr).astype(int) == yr
    rep = dict(n=len(d), fruit_acc=okf.mean(), freshness_acc=okr.mean(), joint_acc=(okf & okr).mean(),
               mean_of_two_acc=(okf.mean() + okr.mean()) / 2,  # what the paper calls "combined accuracy"
               fruit_macro_f1=f1_score(yf, pf.argmax(1), average="macro"),
               freshness_macro_f1=f1_score(yr, pr >= thr, average="macro"),
               freshness_auc=roc_auc_score(yr, pr), fresh_recall=okr[yr == 0].mean(), rotten_recall=okr[yr == 1].mean(),
               fruit_ece=ece(pf.max(1), okf), freshness_ece=ece(np.maximum(pr, 1 - pr), okr))
    rep["per_fruit_freshness_acc"] = {f: float(okr[yf == i].mean()) for i, f in enumerate(FRUITS) if (yf == i).any()}
    rep["fruit_confusion"] = confusion_matrix(yf, pf.argmax(1)).tolist()
    rep["freshness_confusion_[fresh,rotten]"] = confusion_matrix(yr, pr >= thr).tolist()
    return {k: (float(v) if isinstance(v, (np.floating, float)) else v) for k, v in rep.items()}


Fv, Rv = predict_logits(ds_va, C["TTA"])
yfv, yrv = va_df.fruit.map(F2I).values, va_df.rotten.values
T_f, T_r = fit_T(Fv, yfv, False), fit_T(Rv, yrv, True)
prv = 1 / (1 + np.exp(-Rv / T_r))
thr = 0.5 if C["BASELINE"] else float(max(np.linspace(0.2, 0.8, 61), key=lambda t: ((prv >= t) == yrv).mean()))
Ft, Rt = predict_logits(ds_te, C["TTA"])
results = dict(config=C, T_fruit=T_f, T_rotten=T_r, threshold=thr,
               test_default=report(Ft, Rt, te_df),            # raw logits, threshold 0.5
               test_calibrated=report(Ft, Rt, te_df, T_f, T_r, thr))
json.dump(results, open(os.path.join(C["OUT"], "results.json"), "w"), indent=2, default=str)
for k in ("test_default", "test_calibrated"):
    print(k, {m: round(v, 4) for m, v in results[k].items() if isinstance(v, float)})
pd.DataFrame(dict(path=te_df.path, fruit=te_df.fruit, rotten=te_df.rotten,
                  pred_fruit=[FRUITS[i] for i in Ft.argmax(1)], p_rotten=1 / (1 + np.exp(-Rt / T_r)))
             ).to_csv(os.path.join(C["OUT"], "test_predictions.csv"), index=False)
json.dump(dict(fruits=FRUITS, img_size=S, backbone=C["BACKBONE"], T_fruit=T_f, T_rotten=T_r, threshold=thr,
               output="rotten = P(rotten); fresh if below threshold"),
          open(os.path.join(C["OUT"], "inference_meta.json"), "w"), indent=2)

# %% [markdown]
# ## 7. Grad-CAM for both heads (same idea as the authors' `MultiTaskGradCAM`, explaining the predicted class)

# %%
def gradcam(img, head):
    x = tf.convert_to_tensor(img[None].astype("float32"))
    with tf.GradientTape() as tape:
        fmap, fruit, rotten = cam_model(x, training=False)
        tape.watch(fmap)
        score = fruit[0, tf.argmax(fruit[0])] if head == "fruit" else (rotten[0, 0] if rotten[0, 0] >= 0 else -rotten[0, 0])
    g = tape.gradient(score, fmap)[0]
    cam = tf.nn.relu(tf.reduce_sum(tf.reduce_mean(g, (0, 1)) * fmap[0], -1)).numpy()
    cam = tf.image.resize(cam[..., None], (S, S)).numpy()[..., 0]
    return (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)


try:
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    ex = pd.concat([g.sample(min(3, len(g)), random_state=0) for _, g in te_df.groupby("rotten")])
    fig, ax = plt.subplots(len(ex), 3, figsize=(9, 3 * len(ex)))
    for i, r in enumerate(ex.itertuples()):
        img = tf.image.resize(tf.io.decode_image(tf.io.read_file(r.path), channels=3, expand_animations=False),
                              (S, S)).numpy()
        for j, (t, m) in enumerate([("input", None), ("fruit head", gradcam(img, "fruit")),
                                    ("freshness head", gradcam(img, "rotten"))]):
            ax[i, j].imshow(img.astype("uint8"))
            if m is not None:
                ax[i, j].imshow(m, cmap="jet", alpha=0.45)
            ax[i, j].set_title(f"{t}: {r.fruit}, {'rotten' if r.rotten else 'fresh'}" if j == 0 else t, fontsize=8)
            ax[i, j].axis("off")
    plt.tight_layout(); plt.savefig(os.path.join(C["OUT"], "gradcam_examples.png"), dpi=120); plt.close()
except Exception as e:  # visualisation must never break a long run
    print("Grad-CAM figure skipped:", e)
print("Done. Outputs in", C["OUT"])

"""
Improved multi-task model (fruit type + P(rotten)), identical in structure to the Kaggle training
notebook `improved_multitask_freshness.ipynb`, so that its `best.weights.h5` loads here.

Keep `build_model` in sync with the notebook: Keras restores weights by layer order and type.
"""
import keras
import tensorflow as tf
from keras import layers

A = keras.applications
BACKBONES = {  # constructor, preprocessing applied to raw [0, 255] input inside the model
    "resnet152v2": (A.ResNet152V2, lambda x: layers.Rescaling(1 / 127.5, offset=-1)(x)),
    "efficientnetv2s": (A.EfficientNetV2S, lambda x: x),
    "efficientnetv2b0": (A.EfficientNetV2B0, lambda x: x),
    "convnext_tiny": (A.ConvNeXtTiny, lambda x: x),
    "densenet121": (A.DenseNet121, lambda x: layers.Normalization(
        mean=[0.485 * 255, 0.456 * 255, 0.406 * 255],
        variance=[(0.229 * 255) ** 2, (0.224 * 255) ** 2, (0.225 * 255) ** 2])(x)),
}


class MultiTaskModel(keras.Model):
    """Same class as in the notebook (holds the learned task-weight variables)."""

    def __init__(self, *args, weighting="uncertainty", alpha=0.5, smoothing=0.05, **kw):
        super().__init__(*args, **kw)
        self.weighting, self.alpha, self.smoothing = weighting, alpha, smoothing
        self.s_fruit = self.add_weight(shape=(), initializer="zeros", name="log_var_fruit",
                                       trainable=weighting == "uncertainty")
        self.s_rotten = self.add_weight(shape=(), initializer="zeros", name="log_var_rotten",
                                        trainable=weighting == "uncertainty")


def build_model(num_fruits, backbone="resnet152v2", img_size=224, film=True, baseline=False,
                weighting="uncertainty", alpha=0.5, paper_bn=False, weights=None):
    """Rebuild the trained architecture. `weights=None`: backbone weights come from best.weights.h5."""
    ctor, prep = BACKBONES[backbone]
    S = img_size
    inp = keras.Input((S, S, 3), name="image")
    x = inp
    if not baseline:  # same augmentation layers as training (inactive at inference)
        for l in [layers.RandomFlip("horizontal_and_vertical"), layers.RandomRotation(0.06),
                  layers.RandomZoom(0.15), layers.RandomTranslation(0.1, 0.1),
                  layers.RandomContrast(0.2), layers.RandomBrightness(0.15, value_range=(0, 255))]:
            x = l(x)
    x = layers.Rescaling(1 / 255.0)(x) if baseline else prep(x)
    bb = ctor(include_top=False, weights=weights, input_shape=(S, S, 3))
    fmap = bb(x) if paper_bn else bb(x, training=False)
    g = layers.GlobalAveragePooling2D()(fmap)
    h = layers.Dense(512, activation="relu")(g)
    h = layers.BatchNormalization()(h)
    h = layers.Dropout(0.5 if baseline else 0.4)(h)
    shared = layers.Dense(256, activation="relu", name="shared")(h)

    f = layers.Dense(128, activation="relu")(shared)
    f = layers.Dropout(0.3)(f)
    fruit = layers.Dense(num_fruits, dtype="float32", name="fruit")(f)

    r = shared
    if film:
        p_fruit = layers.Softmax()(fruit)
        gamma = layers.Dense(256, kernel_initializer="zeros", name="film_gamma")(p_fruit)
        beta = layers.Dense(256, kernel_initializer="zeros", name="film_beta")(p_fruit)
        r = layers.Add()([layers.Multiply()([r, layers.Lambda(lambda t: 1.0 + t)(gamma)]), beta])
    r = layers.Dense(64, activation="relu")(r)
    r = layers.Dropout(0.3)(r)
    rotten = layers.Dense(1, dtype="float32", name="rotten")(r)  # logit of P(rotten)

    model = MultiTaskModel(inp, {"fruit": fruit, "rotten": rotten}, weighting=weighting, alpha=alpha)
    cam_model = keras.Model(inp, [fmap, fruit, rotten])
    return model, cam_model

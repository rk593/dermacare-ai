import os
from pathlib import Path
from typing import Callable, Dict, Tuple

import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix
from tensorflow.keras import layers, models
from tensorflow.keras.applications import ConvNeXtTiny, ResNet50, VGG19
from tensorflow.keras.callbacks import EarlyStopping, ModelCheckpoint
from tensorflow.keras.preprocessing import image_dataset_from_directory


DATASET_ROOT = Path("dataset") / "IMG_CLASSES"
RESULTS_DIR = Path("results")

BATCH_SIZE = 32
IMG_SIZE = (224, 224)
EPOCHS = 10
SEED = 42


def ensure_results_dir() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)


def compute_class_counts(data_root: Path) -> Dict[str, int]:
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root.resolve()}")

    counts: Dict[str, int] = {}
    for class_dir in sorted(p for p in data_root.iterdir() if p.is_dir()):
        image_files = [
            p
            for p in class_dir.rglob("*")
            if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
        ]
        counts[class_dir.name] = len(image_files)
    return counts


def compute_class_weights(class_names: list, counts: Dict[str, int]) -> Dict[int, float]:
    total = 0
    per_class_counts = []
    for name in class_names:
        c = counts.get(name, 0)
        per_class_counts.append(c)
        total += c

    num_classes = len(class_names)
    weights: Dict[int, float] = {}
    for idx, c in enumerate(per_class_counts):
        if c == 0:
            weights[idx] = 0.0
        else:
            weights[idx] = total / (num_classes * float(c))
    return weights


def create_datasets(data_root: Path) -> Tuple[tf.data.Dataset, tf.data.Dataset]:
    if not data_root.exists():
        raise FileNotFoundError(f"Dataset root not found: {data_root.resolve()}")

    train_ds = image_dataset_from_directory(
        data_root,
        labels="inferred",
        label_mode="int",
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=True,
        seed=SEED,
        validation_split=0.2,
        subset="training",
    )
    val_ds = image_dataset_from_directory(
        data_root,
        labels="inferred",
        label_mode="int",
        batch_size=BATCH_SIZE,
        image_size=IMG_SIZE,
        shuffle=True,
        seed=SEED,
        validation_split=0.2,
        subset="validation",
    )

    class_names = train_ds.class_names

    autotune = tf.data.AUTOTUNE
    train_ds = train_ds.cache().prefetch(buffer_size=autotune)
    val_ds = val_ds.cache().prefetch(buffer_size=autotune)

    return train_ds, val_ds, class_names


def get_data_augmentation() -> tf.keras.Sequential:
    return tf.keras.Sequential(
        [
            layers.RandomFlip("horizontal"),
            layers.RandomRotation(0.1),
            layers.RandomZoom(0.1),
        ]
    )


def build_baseline_cnn(num_classes: int) -> tf.keras.Model:
    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = get_data_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255)(x)

    x = layers.Conv2D(32, 3, activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(64, 3, activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Conv2D(128, 3, activation="relu")(x)
    x = layers.MaxPooling2D()(x)
    x = layers.Flatten()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="baseline_cnn")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_vgg19_model(num_classes: int) -> tf.keras.Model:
    base_model = VGG19(
        include_top=False,
        weights="imagenet",
        input_shape=IMG_SIZE + (3,),
    )
    base_model.trainable = False

    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = get_data_augmentation()(inputs)
    x = tf.keras.applications.vgg19.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="vgg19_transfer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_resnet50_model(num_classes: int) -> tf.keras.Model:
    base_model = ResNet50(
        include_top=False,
        weights="imagenet",
        input_shape=IMG_SIZE + (3,),
    )
    base_model.trainable = False

    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = get_data_augmentation()(inputs)
    x = tf.keras.applications.resnet.preprocess_input(x)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="resnet50_transfer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


class Patches(layers.Layer):
    def __init__(self, patch_size: int) -> None:
        super().__init__()
        self.patch_size = patch_size

    def call(self, images: tf.Tensor) -> tf.Tensor:
        batch_size = tf.shape(images)[0]
        patch_size = self.patch_size
        patches = tf.image.extract_patches(
            images=images,
            sizes=[1, patch_size, patch_size, 1],
            strides=[1, patch_size, patch_size, 1],
            rates=[1, 1, 1, 1],
            padding="VALID",
        )
        patch_dims = patch_size * patch_size * 3
        patches = tf.reshape(patches, [batch_size, -1, patch_dims])
        return patches


class PatchEncoder(layers.Layer):
    def __init__(self, num_patches: int, projection_dim: int) -> None:
        super().__init__()
        self.num_patches = num_patches
        self.projection = layers.Dense(projection_dim)
        self.position_embedding = layers.Embedding(
            input_dim=num_patches, output_dim=projection_dim
        )

    def call(self, patches: tf.Tensor) -> tf.Tensor:
        positions = tf.range(start=0, limit=self.num_patches, delta=1)
        encoded = self.projection(patches) + self.position_embedding(positions)
        return encoded


def build_convnext_tiny_model(num_classes: int) -> tf.keras.Model:
    base_model = ConvNeXtTiny(
        include_top=False,
        include_preprocessing=True,
        weights="imagenet",
        input_shape=IMG_SIZE + (3,),
    )
    base_model.trainable = False

    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = get_data_augmentation()(inputs)
    x = base_model(x, training=False)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs, outputs, name="convnext_tiny_transfer")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def build_vit_model(num_classes: int) -> tf.keras.Model:
    patch_size = 16
    image_height, image_width = IMG_SIZE
    num_patches = (image_height // patch_size) * (image_width // patch_size)
    projection_dim = 64
    transformer_layers = 8
    num_heads = 4
    transformer_units = [
        projection_dim * 2,
        projection_dim,
    ]

    inputs = layers.Input(shape=IMG_SIZE + (3,))
    x = get_data_augmentation()(inputs)
    x = layers.Rescaling(1.0 / 255)(x)

    patches = Patches(patch_size)(x)
    encoded_patches = PatchEncoder(num_patches, projection_dim)(patches)

    x = encoded_patches
    for _ in range(transformer_layers):
        x1 = layers.LayerNormalization(epsilon=1e-6)(x)
        attention_output = layers.MultiHeadAttention(
            num_heads=num_heads, key_dim=projection_dim, dropout=0.1
        )(x1, x1)
        x2 = layers.Add()([attention_output, x])

        x3 = layers.LayerNormalization(epsilon=1e-6)(x2)
        x3 = layers.Dense(transformer_units[0], activation="gelu")(x3)
        x3 = layers.Dense(transformer_units[1])(x3)
        x = layers.Add()([x3, x2])

    x = layers.LayerNormalization(epsilon=1e-6)(x)
    x = layers.GlobalAveragePooling1D()(x)
    x = layers.Dropout(0.5)(x)
    x = layers.Dense(256, activation="relu")(x)
    x = layers.Dropout(0.5)(x)
    outputs = layers.Dense(num_classes, activation="softmax")(x)

    model = models.Model(inputs=inputs, outputs=outputs, name="vit_classifier")
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=1e-4),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def plot_history(history: tf.keras.callbacks.History, model_name: str) -> None:
    acc = history.history.get("accuracy", [])
    val_acc = history.history.get("val_accuracy", [])
    loss = history.history.get("loss", [])
    val_loss = history.history.get("val_loss", [])
    epochs_range = range(1, len(acc) + 1)

    plt.figure(figsize=(12, 5))
    plt.subplot(1, 2, 1)
    plt.plot(epochs_range, acc, label="Train Accuracy")
    plt.plot(epochs_range, val_acc, label="Val Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title(f"{model_name} accuracy")
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(epochs_range, loss, label="Train Loss")
    plt.plot(epochs_range, val_loss, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{model_name} loss")
    plt.legend()

    plt.tight_layout()
    out_path = RESULTS_DIR / f"{model_name}_history.png"
    plt.savefig(out_path, dpi=200)
    plt.close()


def plot_confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list, model_name: str
) -> None:
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(10, 8))
    plt.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    plt.title(f"{model_name} confusion matrix")
    plt.colorbar()
    tick_marks = np.arange(len(class_names))
    plt.xticks(tick_marks, class_names, rotation=45, ha="right")
    plt.yticks(tick_marks, class_names)

    thresh = cm.max() / 2.0 if cm.size else 0.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                horizontalalignment="center",
                color="white" if cm[i, j] > thresh else "black",
            )

    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    out_path = RESULTS_DIR / f"{model_name}_confusion_matrix.png"
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_classification_report(
    y_true: np.ndarray, y_pred: np.ndarray, class_names: list, model_name: str
) -> None:
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        digits=4,
        zero_division=0,
    )
    out_path = RESULTS_DIR / f"{model_name}_classification_report.txt"
    with out_path.open("w", encoding="utf-8") as f:
        f.write(report)


def evaluate_model(
    model: tf.keras.Model,
    dataset: tf.data.Dataset,
    class_names: list,
    model_name: str,
) -> None:
    y_true_all = []
    y_pred_all = []

    for batch_images, batch_labels in dataset:
        preds = model.predict(batch_images, verbose=0)
        pred_labels = np.argmax(preds, axis=1)
        y_true_all.append(batch_labels.numpy())
        y_pred_all.append(pred_labels)

    y_true = np.concatenate(y_true_all, axis=0)
    y_pred = np.concatenate(y_pred_all, axis=0)

    plot_confusion_matrix(y_true, y_pred, class_names, model_name)
    save_classification_report(y_true, y_pred, class_names, model_name)


def train_and_evaluate(
    model_name: str,
    build_fn: Callable[[int], tf.keras.Model],
    train_ds: tf.data.Dataset,
    val_ds: tf.data.Dataset,
    class_names: list,
    class_weight: Dict[int, float] | None,
) -> float:
    checkpoints_dir = RESULTS_DIR / "checkpoints"
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = checkpoints_dir / f"{model_name}.keras"

    if checkpoint_path.exists():
        model = tf.keras.models.load_model(checkpoint_path)
        _, val_acc = model.evaluate(val_ds, verbose=0)
        evaluate_model(model, val_ds, class_names, model_name)
        return float(val_acc)

    model = build_fn(len(class_names))

    callbacks = [
        ModelCheckpoint(
            filepath=checkpoint_path,
            monitor="val_accuracy",
            save_best_only=True,
            save_weights_only=False,
        ),
        EarlyStopping(
            monitor="val_accuracy",
            patience=3,
            restore_best_weights=True,
        ),
    ]

    history = model.fit(
        train_ds,
        validation_data=val_ds,
        epochs=EPOCHS,
        callbacks=callbacks,
        class_weight=class_weight,
    )

    plot_history(history, model_name)

    _, val_acc = model.evaluate(val_ds, verbose=0)

    evaluate_model(model, val_ds, class_names, model_name)
    return float(val_acc)


def plot_model_comparison(results: Dict[str, float]) -> None:
    names = list(results.keys())
    accs = [results[n] for n in names]

    plt.figure(figsize=(8, 5))
    plt.bar(names, accs)
    plt.ylabel("Validation accuracy")
    plt.title("Model comparison")
    plt.ylim(0, 1)
    for i, acc in enumerate(accs):
        plt.text(i, acc + 0.01, f"{acc:.3f}", ha="center")
    plt.tight_layout()
    out_path = RESULTS_DIR / "model_comparison_accuracy.png"
    plt.savefig(out_path, dpi=200)
    plt.close()


def main() -> None:
    ensure_results_dir()
    train_ds, val_ds, class_names = create_datasets(DATASET_ROOT)

    counts = compute_class_counts(DATASET_ROOT)
    class_weight = compute_class_weights(class_names, counts)

    model_builders: Dict[str, Callable[[int], tf.keras.Model]] = {
        "baseline_cnn": build_baseline_cnn,
        "vgg19": build_vgg19_model,
        "resnet50": build_resnet50_model,
        "convnext_tiny": build_convnext_tiny_model,
        "vit": build_vit_model,
    }

    results: Dict[str, float] = {}
    for name, builder in model_builders.items():
        acc = train_and_evaluate(
            name,
            builder,
            train_ds,
            val_ds,
            class_names,
            class_weight,
        )
        results[name] = acc

    plot_model_comparison(results)


if __name__ == "__main__":
    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
    main()


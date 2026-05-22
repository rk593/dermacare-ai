from __future__ import annotations

from pathlib import Path
import shutil
from typing import Tuple, List

import numpy as np
import tensorflow as tf
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "dataset" / "IMG_CLASSES"
MODEL_PATH = BASE_DIR / "results" / "checkpoints" / "resnet50.keras"
IMG_SIZE: Tuple[int, int] = (224, 224)
TEST_IMAGES_DIR = BASE_DIR / "test_images"


def load_class_names() -> List[str]:
    if not DATASET_ROOT.exists():
        raise FileNotFoundError(f"Dataset root not found at {DATASET_ROOT}")
    class_dirs = [p.name for p in DATASET_ROOT.iterdir() if p.is_dir()]
    if not class_dirs:
        raise RuntimeError(f"No class folders found in {DATASET_ROOT}")
    return sorted(class_dirs)


def load_model() -> tf.keras.Model:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained ResNet50 model not found at {MODEL_PATH}. "
            "Ensure you have trained the model and the checkpoint exists."
        )
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess_image_from_path(path: Path) -> tf.Tensor:
    image = Image.open(path).convert("RGB")
    image = image.resize(IMG_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_batch = tf.expand_dims(img_array, axis=0)
    img_batch = tf.keras.applications.resnet.preprocess_input(img_batch)
    return img_batch


def predict_label(
    model: tf.keras.Model, batch: tf.Tensor, class_names: List[str]
) -> str:
    preds = model.predict(batch, verbose=0)
    probs = preds[0]

    if class_names:
        labels = class_names
    else:
        labels = [str(i) for i in range(len(probs))]

    top_idx = int(np.argmax(probs))
    return labels[top_idx]


def ensure_test_images_dir() -> None:
    TEST_IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def main() -> None:
    print(f"Loading model from {MODEL_PATH} ...")
    model = load_model()
    class_names = load_class_names()
    ensure_test_images_dir()

    # For each class, find one image the model classifies correctly
    for class_name in class_names:
        class_dir = DATASET_ROOT / class_name
        image_paths = sorted(
            [
                p
                for p in class_dir.iterdir()
                if p.is_file()
                and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp", ".gif"}
            ]
        )

        if not image_paths:
            print(f"No images found for class '{class_name}', skipping.")
            continue

        print(f"Searching correct example for class '{class_name}' ...")
        found = False
        for img_path in image_paths:
            batch = preprocess_image_from_path(img_path)
            pred_label = predict_label(model, batch, class_names)

            if pred_label == class_name:
                # Copy this image into test_images, named by its class
                dst_ext = img_path.suffix.lower() or ".jpg"
                dst_path = TEST_IMAGES_DIR / f"{class_name}{dst_ext}"
                shutil.copy2(img_path, dst_path)
                print(
                    f"  ✓ Using '{img_path.name}' as test image for class "
                    f"'{class_name}' -> saved to '{dst_path.name}'"
                )
                found = True
                break

        if not found:
            print(
                f"  ⚠ Could not find any correctly classified image for class "
                f"'{class_name}'."
            )

    print(f"Done. Test images (if any) are in: {TEST_IMAGES_DIR}")


if __name__ == "__main__":
    main()


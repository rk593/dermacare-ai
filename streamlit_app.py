from pathlib import Path
from typing import List, Tuple

import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image


BASE_DIR = Path(__file__).resolve().parent
DATASET_ROOT = BASE_DIR / "dataset" / "IMG_CLASSES"
MODEL_PATH = BASE_DIR / "results" / "checkpoints" / "resnet50.keras"
IMG_SIZE: Tuple[int, int] = (224, 224)


def load_class_names() -> List[str]:
    if not DATASET_ROOT.exists():
        return []
    class_dirs = [p.name for p in DATASET_ROOT.iterdir() if p.is_dir()]
    return sorted(class_dirs)


@st.cache_resource(show_spinner=False)
def load_model_and_classes() -> Tuple[tf.keras.Model, List[str]]:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained ResNet50 model not found at {MODEL_PATH}. "
            "Make sure you have trained the model and that the checkpoint exists."
        )

    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = load_class_names()
    return model, class_names


def preprocess_image(image: Image.Image) -> tf.Tensor:
    image = image.convert("RGB")
    image = image.resize(IMG_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_batch = tf.expand_dims(img_array, axis=0)
    img_batch = tf.keras.applications.resnet.preprocess_input(img_batch)
    return img_batch


def predict_image(
    model: tf.keras.Model, image: Image.Image, class_names: List[str]
) -> Tuple[str, float, List[Tuple[str, float]]]:
    batch = preprocess_image(image)
    preds = model.predict(batch, verbose=0)
    probs = preds[0]

    if class_names:
        labels = class_names
    else:
        labels = [str(i) for i in range(len(probs))]

    top_idx = int(np.argmax(probs))
    top_label = labels[top_idx]
    top_prob = float(probs[top_idx])

    all_probs = list(zip(labels, [float(p) for p in probs]))
    all_probs.sort(key=lambda x: x[1], reverse=True)

    return top_label, top_prob, all_probs


def main() -> None:
    st.set_page_config(
        page_title="Skin Disease Classifier (ResNet50)",
        layout="wide",
    )

    st.title("Skin Disease Classification with ResNet50")
    st.write(
        "Upload a skin lesion image to classify it using the trained ResNet50 transfer learning model."
    )

    try:
        model, class_names = load_model_and_classes()
    except FileNotFoundError as e:
        st.error(str(e))
        st.stop()

    col_left, col_right = st.columns([2, 1])

    with col_left:
        uploaded_file = st.file_uploader(
            "Upload an image file",
            type=["jpg", "jpeg", "png", "bmp"],
            help="Provide a clear skin lesion image.",
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded image", use_column_width=True)

            if st.button("Run prediction"):
                with st.spinner("Running ResNet50 inference..."):
                    top_label, top_prob, all_probs = predict_image(
                        model, image, class_names
                    )

                st.subheader("Prediction")
                st.markdown(
                    f"**Predicted class:** `{top_label}`  \n"
                    f"**Confidence:** `{top_prob:.2%}`"
                )

    with col_right:
        st.subheader("Class probabilities")
        if "image" in locals():
            _, _, all_probs = predict_image(model, image, class_names)
            st.dataframe(
                {
                    "Class": [name for name, _ in all_probs],
                    "Probability": [prob for _, prob in all_probs],
                }
            )
        else:
            st.info("Upload an image to see class-wise probabilities.")


if __name__ == "__main__":
    main()



from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import List, Tuple, Dict, Any

import numpy as np
import tensorflow as tf
from PIL import Image
from flask import Flask, render_template, request, redirect, session
from openai import OpenAI
from werkzeug.utils import secure_filename


BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_ROOT = BASE_DIR / "dataset" / "IMG_CLASSES"
MODEL_PATH = BASE_DIR / "results" / "checkpoints" / "resnet50.keras"
IMG_SIZE: Tuple[int, int] = (224, 224)


def load_class_names() -> List[str]:
    if not DATASET_ROOT.exists():
        return []
    class_dirs = [p.name for p in DATASET_ROOT.iterdir() if p.is_dir()]
    return sorted(class_dirs)


def load_model() -> tf.keras.Model:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Trained ResNet50 model not found at {MODEL_PATH}. "
            "Ensure you have trained the model and the checkpoint exists."
        )
    return tf.keras.models.load_model(MODEL_PATH)


def preprocess_image_bytes(image_bytes: bytes) -> Tuple[Image.Image, tf.Tensor]:
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image = image.resize(IMG_SIZE)
    img_array = tf.keras.preprocessing.image.img_to_array(image)
    img_batch = tf.expand_dims(img_array, axis=0)
    img_batch = tf.keras.applications.resnet.preprocess_input(img_batch)
    return image, img_batch


def predict_batch(
    model: tf.keras.Model, batch: tf.Tensor, class_names: List[str]
) -> Tuple[str, float, List[Tuple[str, float]]]:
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


def _extract_json_block(text: str) -> Dict[str, Any]:

    cleaned = text.strip()

    if cleaned.startswith("```"):

        parts = cleaned.split("```")

        if len(parts) >= 3:

            cleaned = parts[1]

            if cleaned.startswith("json"):

                cleaned = cleaned[4:].strip()

    start = cleaned.find("{")
    end = cleaned.rfind("}")

    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model response.")

    return json.loads(cleaned[start : end + 1])


def analyze_skin_with_openai(
    image_bytes: bytes, age: int, gender: str, predicted_class: str
) -> Dict[str, Any]:
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {
            "error": (
                "OPENAI_API_KEY is not set. Add your OpenAI API key as an environment "
                "variable to enable personalized skin routine recommendations."
            )
        }

    client = OpenAI(api_key=api_key)
    image_b64 = base64.b64encode(image_bytes).decode("ascii")
    model_name = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")

    prompt = f"""
You are a skincare assistant. Analyze this face image and estimate skin type.
Use the user's profile:
- age: {age}
- gender: {gender}
- local predicted class: {predicted_class}

Return strict JSON only with this schema:
{{
  "skin_type": "one of: dry, oily, combination, normal, sensitive, acne-prone, uncertain",
  "confidence": "low|medium|high",
  "analysis_summary": "2-3 concise sentences describing visible signs from the image",
  "routine": [
    "4 to 7 practical routine steps tailored to age and gender"
  ],
  "product_focus": [
    "3 to 6 ingredient or product category suggestions"
  ],
  "cautions": [
    "2 to 4 safety notes"
  ]
}}

Important:
- Do not diagnose diseases.
- If uncertain, set skin_type to "uncertain".
- Keep recommendations practical, simple, and non-clinical.
""".strip()

    response = client.responses.create(
        model=model_name,
        input=[
            {
                "role": "user",
                "content": [
                    {"type": "input_text", "text": prompt},
                    {
                        "type": "input_image",
                        "image_url": f"data:image/png;base64,{image_b64}",
                    },
                ],
            }
        ],
        temperature=0.2,
    )

    raw_text = (response.output_text or "").strip()
    if not raw_text:
        return {"error": "OpenAI response was empty. Please try again."}

    try:
        parsed = _extract_json_block(raw_text)
    except (ValueError, json.JSONDecodeError):
        return {"error": "Could not parse OpenAI response. Please try again."}

    return {
        "skin_type": parsed.get("skin_type", "uncertain"),
        "confidence": parsed.get("confidence", "low"),
        "analysis_summary": parsed.get("analysis_summary", ""),
        "routine": parsed.get("routine", []),
        "product_focus": parsed.get("product_focus", []),
        "cautions": parsed.get("cautions", []),
    }


app = Flask(__name__)

UPLOAD_FOLDER = Path(__file__).resolve().parent / "static" / "uploads"
UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)

app.secret_key = "dermacare_secret"

try:
    model = load_model()
    class_names = load_class_names()
except FileNotFoundError:
    model = None
    class_names = []


@app.route("/")
def landing() -> str:
    return render_template("landing.html")


@app.route("/app", methods=["GET", "POST"])
def app_page() -> str:
    prediction: Dict[str, Any] | None = None
    probabilities: List[Dict[str, Any]] | None = None
    ai_skin_profile: Dict[str, Any] | None = None
    preview_image_data: str | None = None
    error_message: str | None = None
    user_age: int | None = None
    user_gender: str = "prefer_not_to_say"

    if model is None:
        error_message = (
            "Trained ResNet50 model not found. "
            "Please train the model first to enable predictions."
        )
    elif request.method == "POST":
        file = request.files.get("image")
        age_raw = (request.form.get("age") or "").strip()
        user_gender = (request.form.get("gender") or "prefer_not_to_say").strip().lower()
        allowed_genders = {"female", "male", "non-binary", "prefer_not_to_say"}

        if not age_raw.isdigit():
            error_message = "Please enter a valid age."
        elif user_gender not in allowed_genders:
            error_message = "Please select a valid gender option."
        elif file and file.filename:
            user_age = int(age_raw)
            if user_age <= 0 or user_age > 120:
                error_message = "Please enter an age between 1 and 120."
            else:
                image_bytes = file.read()
                image, batch = preprocess_image_bytes(image_bytes)

                buf = io.BytesIO()
                image.save(buf, format="PNG")
                buf.seek(0)
                preview_image_data = base64.b64encode(buf.read()).decode("ascii")

                top_label, top_prob, all_probs = predict_batch(model, batch, class_names)
                prediction = {"label": top_label, "confidence": top_prob}
                probabilities = [
                    {"class": name, "probability": prob} for name, prob in all_probs
                ]
                ai_skin_profile = analyze_skin_with_openai(
                    image_bytes=image_bytes,
                    age=user_age,
                    gender=user_gender,
                    predicted_class=top_label,
                )
                if "error" in ai_skin_profile:
                    error_message = ai_skin_profile["error"]
        else:
            error_message = "Please select an image before submitting."

    return render_template(
        "app.html",
        prediction=prediction,
        probabilities=probabilities,
        ai_skin_profile=ai_skin_profile,
        preview_image_data=preview_image_data,
        error_message=error_message,
        user_age=user_age,
        user_gender=user_gender,
    )


@app.route("/login", methods=["GET", "POST"])
def login():

    error = None

    if request.method == "POST":

        email = request.form.get("email")
        password = request.form.get("password")

        if email == "admin@gmail.com" and password == "123456":
            return redirect("/upload")
        else:
            error = "Invalid email or password"

    return render_template("login.html", error=error)

@app.route("/signup", methods=["GET", "POST"])
def signup():

    if request.method == "POST":

        name = request.form.get("name")
        email = request.form.get("email")
        password = request.form.get("password")

        print(name, email, password)

        return redirect("/login")

    return render_template("signup.html")

@app.route("/upload", methods=["GET", "POST"])
def upload():

    if request.method == "POST":

        front = request.files.get("front_image")
        left = request.files.get("left_image")
        right = request.files.get("right_image")

        if front:

         image_bytes = front.read()

        session["preview_image"] = base64.b64encode(image_bytes).decode("utf-8")

        print("Front uploaded:", front.filename)

        if left:
            print("Left uploaded:", left.filename)

        if right:
            print("Right uploaded:", right.filename)

        return redirect("/basic-profile")

    return render_template("upload.html")

@app.route("/basic-profile", methods=["GET", "POST"])
def basic_profile():

    if request.method == "POST":

        print("BASIC PROFILE POST HIT")
        print(request.files)

        front = request.files.get("front_image")
        left = request.files.get("left_image")
        right = request.files.get("right_image")

        if front and front.filename:

            filename = secure_filename(front.filename)

            save_path = UPLOAD_FOLDER / filename

            front.save(save_path)

            session["preview_image"] = f"uploads/{filename}"

        if front:
            print("Front uploaded:", front.filename)

        if left:
            print("Left uploaded:", left.filename)

        if right:
            print("Right uploaded:", right.filename)

    return render_template("basic_profile.html")

@app.route("/advanced-profile", methods=["GET", "POST"])
def advanced_profile():
    return render_template("advanced_profile.html")

@app.route("/result")
def result():

    prediction = {
        "label": "Acne",
        "confidence": 94
    }

    ai_skin_profile = {
        "analysis_summary": "AI analysis shows acne-prone skin with mild oil imbalance and clogged pores. A gentle skincare routine is recommended."
    }

    preview_image_data = session.get("preview_image")

    return render_template(
        "result.html",
        prediction=prediction,
        ai_skin_profile=ai_skin_profile,
        preview_image_data=preview_image_data
    )

        
    

@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")

@app.route("/progress")
def progress():
    return render_template("progress.html")


if __name__ == "__main__":
    # Respect the user's preference to avoid port 5000
    app.run(
    host="0.0.0.0",
    port=int(os.environ.get("PORT", 3000)),
    debug=False
)

  

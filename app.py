import os
import sqlite3
from pathlib import Path
from uuid import uuid4

os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import cv2
import numpy as np
import tensorflow as tf
from flask import Flask, flash, redirect, render_template, request, session, url_for

from database import get_connection, init_db
from utils import load_nifti_slice


BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "static" / "uploads"
GRADCAM_DIR = BASE_DIR / "static" / "gradcam"
MODEL_CANDIDATES = [BASE_DIR / "model.keras", BASE_DIR / "model.h5"]

app = Flask(__name__)
app.secret_key = "kidney-mri-project-secret-key"

MODEL = None


def get_current_user():
    username = session.get("username")
    role = session.get("role")
    if not username:
        return None
    return {"username": username, "role": role}


def login_required():
    return "username" in session


def ensure_static_dirs():
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    GRADCAM_DIR.mkdir(parents=True, exist_ok=True)


def allowed_file(filename):
    lower = filename.lower()
    return lower.endswith((".nii", ".nii.gz", ".png", ".jpg", ".jpeg"))


def load_model_once():
    global MODEL

    if MODEL is not None:
        return MODEL

    for model_path in MODEL_CANDIDATES:
        if model_path.exists():
            MODEL = tf.keras.models.load_model(model_path)
            warmup_model(MODEL)
            return MODEL

    raise FileNotFoundError("No trained model found. Train the model first.")


def warmup_model(model):
    dummy_input = tf.zeros((1, 224, 224, 1), dtype=tf.float32)
    model(dummy_input, training=False)
    return model


def load_input_image(file_path):
    lower = file_path.name.lower()

    if lower.endswith((".nii", ".nii.gz")):
        return load_nifti_slice(str(file_path))

    img = cv2.imread(str(file_path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("Unsupported or corrupted image file.")

    return cv2.resize(img, (224, 224))


def prepare_model_input(image):
    return image.astype(np.float32).reshape(1, 224, 224, 1) / 255.0


def generate_gradcam_plus_plus(model, img_array, layer_name=None):
    warmup_model(model)

    if layer_name is None:
        for layer in reversed(model.layers):
            if isinstance(layer, tf.keras.layers.Conv2D):
                layer_name = layer.name
                break

    if layer_name is None:
        raise ValueError("Grad-CAM++ requires at least one Conv2D layer in the model.")

    last_conv_layer = model.get_layer(layer_name)
    last_conv_index = next(
        index for index, layer in enumerate(model.layers) if layer.name == layer_name
    )
    last_conv_model = tf.keras.models.Model(model.inputs, last_conv_layer.output)

    classifier_input = tf.keras.Input(shape=last_conv_layer.output.shape[1:])
    x = classifier_input
    for layer in model.layers[last_conv_index + 1 :]:
        x = layer(x)
    classifier_model = tf.keras.models.Model(classifier_input, x)

    with tf.GradientTape() as tape:
        conv_outputs = last_conv_model(img_array)
        tape.watch(conv_outputs)
        predictions = classifier_model(conv_outputs)
        class_channel = predictions[:, 0]

    first_grads = tape.gradient(class_channel, conv_outputs)
    if first_grads is None:
        raise ValueError("Could not compute gradients for Grad-CAM++.")

    conv_outputs = conv_outputs[0]
    first_grads = first_grads[0]

    global_sum = tf.reduce_sum(conv_outputs, axis=(0, 1), keepdims=True)
    alpha_num = tf.square(first_grads)
    alpha_denom = (2.0 * tf.square(first_grads)) + (
        global_sum * tf.pow(first_grads, 3)
    )
    alpha_denom = tf.where(
        tf.abs(alpha_denom) > 1e-8,
        alpha_denom,
        tf.ones_like(alpha_denom),
    )

    alphas = alpha_num / alpha_denom
    alpha_norm = tf.reduce_sum(alphas, axis=(0, 1), keepdims=True)
    alphas = tf.where(
        alpha_norm > 0,
        alphas / alpha_norm,
        alphas,
    )

    positive_gradients = tf.nn.relu(first_grads)
    weights = tf.reduce_sum(alphas * positive_gradients, axis=(0, 1))

    if tf.reduce_sum(tf.abs(weights)) <= 1e-8:
        weights = tf.reduce_mean(first_grads, axis=(0, 1))

    heatmap = tf.reduce_sum(weights * conv_outputs, axis=-1)
    heatmap = tf.nn.relu(heatmap)

    max_value = tf.reduce_max(heatmap)
    if max_value > 0:
        heatmap /= max_value

    return heatmap.numpy()


def save_explanation_images(image, heatmap):
    image_name = f"original_{uuid4().hex}.jpg"
    heatmap_name = f"gradcam_{uuid4().hex}.jpg"

    original_path = UPLOAD_DIR / image_name
    gradcam_path = GRADCAM_DIR / heatmap_name

    rotated_image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(str(original_path), rotated_image)

    heatmap_uint8 = np.uint8(255 * heatmap)
    heatmap_resized = cv2.resize(heatmap_uint8, (224, 224))
    heatmap_color = cv2.applyColorMap(heatmap_resized, cv2.COLORMAP_JET)
    original_bgr = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    overlay = cv2.addWeighted(original_bgr, 0.6, heatmap_color, 0.4, 0)
    rotated_overlay = cv2.rotate(overlay, cv2.ROTATE_90_CLOCKWISE)
    cv2.imwrite(str(gradcam_path), rotated_overlay)

    rotated_heatmap = cv2.rotate(heatmap_resized, cv2.ROTATE_90_CLOCKWISE)
    return f"uploads/{image_name}", f"gradcam/{heatmap_name}", rotated_heatmap


def describe_heatmap_location(heatmap, result):
    if result != "Disease":
        return "No clear disease-focused region was highlighted in the displayed MRI."

    normalized = heatmap.astype(np.float32) / 255.0
    activated = normalized >= max(0.6, float(normalized.max()) * 0.7)

    if not np.any(activated):
        return "The highlighted region is diffuse without one dominant disease location."

    rows, cols = np.where(activated)
    weights = normalized[rows, cols]

    center_y = float(np.average(rows, weights=weights))
    center_x = float(np.average(cols, weights=weights))
    height, width = normalized.shape

    if center_y < height / 3:
        vertical = "upper"
    elif center_y < (2 * height) / 3:
        vertical = "middle"
    else:
        vertical = "lower"

    if center_x < width / 3:
        horizontal = "left"
    elif center_x < (2 * width) / 3:
        horizontal = "central"
    else:
        horizontal = "right"

    if horizontal == "central":
        area = f"{vertical}-central"
    else:
        area = f"{vertical}-{horizontal}"

    return f"The strongest Grad-CAM++ activation is located in the {area} region of the displayed MRI."


def build_result_context(prediction_score, original_img_path, gradcam_img_path, heatmap):
    disease_likelihood = round(prediction_score * 100, 2)
    confidence = round(max(prediction_score, 1 - prediction_score) * 100, 2)
    result = "Disease" if prediction_score >= 0.5 else "Healthy"
    result_class = "disease" if result == "Disease" else "healthy"

    if confidence >= 85:
        risk = "High" if result == "Disease" else "Low"
    elif confidence >= 65:
        risk = "Medium"
    else:
        risk = "Low"

    if result == "Disease":
        message = "The model detected disease-related patterns in the uploaded MRI."
    else:
        message = "The model prediction is closer to the healthy class for this MRI."

    location_description = describe_heatmap_location(heatmap, result)

    return {
        "result": result,
        "result_class": result_class,
        "disease_likelihood": disease_likelihood,
        "confidence": confidence,
        "risk": risk,
        "message": message,
        "location_description": location_description,
        "original_img": original_img_path,
        "gradcam_img": gradcam_img_path,
    }


@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        conn = get_connection()
        user = conn.execute(
            "SELECT * FROM users WHERE username = ? AND password = ?",
            (username, password),
        ).fetchone()
        conn.close()

        if user is None:
            flash("Invalid username or password.")
            return render_template("login.html")

        session["username"] = user["username"]
        session["role"] = user["role"]

        if user["role"] == "admin":
            return redirect(url_for("admin_dashboard"))
        return redirect(url_for("home"))

    return render_template("login.html")


@app.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        role = request.form.get("role", "doctor")

        try:
            conn = get_connection()
            conn.execute(
                "INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
                (username, password, role),
            )
            conn.commit()
            conn.close()
            flash("Registration successful. Please login.")
            return redirect(url_for("login"))
        except sqlite3.IntegrityError:
            flash("Username already exists.")

    return render_template("register.html")


@app.route("/home")
def home():
    if not login_required():
        return redirect(url_for("login"))
    return render_template("index.html", current_user=get_current_user())


@app.route("/predict", methods=["POST"])
def predict():
    if not login_required():
        return redirect(url_for("login"))

    uploaded_file = request.files.get("file")
    if uploaded_file is None or uploaded_file.filename == "":
        flash("Please upload an MRI file.")
        return redirect(url_for("home"))

    if not allowed_file(uploaded_file.filename):
        flash("Upload a .nii, .nii.gz, .png, .jpg, or .jpeg file.")
        return redirect(url_for("home"))

    ensure_static_dirs()
    filename = f"{uuid4().hex}_{uploaded_file.filename}"
    file_path = UPLOAD_DIR / filename
    uploaded_file.save(file_path)

    try:
        model = load_model_once()
        image = load_input_image(file_path)
        img_array = prepare_model_input(image)

        prediction_score = float(model.predict(img_array, verbose=0)[0][0])
        heatmap = generate_gradcam_plus_plus(model, img_array)
        original_img_path, gradcam_img_path, rotated_heatmap = save_explanation_images(image, heatmap)
        context = build_result_context(
            prediction_score,
            original_img_path,
            gradcam_img_path,
            rotated_heatmap,
        )
        return render_template("result.html", **context)
    except Exception as exc:
        flash(f"Prediction failed: {exc}")
        return redirect(url_for("home"))


@app.route("/admin")
def admin_dashboard():
    if not login_required() or session.get("role") != "admin":
        return redirect(url_for("login"))

    conn = get_connection()
    total = conn.execute("SELECT COUNT(*) AS total FROM users").fetchone()["total"]
    conn.close()
    return render_template("admin.html", total=total)


@app.route("/manage-users", methods=["GET", "POST"])
def manage_users():
    if not login_required() or session.get("role") != "admin":
        return redirect(url_for("login"))

    conn = get_connection()

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")
        role = request.form.get("role", "doctor")

        try:
            conn.execute(
                "INSERT INTO users (username, password, role) VALUES (?, ?, ?)",
                (username, password, role),
            )
            conn.commit()
            flash("User added successfully.")
        except sqlite3.IntegrityError:
            flash("Username already exists.")

    users = conn.execute("SELECT id, username, role FROM users ORDER BY id").fetchall()
    conn.close()
    return render_template("manage_users.html", users=users)


@app.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("login"))


if __name__ == "__main__":
    ensure_static_dirs()
    init_db()
    app.run(debug=True)

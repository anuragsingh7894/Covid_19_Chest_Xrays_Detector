"""Model loading, image preprocessing, inference, Grad-CAM, and report helpers.

Designed to consume notebook_models.joblib exported directly from covid_19.ipynb
with VGG16 + Augmentation as the default model.
"""

from __future__ import annotations

import base64
import datetime as dt
import io
import json
from pathlib import Path
import pickle
import tempfile
from typing import Any
import zlib

import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

BASE_DIR = Path(__file__).resolve().parent
BUNDLE_PATH = BASE_DIR / "notebook_models.joblib"
ASSETS_DIR = BASE_DIR / "assets"
DATASET_ROOT = BASE_DIR / "data" / "Covid19-dataset"
DEFAULT_MODEL_NAME = "VGG16 + Augmentation"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB

CLASS_DISPLAY_META: dict[str, dict[str, str]] = {
    "Covid": {
        "label": "COVID-19",
        "headline": "COVID-19 Detected",
        "color": "#f43f5e",
        "bg": "rgba(244, 63, 94, 0.14)",
        "border": "rgba(244, 63, 94, 0.45)",
        "icon": "coronavirus",
        "badge_color": "red",
    },
    "Normal": {
        "label": "Normal",
        "headline": "Normal Chest X-Ray",
        "color": "#10b981",
        "bg": "rgba(16, 185, 129, 0.14)",
        "border": "rgba(16, 185, 129, 0.45)",
        "icon": "verified_user",
        "badge_color": "green",
    },
    "Viral Pneumonia": {
        "label": "Viral Pneumonia",
        "headline": "Viral Pneumonia Detected",
        "color": "#f59e0b",
        "bg": "rgba(245, 158, 11, 0.14)",
        "border": "rgba(245, 158, 11, 0.45)",
        "icon": "pulmonology",
        "badge_color": "orange",
    },
}

MODEL_ACCENTS: dict[str, dict[str, str]] = {
    "VGG16 + Augmentation": {"short": "VGG16 + Aug", "color": "#7c5cff", "icon": "hub"},
    "VGG16": {"short": "VGG16", "color": "#3b82f6", "icon": "layers"},
    "Basic CNN": {"short": "Basic CNN", "color": "#06b6d4", "icon": "neurology"},
    "Weighted CNN": {"short": "Weighted CNN", "color": "#10b981", "icon": "balance"},
    "Keras-Tuned CNN": {"short": "Tuned CNN", "color": "#a78bfa", "icon": "tune"},
}


@st.cache_data(show_spinner=False)
def load_asset_b64(filename: str) -> str:
    """Return base64-encoded asset string for reliable inline rendering."""
    path = ASSETS_DIR / filename
    if not path.is_file():
        return ""
    return base64.b64encode(path.read_bytes()).decode("ascii")


def _load_bundle_file(path: Path) -> Any:
    """Load a joblib bundle, falling back to stdlib zlib+pickle if joblib is missing."""
    try:
        import joblib

        return joblib.load(path)
    except ModuleNotFoundError:
        raw = path.read_bytes()
        try:
            raw = zlib.decompress(raw)
        except zlib.error:
            pass
        return pickle.loads(raw)


def _load_bundle_bytes(raw_bytes: bytes) -> Any:
    """Load a joblib bundle from raw bytes, falling back to stdlib zlib+pickle."""
    try:
        import joblib

        return joblib.load(io.BytesIO(raw_bytes))
    except ModuleNotFoundError:
        try:
            raw_bytes = zlib.decompress(raw_bytes)
        except zlib.error:
            pass
        return pickle.loads(raw_bytes)


@st.cache_resource(show_spinner=False)
def load_bundle(bundle_path_str: str = str(BUNDLE_PATH)) -> dict[str, Any]:
    """Load the serialized joblib bundle exported from covid_19.ipynb."""
    path = Path(bundle_path_str)
    if not path.is_file():
        raise FileNotFoundError(
            f"Model bundle not found at {path}. Run `export_notebook_models.py` first."
        )
    bundle = _load_bundle_file(path)
    bundle["_file_size_mb"] = round(path.stat().st_size / (1024 * 1024), 2)
    return bundle


def get_keras_model(model_name: str, model_info: dict[str, Any]) -> Any:
    """Deserialize and cache a single Keras model from its embedded .keras bytes."""
    cache: dict[str, Any] = st.session_state.setdefault("_loaded_keras_models", {})
    if model_name in cache:
        return cache[model_name]

    import tensorflow as tf  # Lazy import so UI layout renders quickly

    keras_bytes = model_info["model_keras_bytes"]
    with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as tmp:
        tmp.write(keras_bytes)
        tmp_path = Path(tmp.name)
    try:
        model = tf.keras.models.load_model(tmp_path, compile=False)
    finally:
        tmp_path.unlink(missing_ok=True)
    cache[model_name] = model
    return model


@st.cache_resource(show_spinner=False)
def load_bundled_keras_model(model_name: str, bundle_path_str: str = str(BUNDLE_PATH)) -> Any:
    """Shared process-wide cache for built-in notebook Keras models."""
    import tensorflow as tf

    bundle = load_bundle(bundle_path_str)
    info = bundle["models"][model_name]
    with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as tmp:
        tmp.write(info["model_keras_bytes"])
        tmp_path = Path(tmp.name)
    try:
        model = tf.keras.models.load_model(tmp_path, compile=False)
    finally:
        tmp_path.unlink(missing_ok=True)
    return model


def resolve_model(
    model_name: str,
    bundle: dict[str, Any],
    custom_models: dict[str, dict[str, Any]],
) -> tuple[Any, dict[str, Any]]:
    if model_name in custom_models:
        info = custom_models[model_name]
        return get_keras_model(model_name, info), info
    info = bundle["models"][model_name]
    return load_bundled_keras_model(model_name), info


def get_all_models_info(
    bundle: dict[str, Any],
    custom_models: dict[str, dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    merged = dict(bundle["models"])
    merged.update(custom_models)
    return merged


def preprocess_pil_image(
    img: Image.Image,
    input_size: tuple[int, int] | list[int],
    preprocessing: str,
) -> np.ndarray:
    """Match covid_19.ipynb preprocessing verbatim for each model."""
    h, w = int(input_size[0]), int(input_size[1])
    resized = img.convert("RGB").resize((w, h), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32)
    if preprocessing == "vgg16":
        import tensorflow as tf

        arr = tf.keras.applications.vgg16.preprocess_input(arr)
    else:
        arr = arr / 255.0
    return np.expand_dims(arr, axis=0)


def compute_risk_level(
    predicted_class: str,
    confidence: float,
    covid_prob: float,
    high_threshold: float = 0.70,
    moderate_threshold: float = 0.40,
) -> tuple[str, int, str]:
    """Return (label, filled_segments_out_of_5, hex_color)."""
    if predicted_class == "Covid":
        if covid_prob >= high_threshold:
            return "High", 5, "#f43f5e"
        if covid_prob >= moderate_threshold:
            return "Moderate", 4, "#f97316"
        return "Elevated", 3, "#f59e0b"
    if predicted_class == "Viral Pneumonia":
        if confidence >= high_threshold:
            return "Moderate", 3, "#f59e0b"
        return "Elevated", 2, "#fbbf24"
    # Normal
    if covid_prob >= moderate_threshold:
        return "Moderate", 3, "#f59e0b"
    if confidence >= high_threshold:
        return "Low", 1, "#10b981"
    return "Low-Mod", 2, "#34d399"


def image_to_thumbnail_b64(img: Image.Image, size: int = 128) -> str:
    thumb = img.convert("RGB").copy()
    thumb.thumbnail((size, size))
    buf = io.BytesIO()
    thumb.save(buf, format="JPEG", quality=80)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def predict_xray(
    img: Image.Image,
    filename: str,
    model_name: str,
    bundle: dict[str, Any],
    custom_models: dict[str, dict[str, Any]],
    high_threshold: float = 0.70,
    moderate_threshold: float = 0.40,
) -> dict[str, Any]:
    """Run real Keras inference and return structured prediction record."""
    model, info = resolve_model(model_name, bundle, custom_models)
    class_names: list[str] = info.get("report", {}).get("class_names", bundle["class_names"])
    x_batch = preprocess_pil_image(img, info["input_size"], info["preprocessing"])
    probs = model.predict(x_batch, verbose=0)[0]
    pred_idx = int(np.argmax(probs))
    pred_class = class_names[pred_idx]
    confidence = float(probs[pred_idx])
    prob_map = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
    covid_prob = prob_map.get("Covid", 0.0)
    risk_label, risk_segments, risk_color = compute_risk_level(
        pred_class, confidence, covid_prob, high_threshold, moderate_threshold
    )

    return {
        "id": dt.datetime.now().strftime("%Y%m%d%H%M%S%f"),
        "filename": filename,
        "model": model_name,
        "predicted_class": pred_class,
        "confidence": confidence,
        "probabilities": prob_map,
        "risk_label": risk_label,
        "risk_segments": risk_segments,
        "risk_color": risk_color,
        "timestamp": dt.datetime.now().strftime("%b %d, %Y · %I:%M %p"),
        "iso_time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "thumb_b64": image_to_thumbnail_b64(img, 160),
        "preview_b64": image_to_thumbnail_b64(img, 480),
        "image_size": list(img.size),
    }


def _find_last_conv_layer(model: Any) -> tuple[Any, Any] | None:
    """Locate the deepest Conv2D layer (handles nested VGG16 Functional backbone)."""
    import tensorflow as tf

    # Check nested functional/sequential backbones first (e.g. VGG16 inside Sequential)
    for layer in reversed(model.layers):
        if isinstance(layer, tf.keras.Model):
            for sub in reversed(layer.layers):
                if isinstance(sub, tf.keras.layers.Conv2D):
                    return layer, sub
        if isinstance(layer, tf.keras.layers.Conv2D):
            return None, layer
    return None


def compute_gradcam_overlay(
    img: Image.Image,
    model_name: str,
    bundle: dict[str, Any],
    custom_models: dict[str, dict[str, Any]],
    class_index: int | None = None,
    alpha: float = 0.42,
) -> Image.Image | None:
    """Generate a genuine Grad-CAM heatmap overlay using the model's last Conv2D."""
    try:
        import tensorflow as tf
        import matplotlib.cm as cm

        model, info = resolve_model(model_name, bundle, custom_models)
        found = _find_last_conv_layer(model)
        if found is None:
            return None
        nested_backbone, conv_layer = found
        x_batch = preprocess_pil_image(img, info["input_size"], info["preprocessing"])
        x_tensor = tf.convert_to_tensor(x_batch, dtype=tf.float32)

        if nested_backbone is not None:
            backbone_grad_model = tf.keras.Model(
                inputs=nested_backbone.inputs,
                outputs=[conv_layer.output, nested_backbone.output],
            )
            backbone_idx = model.layers.index(nested_backbone)
            tail_layers = model.layers[backbone_idx + 1 :]
            with tf.GradientTape() as tape:
                conv_out, features = backbone_grad_model(x_tensor, training=False)
                tape.watch(conv_out)
                y = features
                for tl in tail_layers:
                    y = tl(y, training=False)
                if class_index is None:
                    class_index = int(tf.argmax(y[0]))
                target_score = y[:, class_index]
            grads = tape.gradient(target_score, conv_out)
        else:
            conv_idx = model.layers.index(conv_layer)
            with tf.GradientTape() as tape:
                y = x_tensor
                conv_out = None
                for idx, layer in enumerate(model.layers):
                    y = layer(y, training=False)
                    if idx == conv_idx:
                        conv_out = y
                        tape.watch(conv_out)
                if class_index is None:
                    class_index = int(tf.argmax(y[0]))
                target_score = y[:, class_index]
            grads = tape.gradient(target_score, conv_out)

        if grads is None or conv_out is None:
            return None
        pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
        heatmap = tf.reduce_sum(conv_out[0] * pooled_grads, axis=-1)
        heatmap = tf.maximum(heatmap, 0)
        max_val = float(tf.reduce_max(heatmap))
        if max_val <= 1e-8:
            return None
        heatmap = (heatmap / max_val).numpy()

        # Resize heatmap to match original display image
        base_img = img.convert("RGB")
        hm_img = Image.fromarray(np.uint8(heatmap * 255)).resize(
            base_img.size, Image.Resampling.BILINEAR
        )
        hm_norm = np.asarray(hm_img, dtype=np.float32) / 255.0
        colored = cm.get_cmap("turbo")(hm_norm)[..., :3]
        blended = (
            (1.0 - alpha) * (np.asarray(base_img, dtype=np.float32) / 255.0)
            + alpha * colored
        )
        return Image.fromarray(np.uint8(np.clip(blended, 0, 1) * 255))
    except Exception:  # noqa: BLE001
        return None


def build_models_comparison_df(
    models_info: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    rows = []
    for name, info in models_info.items():
        r = info.get("report", {})
        rows.append(
            {
                "Model": name,
                "Type": info.get("model_type", "Neural Network"),
                "Preprocessing": info.get("preprocessing", "rescale"),
                "Input Size": f"{info['input_size'][0]} × {info['input_size'][1]}",
                "Test Accuracy": float(r.get("test_accuracy", 0.0)),
                "Train Accuracy": float(r.get("train_accuracy_final", 0.0)),
                "Val Accuracy": float(r.get("val_accuracy_final", 0.0)),
                "Precision": float(r.get("weighted_precision", 0.0)),
                "Recall": float(r.get("weighted_recall", 0.0)),
                "F1-Score": float(r.get("weighted_f1", 0.0)),
                "Macro AUC": float(r.get("macro_roc_auc", 0.0)),
                "Total Params": int(r.get("total_params", 0)),
                "Trainable Params": int(r.get("trainable_params", 0)),
                "Overfitting": "Yes" if r.get("overfitting") else "No",
            }
        )
    return pd.DataFrame(rows)


def build_prediction_html_report(pred: dict[str, Any], model_report: dict[str, Any]) -> str:
    """Create a downloadable standalone HTML diagnostic summary report."""
    meta = CLASS_DISPLAY_META.get(pred["predicted_class"], CLASS_DISPLAY_META["Normal"])
    prob_rows = "".join(
        f"<tr><td style='padding:8px 12px;border-bottom:1px solid #24294a'>{cls}</td>"
        f"<td style='padding:8px 12px;border-bottom:1px solid #24294a;text-align:right;font-weight:600'>{prob * 100:.2f}%</td></tr>"
        for cls, prob in pred["probabilities"].items()
    )
    img_tag = (
        f"<img src='data:image/jpeg;base64,{pred['preview_b64']}' style='max-width:260px;border-radius:10px;border:1px solid #24294a' />"
        if pred.get("preview_b64")
        else ""
    )
    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8" />
<title>COVID-XRay AI Report - {pred['filename']}</title>
<style>
body{{font-family:Inter,system-ui,sans-serif;background:#070816;color:#f1f5f9;margin:0;padding:32px}}
.card{{max-width:760px;margin:0 auto;background:#0f1329;border:1px solid #24294a;border-radius:16px;padding:28px}}
h1{{margin:0 0 6px;font-size:24px}} .muted{{color:#94a3b8;font-size:13px}}
.grid{{display:flex;gap:24px;margin-top:24px;flex-wrap:wrap;align-items:flex-start}}
.badge{{display:inline-block;padding:8px 16px;border-radius:10px;background:{meta['bg']};border:1px solid {meta['border']};color:{meta['color']};font-weight:700;font-size:18px}}
table{{width:100%;border-collapse:collapse;margin-top:16px}}
.note{{margin-top:24px;padding:12px 16px;border-radius:10px;background:rgba(124,92,255,0.12);border:1px solid rgba(124,92,255,0.35);font-size:12px;color:#cbd5e1}}
</style></head>
<body><div class="card">
<h1>COVID-XRay AI — Diagnostic Analysis Report</h1>
<div class="muted">Generated: {pred['timestamp']} &nbsp;|&nbsp; Model: {pred['model']} &nbsp;|&nbsp; File: {pred['filename']}</div>
<div class="grid">
<div>{img_tag}</div>
<div style="flex:1;min-width:260px">
<div class="badge">{meta['headline']}</div>
<p style="margin:14px 0 6px;font-size:15px"><strong>Confidence:</strong> {pred['confidence']*100:.2f}%</p>
<p style="margin:0 0 6px;font-size:15px"><strong>Risk Level:</strong> <span style="color:{pred['risk_color']};font-weight:600">{pred['risk_label']}</span></p>
<p style="margin:0;font-size:13px" class="muted">Model Test Accuracy: {model_report.get('test_accuracy', 0)*100:.2f}% &nbsp;|&nbsp; Macro AUC: {model_report.get('macro_roc_auc', 0):.3f}</p>
<table><thead><tr><th style="text-align:left;padding:8px 12px;color:#94a3b8">Class</th><th style="text-align:right;padding:8px 12px;color:#94a3b8">Probability</th></tr></thead><tbody>{prob_rows}</tbody></table>
</div></div>
<div class="note"><strong>Research Disclaimer:</strong> This prediction is produced by an academic deep learning model trained on a 317-image Kaggle chest X-ray dataset (covid_19.ipynb). It is NOT a medical device and must NOT be used for clinical diagnosis without qualified radiological evaluation.</div>
</div></body></html>"""


def parse_custom_model_upload(uploaded_file: Any, bundle: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """Accept a user-uploaded .keras or .joblib model and validate compatibility."""
    suffix = Path(uploaded_file.name).suffix.lower()
    raw_bytes = uploaded_file.getvalue()
    if suffix == ".joblib":
        obj = _load_bundle_bytes(raw_bytes)
        if isinstance(obj, dict) and "models" in obj:
            first_name, first_info = next(iter(obj["models"].items()))
            if "model_keras_bytes" in first_info:
                return f"{first_name} (Custom)", first_info
        raise ValueError("Uploaded .joblib must match the notebook_models.joblib bundle format.")

    if suffix == ".keras":
        import tensorflow as tf

        with tempfile.NamedTemporaryFile(suffix=".keras", delete=False) as tmp:
            tmp.write(raw_bytes)
            tmp_path = Path(tmp.name)
        try:
            loaded = tf.keras.models.load_model(tmp_path, compile=False)
        finally:
            tmp_path.unlink(missing_ok=True)
        in_shape = loaded.input_shape
        h = int(in_shape[1] or 128)
        w = int(in_shape[2] or 128)
        name = Path(uploaded_file.name).stem
        info = {
            "source_model": "custom_upload",
            "model_type": "Uploaded Keras Model",
            "description": f"User-uploaded Keras model ({uploaded_file.name}).",
            "preprocessing": "vgg16" if "vgg16" in name.lower() else "rescale",
            "input_size": [h, w],
            "model_keras_bytes": raw_bytes,
            "report": {
                "class_names": list(bundle["class_names"]),
                "class_counts": bundle.get("dataset_summary", {}).get("class_counts", {}),
                "test_accuracy": 0.0,
                "train_accuracy_final": 0.0,
                "val_accuracy_final": 0.0,
                "overfitting": False,
                "weighted_precision": 0.0,
                "weighted_recall": 0.0,
                "weighted_f1": 0.0,
                "macro_roc_auc": 0.0,
                "per_class_auc": {},
                "confusion_matrix": [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
                "classification_report": {},
                "roc_plot": {"false_positive_rates": [], "true_positive_rates": {}},
                "training_history": {},
                "test_image_count": 0,
                "total_params": int(loaded.count_params()),
                "trainable_params": int(
                    sum(np.prod(v.shape) for v in loaded.trainable_variables)
                ),
            },
        }
        return name, info

    raise ValueError("Unsupported format. Upload a `.keras` or `.joblib` file.")


def load_local_dataset_samples(class_name: str, limit: int = 9) -> list[Path]:
    """Return local dataset sample paths if data/Covid19-dataset is available."""
    paths: list[Path] = []
    if not DATASET_ROOT.is_dir():
        return paths
    for split in ("test", "train"):
        folder = DATASET_ROOT / split / class_name
        if folder.is_dir():
            for p in sorted(folder.glob("*")):
                if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    paths.append(p)
                    if len(paths) >= limit:
                        return paths
    return paths


def serialize_history_csv(history: list[dict[str, Any]]) -> bytes:
    if not history:
        return b""
    rows = []
    for idx, item in enumerate(history, start=1):
        row = {
            "#": idx,
            "Filename": item["filename"],
            "Result": item["predicted_class"],
            "Confidence": f"{item['confidence']*100:.2f}%",
            "Risk Level": item["risk_label"],
            "Model": item["model"],
            "Date & Time": item["timestamp"],
        }
        for k, v in item["probabilities"].items():
            row[f"Prob {k}"] = f"{v*100:.2f}%"
        rows.append(row)
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def serialize_history_json(history: list[dict[str, Any]]) -> bytes:
    clean = [
        {k: v for k, v in item.items() if k not in {"thumb_b64", "preview_b64"}}
        for item in history
    ]
    return json.dumps(clean, indent=2).encode("utf-8")

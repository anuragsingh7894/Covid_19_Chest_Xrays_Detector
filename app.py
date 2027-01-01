"""COVID-XRay AI — Dark Neon Chest X-Ray Detection Dashboard (Streamlit).

Uses all 5 trained models from covid_19.ipynb stored in notebook_models.joblib.
Default active model: VGG16 + Augmentation.
"""

from __future__ import annotations

import base64
import io
import json
import os
from pathlib import Path
from typing import Any

import pandas as pd
from PIL import Image
import requests
import streamlit as st

from charts import (
    aspect_ratio_hist_option,
    brightness_summary_option,
    confusion_matrix_option,
    dataset_donut_option,
    model_comparison_bar_option,
    multi_model_metrics_option,
    roc_curve_option,
    split_distribution_option,
    training_history_option,
    tuner_trials_option,
)
from model_utils import (
    BUNDLE_PATH,
    CLASS_DISPLAY_META,
    DATASET_ROOT,
    DEFAULT_MODEL_NAME,
    MAX_UPLOAD_BYTES,
    build_models_comparison_df,
    build_prediction_html_report,
    compute_gradcam_overlay,
    get_all_models_info,
    load_bundle,
    load_local_dataset_samples,
    parse_custom_model_upload,
    predict_xray,
    serialize_history_csv,
    serialize_history_json,
)
from ui_styles import (
    inject_dashboard_css,
    render_card_header,
    render_hero_header,
    render_kpi_card,
    render_model_list_card,
    render_model_spec_kv,
    render_prediction_verdict_html,
    render_recent_predictions_table,
    render_sidebar_brand,
    render_sidebar_promo,
)

# ---------------------------------------------------------------------------
# Page Config (must be first Streamlit call)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="COVID-XRay AI — Chest X-Ray Detection Dashboard",
    page_icon=":material/pulmonology:",
    layout="wide",
    initial_sidebar_state="expanded",
)

NAV_ITEMS: list[tuple[str, str]] = [
    ("Dashboard", ":material/home:"),
    ("Predict (Upload)", ":material/upload:"),
    ("Models", ":material/layers:"),
    ("Analytics", ":material/bar_chart:"),
    ("Dataset", ":material/database:"),
    ("Experiments", ":material/science:"),
    ("History", ":material/history:"),
    ("Reports", ":material/description:"),
    ("Settings", ":material/settings:"),
]


# ---------------------------------------------------------------------------
# Session State Initialization
# ---------------------------------------------------------------------------
def init_state(bundle: dict[str, Any]) -> None:
    models = bundle.get("models", {})
    default_model = (
        DEFAULT_MODEL_NAME
        if DEFAULT_MODEL_NAME in models
        else bundle.get("default_model", next(iter(models)))
    )
    defaults: dict[str, Any] = {
        "nav_page": "Dashboard",
        "active_model": default_model,
        "default_model_pref": default_model,
        "custom_models": {},
        "prediction_history": [],
        "latest_prediction": None,
        "notifications": [
            f"Default model set to {default_model} (from covid_19.ipynb).",
            f"Loaded {len(models)} trained models from notebook_models.joblib.",
            "Academic research tool — not intended for clinical diagnosis.",
        ],
        "high_risk_threshold": 0.70,
        "mod_risk_threshold": 0.40,
        "enable_gradcam_default": True,
        "show_disclaimer": True,
        "user_name": "Anurag Singh",
        "user_role": "Data Scientist",
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v


# ---------------------------------------------------------------------------
# Utility Helpers
# ---------------------------------------------------------------------------
def decode_b64_image(b64_str: str) -> Image.Image:
    return Image.open(io.BytesIO(base64.b64decode(b64_str))).convert("RGB")


def push_prediction(pred: dict[str, Any]) -> None:
    st.session_state["latest_prediction"] = pred
    st.session_state["prediction_history"].insert(0, pred)
    meta = CLASS_DISPLAY_META.get(pred["predicted_class"], CLASS_DISPLAY_META["Normal"])
    note = f"{meta['label']} ({pred['confidence']*100:.1f}%) on {pred['filename']} via {pred['model']}."
    st.session_state["notifications"].insert(0, note)
    st.session_state["notifications"] = st.session_state["notifications"][:12]


def run_prediction_on_bytes(
    raw_bytes: bytes,
    filename: str,
    model_name: str,
    bundle: dict[str, Any],
) -> dict[str, Any] | None:
    if len(raw_bytes) > MAX_UPLOAD_BYTES:
        st.error(
            f"`{filename}` exceeds the 10 MB limit ({len(raw_bytes)/1024/1024:.1f} MB).",
            icon=":material/error:",
        )
        return None
    try:
        img = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not read image `{filename}`: {exc}", icon=":material/error:")
        return None

    pred = predict_xray(
        img=img,
        filename=filename,
        model_name=model_name,
        bundle=bundle,
        custom_models=st.session_state["custom_models"],
        high_threshold=st.session_state["high_risk_threshold"],
        moderate_threshold=st.session_state["mod_risk_threshold"],
    )
    push_prediction(pred)
    return pred


def get_initial_sample_prediction(bundle: dict[str, Any]) -> dict[str, Any] | None:
    """Return latest session prediction or a clearly labeled real sample from the test set."""
    if st.session_state["latest_prediction"] is not None:
        return st.session_state["latest_prediction"]
    samples = bundle.get("sample_xrays", [])
    if not samples:
        return None
    # Pick a Covid held-out sample as initial preview matching the reference visual
    sample = next((s for s in samples if s.get("pred_class") == "Covid"), samples[0])
    cls = sample["pred_class"]
    conf = float(sample["confidence"])
    probs = sample["probabilities"]
    covid_prob = float(probs.get("Covid", 0.0))
    from model_utils import compute_risk_level

    risk_lbl, risk_segs, risk_col = compute_risk_level(
        cls,
        conf,
        covid_prob,
        st.session_state["high_risk_threshold"],
        st.session_state["mod_risk_threshold"],
    )
    return {
        "id": "sample-preview",
        "filename": f"{sample['filename']} (sample)",
        "model": DEFAULT_MODEL_NAME if DEFAULT_MODEL_NAME in bundle["models"] else st.session_state["active_model"],
        "predicted_class": cls,
        "confidence": conf,
        "probabilities": probs,
        "risk_label": risk_lbl,
        "risk_segments": risk_segs,
        "risk_color": risk_col,
        "timestamp": "Held-out test sample",
        "thumb_b64": sample["jpeg_b64"],
        "preview_b64": sample["jpeg_b64"],
        "is_sample": True,
    }


def open_add_model_dialog(bundle: dict[str, Any]) -> None:
    @st.dialog("Add compatible model", icon=":material/add_circle:")
    def _dialog() -> None:
        st.caption(
            "Upload a `.keras` model or a `.joblib` bundle compatible with `notebook_models.joblib` "
            "to evaluate alongside the 5 models from `covid_19.ipynb`."
        )
        uploaded = st.file_uploader(
            "Model file",
            type=["keras", "joblib"],
            key="dialog_model_uploader",
        )
        make_active = st.checkbox(
            "Set as active model immediately",
            value=True,
            key="dialog_make_active",
        )
        if uploaded is not None:
            if st.button("Add model", type="primary", width="stretch", key="dialog_add_btn"):
                try:
                    with st.spinner("Validating model file..."):
                        name, info = parse_custom_model_upload(uploaded, bundle)
                    st.session_state["custom_models"][name] = info
                    if make_active:
                        st.session_state["active_model"] = name
                    st.session_state["notifications"].insert(0, f"Added custom model: {name}")
                    st.success(f"Added `{name}` successfully!", icon=":material/check_circle:")
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f"Failed to load model: {exc}", icon=":material/error:")

    _dialog()


def open_xray_zoom_dialog(pred: dict[str, Any]) -> None:
    @st.dialog(f"Chest X-Ray — {pred['filename']}", icon=":material/zoom_in:", width="large")
    def _dialog() -> None:
        img = decode_b64_image(pred.get("preview_b64") or pred["thumb_b64"])
        col_a, col_b = st.columns([1.2, 1])
        with col_a:
            st.image(img, width="stretch", alt=f"Full preview of chest X-ray {pred['filename']}")
        with col_b:
            render_prediction_verdict_html(pred)
            st.space("small")
            st.caption(f"Model: **{pred['model']}** · {pred['timestamp']}")
            for cls_name, prob in pred["probabilities"].items():
                lbl = CLASS_DISPLAY_META.get(cls_name, {}).get("label", cls_name)
                st.progress(float(prob), text=f"{lbl}: {prob*100:.2f}%")

    _dialog()


def render_top_bar(title: str, subtitle: str, bundle: dict[str, Any]) -> None:
    col_hero, col_bell, col_prof = st.columns([7.9, 0.55, 1.55], vertical_alignment="center")
    with col_hero:
        render_hero_header(title, subtitle)
    with col_bell:
        with st.container(key="top_bell_wrap"):
            with st.popover(
                f"{len(st.session_state['notifications'])}",
                icon=":material/notifications:",
                help="Recent alerts and notifications",
            ):
                st.markdown("**Notifications**")
                for note in st.session_state["notifications"][:8]:
                    st.caption(f"• {note}")
                if st.button("Clear alerts", width="stretch", key="clear_notifs_btn"):
                    st.session_state["notifications"] = []
                    st.rerun()
    with col_prof:
        with st.container(key="top_profile_wrap"):
            initials = "".join(w[0] for w in st.session_state["user_name"].split()[:2]).upper() or "AS"
            with st.popover(
                f"{initials} · {st.session_state['user_name']}",
                icon=":material/person:",
                help="Profile and quick actions",
            ):
                st.markdown(f"**{st.session_state['user_name']}**")
                st.caption(f"{st.session_state['user_role']} · Active: `{st.session_state['active_model']}`")
                if st.button("Switch to VGG16 + Augmentation", width="stretch", key="prof_default_btn"):
                    st.session_state["active_model"] = DEFAULT_MODEL_NAME
                    st.rerun()
                if st.button("Open Settings", width="stretch", key="prof_settings_btn"):
                    st.session_state["nav_page"] = "Settings"
                    st.rerun()
                if st.button("Reset Prediction History", width="stretch", key="prof_reset_btn"):
                    st.session_state["prediction_history"] = []
                    st.session_state["latest_prediction"] = None
                    st.rerun()


def render_sidebar(bundle: dict[str, Any]) -> str:
    render_sidebar_brand()
    with st.sidebar:
        for page_name, icon in NAV_ITEMS:
            is_active = st.session_state["nav_page"] == page_name
            if st.button(
                page_name,
                key=f"nav_{page_name}",
                icon=icon,
                type="primary" if is_active else "secondary",
                width="stretch",
            ):
                st.session_state["nav_page"] = page_name
                st.rerun()
    render_sidebar_promo()
    return st.session_state["nav_page"]


# ---------------------------------------------------------------------------
# Page 1: Main Dashboard (matches reference photo layout 1:1)
# ---------------------------------------------------------------------------
def page_dashboard(bundle: dict[str, Any], models_info: dict[str, dict[str, Any]]) -> None:
    render_top_bar(
        "AI-Powered COVID-19 Detection",
        "Upload a Chest X-Ray and let our CNN model detect COVID-19 with high accuracy.",
        bundle,
    )

    active_name = st.session_state["active_model"]
    if active_name not in models_info:
        active_name = DEFAULT_MODEL_NAME if DEFAULT_MODEL_NAME in models_info else next(iter(models_info))
        st.session_state["active_model"] = active_name

    comp_df = build_models_comparison_df(models_info)
    active_info = models_info[active_name]
    active_report = active_info["report"]

    # ---- Row 1: Upload | Prediction Result | Model Selection ----
    r1_upload, r1_result, r1_select = st.columns([3.7, 4.1, 2.2], gap="medium")

    with r1_upload:
        with st.container(border=True, height="stretch"):
            render_card_header("Upload Chest X-Ray", "↑")
            uploaded = st.file_uploader(
                "Upload Chest X-Ray image",
                type=["jpg", "jpeg", "png"],
                label_visibility="collapsed",
                help="Supported: JPG, PNG, JPEG | Max Size: 10 MB",
                key="dash_uploader",
            )
            st.caption("Supported: JPG, PNG, JPEG  |  Max Size: 10 MB")
            c_btn1, c_btn2 = st.columns([1.45, 1])
            with c_btn1:
                predict_clicked = st.button(
                    "Upload & Predict",
                    type="primary",
                    icon=":material/send:",
                    width="stretch",
                    key="dash_predict_btn",
                )
            with c_btn2:
                sample_clicked = st.button(
                    "Try Sample",
                    icon=":material/image:",
                    width="stretch",
                    key="dash_sample_btn",
                    help="Run live inference on a real held-out test X-ray",
                )

            if predict_clicked:
                if uploaded is None:
                    st.warning("Please select a chest X-ray image first.", icon=":material/warning:")
                else:
                    with st.spinner(f"Analyzing with {active_name}..."):
                        run_prediction_on_bytes(
                            uploaded.getvalue(), uploaded.name, active_name, bundle
                        )
                    st.rerun()

            if sample_clicked:
                samples = bundle.get("sample_xrays", [])
                if samples:
                    idx = len(st.session_state["prediction_history"]) % len(samples)
                    s = samples[idx]
                    with st.spinner(f"Running {active_name} on held-out sample..."):
                        run_prediction_on_bytes(
                            base64.b64decode(s["jpeg_b64"]),
                            s["filename"],
                            active_name,
                            bundle,
                        )
                    st.rerun()

    with r1_result:
        with st.container(border=True, height="stretch"):
            render_card_header("Prediction Result", "✦")
            shown_pred = get_initial_sample_prediction(bundle)
            if shown_pred is not None:
                res_img_col, res_info_col = st.columns([1, 1.35], vertical_alignment="center")
                with res_img_col:
                    img_obj = decode_b64_image(
                        shown_pred.get("preview_b64") or shown_pred["thumb_b64"]
                    )
                    st.image(
                        img_obj,
                        width="stretch",
                        alt=f"Chest X-ray {shown_pred['filename']}",
                    )
                    if st.button(
                        "Inspect",
                        icon=":material/open_in_full:",
                        size="small",
                        width="stretch",
                        key="dash_zoom_btn",
                    ):
                        open_xray_zoom_dialog(shown_pred)
                with res_info_col:
                    render_prediction_verdict_html(shown_pred)
                    note_txt = (
                        f"Preview: real held-out test sample · Model: {shown_pred['model']}"
                        if shown_pred.get("is_sample")
                        else f"File: {shown_pred['filename']} · Model: {shown_pred['model']}"
                    )
                    st.caption(note_txt)
            else:
                st.info("Upload a chest X-ray to display prediction results.", icon=":material/info:")

    with r1_select:
        with st.container(border=True, height="stretch"):
            render_card_header("Model Selection", "≡")
            model_names = list(models_info.keys())
            chosen = st.selectbox(
                "Active model",
                options=model_names,
                index=model_names.index(active_name),
                label_visibility="collapsed",
                key="dash_model_select",
            )
            if chosen != active_name:
                st.session_state["active_model"] = chosen
                st.rerun()
            render_model_spec_kv(models_info[active_name], active=True)

    st.space("xsmall")

    # ---- Row 2 & 3: Left (4 KPIs + Analytics Card) | Right (Models Card) ----
    left_main, right_models = st.columns([7.8, 2.2], gap="medium")

    with left_main:
        # Compute real deltas vs mean of all models in bundle
        avg_acc = float(comp_df["Test Accuracy"].mean())
        avg_prec = float(comp_df["Precision"].mean())
        avg_rec = float(comp_df["Recall"].mean())
        avg_f1 = float(comp_df["F1-Score"].mean())

        acc = float(active_report.get("test_accuracy", 0.0))
        prec = float(active_report.get("weighted_precision", 0.0))
        rec = float(active_report.get("weighted_recall", 0.0))
        f1 = float(active_report.get("weighted_f1", 0.0))

        k1, k2, k3, k4 = st.columns(4, gap="small")
        with k1:
            d = (acc - avg_acc) * 100
            render_kpi_card("⬡", f"{acc*100:.1f}%", "Model Accuracy", f"{abs(d):.1f}% vs avg", d >= 0, "#7c5cff")
        with k2:
            d = (prec - avg_prec) * 100
            render_kpi_card("✓", f"{prec:.3f}", "Precision", f"{abs(d):.1f}% vs avg", d >= 0, "#10b981")
        with k3:
            d = (rec - avg_rec) * 100
            render_kpi_card("◎", f"{rec:.3f}", "Recall", f"{abs(d):.1f}% vs avg", d >= 0, "#a78bfa")
        with k4:
            d = (f1 - avg_f1) * 100
            render_kpi_card("◈", f"{f1:.3f}", "F1-Score", f"{abs(d):.1f}% vs avg", d >= 0, "#8b5cf6")

        st.space("xsmall")

        # Analytics & Model Performance Card
        with st.container(border=True):
            hdr_l, hdr_r = st.columns([1.2, 2.0], vertical_alignment="center")
            with hdr_l:
                render_card_header("Analytics & Model Performance", "↗")
            with hdr_r:
                view_tab = st.segmented_control(
                    "Analytics view",
                    ["Overview", "Confusion Matrix", "ROC Curve", "Training History"],
                    default="Overview",
                    required=True,
                    label_visibility="collapsed",
                    key="dash_analytics_tab",
                )

            if view_tab == "Overview":
                c_bar, c_cm, c_roc = st.columns([1.15, 1.0, 1.15], gap="small")
                with c_bar:
                    st.caption("**Model Comparison (Accuracy)**")
                    bar_opt, _ = model_comparison_bar_option(comp_df, active_model=active_name)
                    st.echarts_chart(
                        bar_opt,
                        height=225,
                        key="dash_bar_cmp",
                        alt="Test accuracy comparison across all models from covid_19.ipynb",
                    )
                with c_cm:
                    st.caption("**Confusion Matrix**")
                    cm_opt = confusion_matrix_option(
                        active_report["confusion_matrix"], active_report["class_names"]
                    )
                    st.echarts_chart(
                        cm_opt,
                        height=225,
                        key="dash_cm_small",
                        alt=f"Confusion matrix for {active_name} across Covid, Normal, and Viral Pneumonia",
                    )
                with c_roc:
                    st.caption("**ROC Curve**")
                    roc_opt = roc_curve_option(active_report, compact=True)
                    st.echarts_chart(
                        roc_opt,
                        height=225,
                        key="dash_roc_small",
                        alt=f"Multi-class ROC curves for {active_name} with macro AUC score",
                    )
            elif view_tab == "Confusion Matrix":
                cm_col, rep_col = st.columns([1.1, 1])
                with cm_col:
                    st.echarts_chart(
                        confusion_matrix_option(
                            active_report["confusion_matrix"], active_report["class_names"]
                        ),
                        height=280,
                        key="dash_cm_big",
                        alt=f"Expanded confusion matrix for {active_name}",
                    )
                with rep_col:
                    cr = active_report.get("classification_report", {})
                    if cr:
                        rows = []
                        for cls in active_report["class_names"]:
                            if cls in cr:
                                rows.append(
                                    {
                                        "Class": cls,
                                        "Precision": round(cr[cls]["precision"], 4),
                                        "Recall": round(cr[cls]["recall"], 4),
                                        "F1": round(cr[cls]["f1-score"], 4),
                                        "Support": int(cr[cls]["support"]),
                                    }
                                )
                        st.dataframe(
                            pd.DataFrame(rows),
                            hide_index=True,
                            width="stretch",
                            alt=f"Per-class classification report for {active_name}",
                        )
            elif view_tab == "ROC Curve":
                st.echarts_chart(
                    roc_curve_option(active_report, compact=False),
                    height=280,
                    key="dash_roc_big",
                    alt=f"Expanded multi-class ROC curves for {active_name}",
                )
            else:
                h_acc, h_loss = st.columns(2)
                with h_acc:
                    st.echarts_chart(
                        training_history_option(active_report, "accuracy"),
                        height=255,
                        key="dash_hist_acc",
                        alt=f"Training and validation accuracy curve for {active_name}",
                    )
                with h_loss:
                    st.echarts_chart(
                        training_history_option(active_report, "loss"),
                        height=255,
                        key="dash_hist_loss",
                        alt=f"Training and validation loss curve for {active_name}",
                    )

    with right_models:
        with st.container(border=True, height="stretch"):
            mh1, mh2 = st.columns([1, 1.15], vertical_alignment="center")
            with mh1:
                render_card_header("Models", "≡")
            with mh2:
                if st.button(
                    "+ Add Model",
                    type="primary",
                    size="small",
                    width="stretch",
                    key="dash_add_model_btn",
                ):
                    open_add_model_dialog(bundle)

            for m_name, m_info in models_info.items():
                is_active = m_name == active_name
                mc_card, mc_act = st.columns([4.2, 1], vertical_alignment="center")
                with mc_card:
                    render_model_list_card(m_name, m_info, is_active=is_active)
                with mc_act:
                    choice = st.menu_button(
                        ":material/more_vert:",
                        ["Activate", "Inspect", "Compare"],
                        type="tertiary",
                        key=f"dash_mmenu_{m_name}",
                        help=f"Actions for {m_name}",
                    )
                    if choice == "Activate":
                        st.session_state["active_model"] = m_name
                        st.rerun()
                    elif choice == "Inspect":
                        st.session_state["active_model"] = m_name
                        st.session_state["nav_page"] = "Models"
                        st.rerun()
                    elif choice == "Compare":
                        st.session_state["nav_page"] = "Analytics"
                        st.rerun()

    st.space("xsmall")

    # ---- Row 4: Recent Predictions | Dataset Overview ----
    bot_left, bot_right = st.columns([6.7, 3.3], gap="medium")

    with bot_left:
        with st.container(border=True, height="stretch"):
            bh1, bh2 = st.columns([3, 1], vertical_alignment="center")
            with bh1:
                render_card_header("Recent Predictions", "◷")
            with bh2:
                if st.button(
                    "View all",
                    icon=":material/arrow_forward:",
                    type="tertiary",
                    size="small",
                    width="stretch",
                    key="dash_view_hist_btn",
                ):
                    st.session_state["nav_page"] = "History"
                    st.rerun()

            recent = st.session_state["prediction_history"][:5]
            if not recent:
                # Show real held-out test sample previews clearly marked as Sample
                preview_rows = []
                for s in bundle.get("sample_xrays", [])[:2]:
                    preview_rows.append(
                        {
                            "filename": s["filename"],
                            "predicted_class": s["pred_class"],
                            "confidence": float(s["confidence"]),
                            "model": DEFAULT_MODEL_NAME if DEFAULT_MODEL_NAME in bundle["models"] else active_name,
                            "timestamp": "Sample · Test Set",
                            "thumb_b64": s["jpeg_b64"],
                        }
                    )
                render_recent_predictions_table(preview_rows)
            else:
                render_recent_predictions_table(recent)

    with bot_right:
        with st.container(border=True, height="stretch"):
            render_card_header("Dataset Overview", "▤")
            ds_summary = bundle.get("dataset_summary", {})
            counts = ds_summary.get("class_counts") or active_report.get("class_counts", {})
            total_imgs = sum(counts.values())
            d_txt, d_donut = st.columns([0.85, 1.45], vertical_alignment="center")
            with d_txt:
                st.html(
                    f"""
<div style="padding-left:4px;">
  <div style="font-size:1.75rem;font-weight:800;color:#f8fafc;line-height:1.1;">{total_imgs:,}</div>
  <div style="font-size:0.78rem;color:#94a3b8;margin-top:4px;">Total Images</div>
  <div style="font-size:0.70rem;color:#64748b;margin-top:8px;">
    Train: {ds_summary.get('train_size', 200)} · Val: {ds_summary.get('val_size', 51)} · Test: {ds_summary.get('test_size', 66)}
  </div>
</div>
"""
                )
            with d_donut:
                st.echarts_chart(
                    dataset_donut_option(counts),
                    height=155,
                    key="dash_ds_donut",
                    alt="Class distribution donut chart for COVID-19, Normal, and Viral Pneumonia X-ray images",
                )

    if st.session_state["show_disclaimer"]:
        st.caption(
            ":material/info: **Academic Research Notice:** Predictions are produced by models trained in "
            "`covid_19.ipynb` on a 317-image Kaggle chest X-ray dataset. Default model: **VGG16 + Augmentation**. "
            "Not a certified medical device."
        )


# ---------------------------------------------------------------------------
# Page 2: Predict (Upload) Studio
# ---------------------------------------------------------------------------
def page_predict(bundle: dict[str, Any], models_info: dict[str, dict[str, Any]]) -> None:
    render_top_bar(
        "Chest X-Ray Prediction Studio",
        "Run single or batch predictions, inspect Grad-CAM heatmaps, and compare all 5 notebook models.",
        bundle,
    )

    active_name = st.session_state["active_model"]
    c_left, c_right = st.columns([1.05, 1.35], gap="medium")

    with c_left:
        with st.container(border=True):
            render_card_header("1. Select X-Ray Source", "↑")
            source_mode = st.segmented_control(
                "Input source",
                ["Upload Files", "Sample Test Images"],
                default="Upload Files",
                required=True,
                key="pred_source_mode",
            )
            chosen_model = st.selectbox(
                "Primary model",
                options=list(models_info.keys()),
                index=list(models_info.keys()).index(active_name),
                key="pred_model_sel",
            )
            show_gradcam = st.toggle(
                "Generate Grad-CAM attention heatmap",
                value=st.session_state["enable_gradcam_default"],
                key="pred_gradcam_toggle",
            )
            compare_all = st.toggle(
                "Compare all notebook models on this image",
                value=True,
                key="pred_compare_all_toggle",
            )

            selected_images: list[tuple[str, bytes]] = []
            if source_mode == "Upload Files":
                uploads = st.file_uploader(
                    "Upload one or more Chest X-Rays",
                    type=["jpg", "jpeg", "png"],
                    accept_multiple_files=True,
                    key="pred_multi_uploader",
                )
                if uploads:
                    selected_images = [(f.name, f.getvalue()) for f in uploads]
            else:
                samples = bundle.get("sample_xrays", [])
                labels = [
                    f"{s['filename']} (True: {s['true_class']})" for s in samples
                ]
                if labels:
                    picked_lbl = st.selectbox(
                        "Choose held-out test X-ray", labels, key="pred_sample_pick"
                    )
                    s = samples[labels.index(picked_lbl)]
                    selected_images = [(s["filename"], base64.b64decode(s["jpeg_b64"]))]
                    st.image(
                        decode_b64_image(s["jpeg_b64"]),
                        caption=f"Ground truth: {s['true_class']}",
                        width=220,
                        alt=f"Sample X-ray {s['filename']}",
                    )

            run_btn = st.button(
                "Run Analysis",
                type="primary",
                icon=":material/psychology:",
                width="stretch",
                disabled=not selected_images,
                key="pred_run_btn",
            )

    with c_right:
        with st.container(border=True):
            render_card_header("2. Analysis Results", "✦")
            if run_btn and selected_images:
                st.session_state["active_model"] = chosen_model
                for fname, fbytes in selected_images:
                    with st.spinner(f"Running {chosen_model} on {fname}..."):
                        pred = run_prediction_on_bytes(fbytes, fname, chosen_model, bundle)
                    if pred is None:
                        continue
                    img_obj = Image.open(io.BytesIO(fbytes)).convert("RGB")
                    st.markdown(f"#### `{fname}`")
                    if show_gradcam:
                        g_col1, g_col2 = st.columns(2)
                        with g_col1:
                            st.image(img_obj, caption="Original X-Ray", width="stretch", alt=f"Original X-ray {fname}")
                        with g_col2:
                            overlay = compute_gradcam_overlay(
                                img_obj,
                                chosen_model,
                                bundle,
                                st.session_state["custom_models"],
                            )
                            if overlay is not None:
                                st.image(
                                    overlay,
                                    caption="Grad-CAM Attention Overlay",
                                    width="stretch",
                                    alt=f"Grad-CAM heatmap overlay for {fname}",
                                )
                            else:
                                st.info("Grad-CAM unavailable for this architecture.")
                    else:
                        st.image(img_obj, width=260, alt=f"Chest X-ray {fname}")

                    render_prediction_verdict_html(pred)
                    st.space("xsmall")
                    for cls_name, prob in pred["probabilities"].items():
                        lbl = CLASS_DISPLAY_META.get(cls_name, {}).get("label", cls_name)
                        st.progress(float(prob), text=f"{lbl}: {prob*100:.2f}%")

                    if compare_all:
                        st.markdown("**All-Model Consensus**")
                        rows = []
                        for m_name in models_info:
                            mp = predict_xray(
                                img_obj,
                                fname,
                                m_name,
                                bundle,
                                st.session_state["custom_models"],
                                st.session_state["high_risk_threshold"],
                                st.session_state["mod_risk_threshold"],
                            )
                            rows.append(
                                {
                                    "Model": m_name,
                                    "Prediction": CLASS_DISPLAY_META.get(mp["predicted_class"], {}).get("label", mp["predicted_class"]),
                                    "Confidence": f"{mp['confidence']*100:.2f}%",
                                    "Risk": mp["risk_label"],
                                    "Covid %": f"{mp['probabilities'].get('Covid', 0)*100:.1f}%",
                                    "Normal %": f"{mp['probabilities'].get('Normal', 0)*100:.1f}%",
                                    "Viral Pneu. %": f"{mp['probabilities'].get('Viral Pneumonia', 0)*100:.1f}%",
                                }
                            )
                        st.dataframe(
                            pd.DataFrame(rows),
                            hide_index=True,
                            width="stretch",
                            alt=f"Cross-model prediction consensus for {fname}",
                        )

                    html_rep = build_prediction_html_report(pred, models_info[chosen_model]["report"])
                    st.download_button(
                        "Download HTML Report",
                        data=html_rep.encode("utf-8"),
                        file_name=f"covid_xray_report_{Path(fname).stem}.html",
                        mime="text/html",
                        icon=":material/download:",
                        key=f"dl_rep_{pred['id']}",
                    )
                    st.divider(gap="small")
            elif st.session_state["latest_prediction"] is not None:
                pred = st.session_state["latest_prediction"]
                st.caption(f"Most recent prediction: **{pred['filename']}** via **{pred['model']}**")
                c1, c2 = st.columns([1, 1.3])
                with c1:
                    st.image(
                        decode_b64_image(pred.get("preview_b64") or pred["thumb_b64"]),
                        width="stretch",
                        alt=f"Latest analyzed X-ray {pred['filename']}",
                    )
                with c2:
                    render_prediction_verdict_html(pred)
                    for cls_name, prob in pred["probabilities"].items():
                        lbl = CLASS_DISPLAY_META.get(cls_name, {}).get("label", cls_name)
                        st.progress(float(prob), text=f"{lbl}: {prob*100:.2f}%")
            else:
                st.info(
                    "Select an image or held-out test sample on the left and click **Run Analysis**.",
                    icon=":material/upload:",
                )


# ---------------------------------------------------------------------------
# Page 3: Models Management & Comparison
# ---------------------------------------------------------------------------
def page_models(bundle: dict[str, Any], models_info: dict[str, dict[str, Any]]) -> None:
    render_top_bar(
        "Model Registry",
        "Inspect, activate, and compare all 5 trained models exported from covid_19.ipynb.",
        bundle,
    )
    active_name = st.session_state["active_model"]
    top_l, top_r = st.columns([4, 1.2], vertical_alignment="center")
    with top_l:
        st.caption(
            f"Active model: **{active_name}** · Default website model: **{DEFAULT_MODEL_NAME}** · "
            f"Bundle: `notebook_models.joblib` ({bundle.get('_file_size_mb', 0):.2f} MB)"
        )
    with top_r:
        if st.button("+ Add Model", type="primary", width="stretch", key="models_add_btn"):
            open_add_model_dialog(bundle)

    comp_df = build_models_comparison_df(models_info)
    st.dataframe(
        comp_df.style.format(
            {
                "Test Accuracy": "{:.2%}",
                "Train Accuracy": "{:.2%}",
                "Val Accuracy": "{:.2%}",
                "Precision": "{:.4f}",
                "Recall": "{:.4f}",
                "F1-Score": "{:.4f}",
                "Macro AUC": "{:.4f}",
                "Total Params": "{:,}",
                "Trainable Params": "{:,}",
            }
        ),
        hide_index=True,
        width="stretch",
        alt="Comparison table of all models from covid_19.ipynb",
    )

    st.space("small")
    for m_name, info in models_info.items():
        r = info["report"]
        is_active = m_name == active_name
        with st.container(border=True):
            c1, c2, c3 = st.columns([2.4, 2.2, 1.2], vertical_alignment="center")
            with c1:
                badge = " :green-badge[Active]" if is_active else ""
                default_badge = " :violet-badge[Default]" if m_name == DEFAULT_MODEL_NAME else ""
                st.markdown(f"### {m_name}{badge}{default_badge}")
                st.caption(info.get("description", ""))
            with c2:
                m1, m2, m3 = st.columns(3)
                m1.metric("Test Acc", f"{r.get('test_accuracy', 0)*100:.2f}%")
                m2.metric("Macro AUC", f"{r.get('macro_roc_auc', 0):.3f}")
                m3.metric("Trainable", f"{r.get('trainable_params', 0):,}")
            with c3:
                if not is_active:
                    if st.button("Set Active", type="primary", width="stretch", key=f"act_{m_name}"):
                        st.session_state["active_model"] = m_name
                        st.rerun()
                else:
                    st.badge("Active Model", icon=":material/check_circle:", color="green")
                if m_name in st.session_state["custom_models"]:
                    if st.button("Remove", type="tertiary", width="stretch", key=f"rm_{m_name}"):
                        del st.session_state["custom_models"][m_name]
                        if st.session_state["active_model"] == m_name:
                            st.session_state["active_model"] = DEFAULT_MODEL_NAME
                        st.rerun()

            with st.expander(
                "View classification report & technical specs",
                on_change="rerun",
                key=f"exp_{m_name}",
            ) as exp:
                if exp.open:
                    st.caption(
                        f"Source variable: `{info.get('source_model')}` · "
                        f"Preprocessing: `{info.get('preprocessing')}` · "
                        f"Input shape: `{info['input_size'][0]}×{info['input_size'][1]}×3` · "
                        f"Total params: `{r.get('total_params', 0):,}`"
                    )
                    cr = r.get("classification_report", {})
                    if cr:
                        st.dataframe(
                            pd.DataFrame(cr).T.round(4),
                            width="stretch",
                            alt=f"Classification report for {m_name}",
                        )


# ---------------------------------------------------------------------------
# Page 4: Analytics Workbench
# ---------------------------------------------------------------------------
def page_analytics(bundle: dict[str, Any], models_info: dict[str, dict[str, Any]]) -> None:
    render_top_bar(
        "Analytics & Performance",
        "Deep evaluation across confusion matrices, multi-class ROC curves, and training histories.",
        bundle,
    )
    comp_df = build_models_comparison_df(models_info)
    model_names = list(models_info.keys())
    selected = st.selectbox(
        "Select model to analyze",
        options=model_names,
        index=model_names.index(st.session_state["active_model"]),
        key="analytics_model_sel",
    )
    report = models_info[selected]["report"]

    with st.container(border=True):
        render_card_header("All-Model Multi-Metric Benchmark", "↗")
        st.echarts_chart(
            multi_model_metrics_option(comp_df),
            height=300,
            key="analytics_grouped_bar",
            alt="Grouped bar chart comparing accuracy, precision, recall, F1, and macro AUC across all models",
        )

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            render_card_header(f"Confusion Matrix — {selected}", "▦")
            st.echarts_chart(
                confusion_matrix_option(report["confusion_matrix"], report["class_names"]),
                height=310,
                key="analytics_cm",
                alt=f"Confusion matrix heatmap for {selected}",
            )
    with c2:
        with st.container(border=True):
            render_card_header(f"Multi-Class ROC Curve — {selected}", "∿")
            st.echarts_chart(
                roc_curve_option(report, compact=False),
                height=310,
                key="analytics_roc",
                alt=f"Multi-class one-vs-rest ROC curves for {selected}",
            )

    c3, c4 = st.columns(2, gap="medium")
    with c3:
        with st.container(border=True):
            render_card_header("Training vs Validation Accuracy", "↑")
            st.echarts_chart(
                training_history_option(report, "accuracy"),
                height=280,
                key="analytics_hist_acc",
                alt=f"Training and validation accuracy history for {selected}",
            )
    with c4:
        with st.container(border=True):
            render_card_header("Training vs Validation Loss", "↓")
            st.echarts_chart(
                training_history_option(report, "loss"),
                height=280,
                key="analytics_hist_loss",
                alt=f"Training and validation loss history for {selected}",
            )


# ---------------------------------------------------------------------------
# Page 5: Dataset Explorer
# ---------------------------------------------------------------------------
def page_dataset(bundle: dict[str, Any]) -> None:
    render_top_bar(
        "Dataset Explorer & EDA",
        "Inspect the Kaggle COVID-19 Chest X-Ray dataset used in covid_19.ipynb (317 total images).",
        bundle,
    )
    ds = bundle.get("dataset_summary", {})
    counts = ds.get("class_counts", {})
    split_counts = ds.get("split_counts", {})
    eda_records = ds.get("eda_records", [])
    eda_df = pd.DataFrame(eda_records) if eda_records else pd.DataFrame()
    class_names = bundle.get("class_names", ["Covid", "Normal", "Viral Pneumonia"])

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Images", f"{ds.get('total_images', sum(counts.values())):,}", border=True)
    k2.metric("Training Split", f"{ds.get('train_size', 200)}", border=True)
    k3.metric("Validation Split", f"{ds.get('val_size', 51)}", border=True)
    k4.metric("Held-Out Test", f"{ds.get('test_size', 66)}", border=True)

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            render_card_header("Overall Class Distribution", "◔")
            st.echarts_chart(
                dataset_donut_option(counts),
                height=260,
                key="ds_donut_big",
                alt="Donut chart of overall dataset class distribution",
            )
    with c2:
        with st.container(border=True):
            render_card_header("Class Distribution Across Splits", "▥")
            st.echarts_chart(
                split_distribution_option(split_counts, class_names),
                height=260,
                key="ds_split_bar",
                alt="Grouped bar chart of training, validation, and test image counts by class",
            )

    if not eda_df.empty:
        c3, c4 = st.columns(2, gap="medium")
        with c3:
            with st.container(border=True):
                render_card_header("Image Brightness by Class", "☀")
                st.echarts_chart(
                    brightness_summary_option(eda_df),
                    height=260,
                    key="ds_bright",
                    alt="Min, mean, and max grayscale brightness by class",
                )
        with c4:
            with st.container(border=True):
                render_card_header("Original Aspect Ratio Distribution", "▭")
                st.echarts_chart(
                    aspect_ratio_hist_option(eda_df),
                    height=260,
                    key="ds_aspect",
                    alt="Histogram of original chest X-ray aspect ratios",
                )

    with st.container(border=True):
        render_card_header("Class Imbalance Weights (Model 4: Weighted CNN)", "⚖")
        cw = ds.get("class_weights", {})
        if cw:
            cw_cols = st.columns(len(cw))
            for col, (cname, weight) in zip(cw_cols, cw.items()):
                col.metric(f"{cname} weight", f"{weight:.4f}", border=True)

    with st.container(border=True):
        render_card_header("Sample Chest X-Ray Gallery", "🖼")
        cls_filter = st.segmented_control(
            "Filter class",
            class_names,
            default=class_names[0],
            required=True,
            key="ds_gallery_cls",
        )
        local_paths = load_local_dataset_samples(cls_filter, limit=6)
        if local_paths:
            gcols = st.columns(3)
            for idx, path in enumerate(local_paths):
                with gcols[idx % 3]:
                    st.image(
                        str(path),
                        caption=f"{cls_filter} · {path.name}",
                        width="stretch",
                        alt=f"Chest X-ray sample {path.name} labeled {cls_filter}",
                    )
        else:
            embedded = [
                s for s in bundle.get("sample_xrays", []) if s["true_class"] == cls_filter
            ]
            if embedded:
                st.caption("Showing embedded held-out test thumbnails (raw dataset folder not deployed).")
                gcols = st.columns(len(embedded))
                for col, s in zip(gcols, embedded):
                    with col:
                        st.image(
                            decode_b64_image(s["jpeg_b64"]),
                            caption=f"{s['true_class']} · {s['filename']}",
                            width="stretch",
                            alt=f"Embedded sample X-ray {s['filename']}",
                        )

    if not eda_df.empty:
        with st.expander(
            "Explore full image EDA metadata table",
            on_change="rerun",
            key="ds_meta_exp",
        ) as ds_exp:
            if ds_exp.open:
                st.dataframe(eda_df, hide_index=True, width="stretch", alt="Per-image EDA metadata table")


# ---------------------------------------------------------------------------
# Page 6: Experiments & Keras Tuner Trials
# ---------------------------------------------------------------------------
def page_experiments(bundle: dict[str, Any], models_info: dict[str, dict[str, Any]]) -> None:
    render_top_bar(
        "Experiments & Hyperparameter Tuning",
        "Complete model comparison and Keras Tuner RandomSearch log from covid_19.ipynb.",
        bundle,
    )
    comp_df = build_models_comparison_df(models_info)
    with st.container(border=True):
        render_card_header("Model Comparison Summary (Notebook Section 8)", "⚗")
        st.dataframe(
            comp_df[
                [
                    "Model",
                    "Train Accuracy",
                    "Val Accuracy",
                    "Test Accuracy",
                    "F1-Score",
                    "Macro AUC",
                    "Overfitting",
                    "Total Params",
                    "Trainable Params",
                ]
            ].style.format(
                {
                    "Train Accuracy": "{:.4f}",
                    "Val Accuracy": "{:.4f}",
                    "Test Accuracy": "{:.4f}",
                    "F1-Score": "{:.4f}",
                    "Macro AUC": "{:.4f}",
                    "Total Params": "{:,}",
                    "Trainable Params": "{:,}",
                }
            ),
            hide_index=True,
            width="stretch",
            alt="Notebook experiment comparison table including overfitting indicators",
        )

    trials = bundle.get("tuner_trials", [])
    if trials:
        trials_df = pd.DataFrame(trials)
        best_hp = bundle.get("best_tuner_hp", {})
        with st.container(border=True):
            render_card_header("Keras Tuner RandomSearch Trials (cnn_tuning/covid_xray)", "◎")
            st.caption(
                f"Best trial: **trial_{best_hp.get('trial_id', '03')}** · "
                f"val_accuracy = **{best_hp.get('val_accuracy', 0)*100:.2f}%** · "
                f"optimizer = `{best_hp.get('optimizer')}` · lr = `{best_hp.get('learning_rate')}` · "
                f"blocks = `{best_hp.get('num_blocks')}` · dense = `{best_hp.get('dense_units')}`"
            )
            st.echarts_chart(
                tuner_trials_option(trials_df),
                height=280,
                key="exp_tuner_chart",
                alt="Validation accuracy across all 15 Keras Tuner RandomSearch trials",
            )
            st.dataframe(
                trials_df,
                hide_index=True,
                width="stretch",
                alt="Full Keras Tuner hyperparameter search results table",
            )


# ---------------------------------------------------------------------------
# Page 7: Prediction History
# ---------------------------------------------------------------------------
def page_history(bundle: dict[str, Any]) -> None:
    render_top_bar(
        "Prediction History",
        "Search, inspect, filter, and export all X-ray predictions made in this session.",
        bundle,
    )
    history = st.session_state["prediction_history"]
    if not history:
        st.info(
            "No predictions recorded in this session yet. Go to **Dashboard** or **Predict (Upload)** "
            "to analyze a chest X-ray or test sample.",
            icon=":material/history:",
        )
        return

    f1, f2, f3 = st.columns([2, 1.2, 1], vertical_alignment="bottom")
    with f1:
        query = st.text_input("Search filename or model", placeholder="Search...", key="hist_search")
    with f2:
        cls_filter = st.multiselect(
            "Filter class",
            options=bundle["class_names"],
            default=bundle["class_names"],
            key="hist_cls_filter",
        )
    with f3:
        if st.button("Clear All", type="secondary", width="stretch", key="hist_clear_all"):
            st.session_state["prediction_history"] = []
            st.session_state["latest_prediction"] = None
            st.rerun()

    filtered = [
        h
        for h in history
        if h["predicted_class"] in cls_filter
        and (
            not query
            or query.lower() in h["filename"].lower()
            or query.lower() in h["model"].lower()
        )
    ]

    e1, e2, _ = st.columns([1, 1, 3])
    with e1:
        st.download_button(
            "Export CSV",
            data=serialize_history_csv(filtered),
            file_name="covid_xray_history.csv",
            mime="text/csv",
            icon=":material/download:",
            width="stretch",
        )
    with e2:
        st.download_button(
            "Export JSON",
            data=serialize_history_json(filtered),
            file_name="covid_xray_history.json",
            mime="application/json",
            icon=":material/code:",
            width="stretch",
        )

    with st.container(border=True):
        render_recent_predictions_table(filtered)

    for idx, item in enumerate(filtered):
        with st.container(border=True):
            c1, c2, c3, c4 = st.columns([0.7, 2.5, 1.3, 1.2], vertical_alignment="center")
            with c1:
                st.image(decode_b64_image(item["thumb_b64"]), width=64, alt=f"Thumbnail {item['filename']}")
            with c2:
                st.markdown(f"**{item['filename']}**")
                st.caption(f"{item['model']} · {item['timestamp']}")
            with c3:
                meta = CLASS_DISPLAY_META.get(item["predicted_class"], CLASS_DISPLAY_META["Normal"])
                st.badge(f"{meta['label']} ({item['confidence']*100:.1f}%)", color=meta["badge_color"])
            with c4:
                if st.button("Inspect", key=f"hist_insp_{idx}_{item['id']}", width="stretch"):
                    open_xray_zoom_dialog(item)


# ---------------------------------------------------------------------------
# Page 8: Reports Export
# ---------------------------------------------------------------------------
def page_reports(bundle: dict[str, Any], models_info: dict[str, dict[str, Any]]) -> None:
    render_top_bar(
        "Reports & Exports",
        "Download diagnostic HTML reports and full model benchmark spreadsheets.",
        bundle,
    )
    comp_df = build_models_comparison_df(models_info)

    with st.container(border=True):
        render_card_header("Model Evaluation Benchmark Export", "▤")
        st.dataframe(comp_df, hide_index=True, width="stretch", alt="Model evaluation metrics summary")
        c1, c2 = st.columns(2)
        with c1:
            st.download_button(
                "Download Benchmark CSV",
                data=comp_df.to_csv(index=False).encode("utf-8"),
                file_name="covid_xray_model_benchmark.csv",
                mime="text/csv",
                type="primary",
                icon=":material/download:",
                width="stretch",
            )
        with c2:
            st.download_button(
                "Download Benchmark JSON",
                data=json.dumps(
                    {name: info["report"] for name, info in models_info.items()},
                    indent=2,
                ).encode("utf-8"),
                file_name="covid_xray_model_reports.json",
                mime="application/json",
                icon=":material/code:",
                width="stretch",
            )

    with st.container(border=True):
        render_card_header("Individual Diagnostic HTML Report", "📄")
        history = st.session_state["prediction_history"]
        if not history:
            st.info(
                "Run a prediction on **Dashboard** or **Predict (Upload)** first to generate an individual diagnostic report.",
                icon=":material/info:",
            )
        else:
            options = [f"{i+1}. {h['filename']} — {h['predicted_class']} ({h['confidence']*100:.1f}%)" for i, h in enumerate(history)]
            picked = st.selectbox("Select prediction record", options, key="rep_pred_pick")
            pred = history[options.index(picked)]
            model_rep = models_info.get(pred["model"], models_info[DEFAULT_MODEL_NAME])["report"]
            html_bytes = build_prediction_html_report(pred, model_rep).encode("utf-8")
            st.download_button(
                "Download Standalone HTML Report",
                data=html_bytes,
                file_name=f"covid_xray_report_{Path(pred['filename']).stem}.html",
                mime="text/html",
                type="primary",
                icon=":material/download:",
            )


# ---------------------------------------------------------------------------
# Page 9: Settings
# ---------------------------------------------------------------------------
def page_settings(bundle: dict[str, Any], models_info: dict[str, dict[str, Any]]) -> None:
    render_top_bar(
        "Settings & Bundle Info",
        "Customize default model, risk thresholds, UI options, and inspect notebook_models.joblib.",
        bundle,
    )
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            render_card_header("Model & Risk Preferences", "⚙")
            mnames = list(models_info.keys())
            new_default = st.selectbox(
                "Default active model",
                options=mnames,
                index=mnames.index(st.session_state["active_model"]),
                key="set_default_model",
            )
            high_t = st.slider(
                "High risk probability threshold",
                min_value=0.50,
                max_value=0.95,
                value=float(st.session_state["high_risk_threshold"]),
                step=0.05,
                key="set_high_t",
            )
            mod_t = st.slider(
                "Moderate risk probability threshold",
                min_value=0.20,
                max_value=float(high_t) - 0.05,
                value=min(float(st.session_state["mod_risk_threshold"]), float(high_t) - 0.05),
                step=0.05,
                key="set_mod_t",
            )
            gradcam_def = st.toggle(
                "Enable Grad-CAM heatmap by default in Predict studio",
                value=bool(st.session_state["enable_gradcam_default"]),
                key="set_gradcam",
            )
            disclaimer = st.toggle(
                "Show academic research disclaimer banner",
                value=bool(st.session_state["show_disclaimer"]),
                key="set_disclaimer",
            )
            if st.button("Save Preferences", type="primary", width="stretch", key="set_save_btn"):
                st.session_state["active_model"] = new_default
                st.session_state["default_model_pref"] = new_default
                st.session_state["high_risk_threshold"] = high_t
                st.session_state["mod_risk_threshold"] = mod_t
                st.session_state["enable_gradcam_default"] = gradcam_def
                st.session_state["show_disclaimer"] = disclaimer
                st.success("Preferences saved!", icon=":material/check_circle:")
                st.rerun()

    with c2:
        with st.container(border=True):
            render_card_header("Profile & Bundle Diagnostics", "ⓘ")
            st.text_input("Display name", value=st.session_state["user_name"], key="set_uname")
            st.text_input("Role", value=st.session_state["user_role"], key="set_urole")
            if st.button("Update profile label", width="stretch", key="set_prof_btn"):
                st.session_state["user_name"] = st.session_state["set_uname"]
                st.session_state["user_role"] = st.session_state["set_urole"]
                st.rerun()

            st.space("small")
            st.json(
                {
                    "bundle_path": str(BUNDLE_PATH.name),
                    "bundle_size_mb": bundle.get("_file_size_mb"),
                    "format_version": bundle.get("format_version"),
                    "framework": bundle.get("framework"),
                    "default_model": bundle.get("default_model"),
                    "classes": bundle.get("class_names"),
                    "model_count": len(bundle.get("models", {})),
                    "created_at": bundle.get("created_at"),
                    "local_dataset_available": DATASET_ROOT.is_dir(),
                }
            )
            if st.button("Reset cache & history", type="secondary", width="stretch", key="set_reset_btn"):
                st.cache_data.clear()
                st.cache_resource.clear()
                st.session_state["prediction_history"] = []
                st.session_state["latest_prediction"] = None
                st.rerun()


# ---------------------------------------------------------------------------
# Remote Model Download (GitHub Releases)
# ---------------------------------------------------------------------------
MODEL_URL = (
    "https://github.com/anuragsingh7894/Covid_19_Chest_Xrays_Detector"
    "/releases/download/covid_19_xrays_ai/notebook_models.joblib"
)
MODEL_PATH = str(BUNDLE_PATH)


@st.cache_resource(show_spinner="Downloading & loading model bundle (~158 MB)...")
def load_model() -> dict[str, Any]:
    if not os.path.exists(MODEL_PATH):
        tmp_path = f"{MODEL_PATH}.tmp"
        try:
            response = requests.get(MODEL_URL, stream=True, timeout=300)
            response.raise_for_status()
            with open(tmp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)
            os.replace(tmp_path, MODEL_PATH)
        except Exception:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)
            raise

    return load_bundle(MODEL_PATH)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
try:
    bundle = load_model()
except (FileNotFoundError, requests.RequestException) as exc:
    st.error(
        f"Failed to load model bundle from `{MODEL_PATH}` (source: `{MODEL_URL}`): {exc}",
        title="Model download or load failed",
        icon=":material/error:",
    )
    st.stop()

init_state(bundle)
inject_dashboard_css()

models_info = get_all_models_info(bundle, st.session_state["custom_models"])
current_page = render_sidebar(bundle)

if current_page == "Dashboard":
    page_dashboard(bundle, models_info)
elif current_page == "Predict (Upload)":
    page_predict(bundle, models_info)
elif current_page == "Models":
    page_models(bundle, models_info)
elif current_page == "Analytics":
    page_analytics(bundle, models_info)
elif current_page == "Dataset":
    page_dataset(bundle)
elif current_page == "Experiments":
    page_experiments(bundle, models_info)
elif current_page == "History":
    page_history(bundle)
elif current_page == "Reports":
    page_reports(bundle, models_info)
elif current_page == "Settings":
    page_settings(bundle, models_info)

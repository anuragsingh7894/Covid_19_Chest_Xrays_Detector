"""Custom neon dark dashboard styling and visual components for COVID-XRay AI.

Faithfully matches the attached reference screenshot using the generated
neon lungs hero banner, logo icon, and neural network sphere icon.
"""

from __future__ import annotations

import html
from typing import Any

import streamlit as st

from model_utils import CLASS_DISPLAY_META, MODEL_ACCENTS, load_asset_b64


def inject_dashboard_css() -> None:
    """Inject scoped neon dark glassmorphism CSS matching the reference dashboard."""
    hero_b64 = load_asset_b64("hero_banner.jpg")
    hero_bg = (
        f"linear-gradient(90deg, #070816 0%, rgba(7,8,22,0.92) 38%, rgba(7,8,22,0.35) 68%, rgba(7,8,22,0.72) 100%), "
        f"url('data:image/jpeg;base64,{hero_b64}')"
        if hero_b64
        else "radial-gradient(ellipse at 75% 40%, rgba(124,92,255,0.28), #070816 70%)"
    )

    css = f"""
<style>
/* ---- Global Dark Neon Canvas ---- */
.stApp {{
    background:
        radial-gradient(circle at 18% 0%, rgba(124, 92, 255, 0.14), transparent 38%),
        radial-gradient(circle at 86% 6%, rgba(59, 130, 246, 0.14), transparent 36%),
        radial-gradient(circle at 50% 100%, rgba(16, 185, 129, 0.05), transparent 45%),
        #070816 !important;
    color: #f1f5f9;
}}

/* Hide noisy default Streamlit header chrome background while keeping sidebar toggle reachable */
header[data-testid="stHeader"] {{
    background: transparent !important;
    height: 2.2rem !important;
}}
#MainMenu, footer {{ visibility: hidden; }}

.main .block-container {{
    padding-top: 0.45rem !important;
    padding-bottom: 1.75rem !important;
    padding-left: 1.35rem !important;
    padding-right: 1.35rem !important;
    max-width: 100% !important;
}}

/* ---- Sidebar Styling ---- */
section[data-testid="stSidebar"] {{
    background: linear-gradient(180deg, #0b0d21 0%, #090b1d 70%, #0e102b 100%) !important;
    border-right: 1px solid #1f2447 !important;
    min-width: 232px !important;
    max-width: 252px !important;
}}
section[data-testid="stSidebar"] > div:first-child {{
    padding-top: 0.75rem !important;
    padding-bottom: 0.75rem !important;
}}

/* Sidebar brand header */
.cx-brand {{
    display: flex;
    align-items: center;
    gap: 11px;
    padding: 6px 6px 14px 4px;
    margin-bottom: 6px;
    border-bottom: 1px solid rgba(124, 92, 255, 0.18);
}}
.cx-brand img {{
    width: 42px;
    height: 42px;
    border-radius: 12px;
    border: 1px solid rgba(139, 92, 246, 0.48);
    box-shadow: 0 0 16px rgba(124, 92, 255, 0.35);
    object-fit: cover;
}}
.cx-brand-title {{
    font-size: 1.02rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.15;
    letter-spacing: -0.01em;
}}
.cx-brand-sub {{
    font-size: 0.72rem;
    color: #94a3b8;
    margin-top: 2px;
}}

/* Sidebar nav buttons */
section[data-testid="stSidebar"] .stButton > button {{
    width: 100% !important;
    justify-content: flex-start !important;
    text-align: left !important;
    border-radius: 10px !important;
    padding: 0.52rem 0.85rem !important;
    font-size: 0.90rem !important;
    font-weight: 500 !important;
    border: 1px solid transparent !important;
    background: transparent !important;
    color: #cbd5e1 !important;
    transition: all 0.18s ease !important;
    margin-bottom: 1px !important;
    min-height: 2.35rem !important;
}}
section[data-testid="stSidebar"] .stButton > button:hover {{
    background: rgba(124, 92, 255, 0.12) !important;
    border-color: rgba(124, 92, 255, 0.30) !important;
    color: #ffffff !important;
}}
section[data-testid="stSidebar"] .stButton > button[kind="primary"] {{
    background: linear-gradient(90deg, #6d4aff 0%, #8b5cf6 100%) !important;
    border: 1px solid rgba(196, 181, 253, 0.45) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    box-shadow: 0 4px 18px rgba(124, 92, 255, 0.42) !important;
}}

/* Sidebar promo card */
.cx-promo {{
    margin-top: 14px;
    padding: 16px 14px;
    border-radius: 14px;
    background:
        radial-gradient(circle at 20% 0%, rgba(124, 92, 255, 0.32), transparent 62%),
        linear-gradient(145deg, #131942 0%, #1d1446 100%);
    border: 1px solid rgba(139, 92, 246, 0.42);
    box-shadow: 0 8px 24px rgba(15, 10, 50, 0.65), inset 0 0 24px rgba(99, 102, 241, 0.10);
}}
.cx-promo img {{
    width: 58px;
    height: 58px;
    border-radius: 12px;
    display: block;
    margin: 0 auto 10px auto;
    border: 1px solid rgba(96, 165, 250, 0.45);
    box-shadow: 0 0 20px rgba(59, 130, 246, 0.38);
}}
.cx-promo-title {{
    font-size: 0.90rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.25;
    margin-bottom: 5px;
}}
.cx-promo-text {{
    font-size: 0.74rem;
    color: #cbd5e1;
    line-height: 1.4;
}}

/* ---- Hero Header Banner ---- */
.cx-hero {{
    background-image: {hero_bg};
    background-size: cover;
    background-position: right 44%;
    background-repeat: no-repeat;
    border-radius: 16px;
    border: 1px solid rgba(124, 92, 255, 0.22);
    padding: 18px 24px;
    margin-bottom: 12px;
    min-height: 92px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    position: relative;
    overflow: hidden;
}}
.cx-hero-title {{
    font-size: 1.82rem;
    font-weight: 800;
    color: #ffffff;
    letter-spacing: -0.025em;
    line-height: 1.12;
    margin: 0;
    text-shadow: 0 2px 14px rgba(7, 8, 22, 0.85);
}}
.cx-hero-sub {{
    font-size: 0.88rem;
    color: #cbd5e1;
    margin: 6px 0 0 0;
    text-shadow: 0 1px 10px rgba(7, 8, 22, 0.9);
}}

/* Top-right controls inside hero row */
.st-key-top_bell_wrap button,
.st-key-top_profile_wrap button {{
    background: rgba(15, 19, 41, 0.78) !important;
    border: 1px solid rgba(148, 163, 184, 0.28) !important;
    border-radius: 12px !important;
    color: #f1f5f9 !important;
    backdrop-filter: blur(8px);
    min-height: 2.65rem !important;
}}
.st-key-top_bell_wrap button:hover,
.st-key-top_profile_wrap button:hover {{
    border-color: rgba(139, 92, 246, 0.65) !important;
    background: rgba(30, 27, 75, 0.85) !important;
}}

/* ---- Glass Card Containers ---- */
div[data-testid="stVerticalBlockBorderWrapper"] {{
    background: linear-gradient(160deg, rgba(16, 20, 44, 0.94) 0%, rgba(11, 14, 33, 0.96) 100%) !important;
    border: 1px solid #23294d !important;
    border-radius: 14px !important;
    box-shadow: 0 6px 22px rgba(4, 5, 18, 0.55) !important;
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}}
div[data-testid="stVerticalBlockBorderWrapper"]:hover {{
    border-color: rgba(124, 92, 255, 0.36) !important;
}}

.cx-card-hdr {{
    display: flex;
    align-items: center;
    gap: 8px;
    font-size: 0.98rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 10px;
    letter-spacing: -0.01em;
}}
.cx-card-hdr-icon {{
    width: 24px;
    height: 24px;
    border-radius: 7px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    background: rgba(124, 92, 255, 0.16);
    border: 1px solid rgba(124, 92, 255, 0.32);
    color: #c4b5fd;
    font-size: 0.82rem;
}}

/* ---- Dashed Drag-and-Drop File Uploader ---- */
div[data-testid="stFileUploader"] section {{
    background: rgba(10, 13, 30, 0.65) !important;
    border: 1.5px dashed rgba(148, 163, 184, 0.42) !important;
    border-radius: 12px !important;
    padding: 0.9rem 0.75rem !important;
    transition: border-color 0.2s ease, background 0.2s ease;
}}
div[data-testid="stFileUploader"] section:hover {{
    border-color: #8b5cf6 !important;
    background: rgba(124, 92, 255, 0.08) !important;
}}

/* ---- Neon Primary Action Buttons ---- */
.stButton > button[kind="primary"] {{
    background: linear-gradient(90deg, #6d4aff 0%, #8b5cf6 60%, #7c3aed 100%) !important;
    border: 1px solid rgba(196, 181, 253, 0.45) !important;
    color: #ffffff !important;
    font-weight: 600 !important;
    border-radius: 10px !important;
    box-shadow: 0 4px 16px rgba(124, 92, 255, 0.42) !important;
}}
.stButton > button[kind="primary"]:hover {{
    box-shadow: 0 6px 24px rgba(139, 92, 246, 0.62) !important;
    filter: brightness(1.06);
}}

/* ---- Prediction Result Box ---- */
.cx-verdict {{
    border-radius: 12px;
    padding: 12px 14px;
    margin-bottom: 10px;
}}
.cx-verdict-row {{
    display: flex;
    align-items: center;
    gap: 10px;
}}
.cx-verdict-icon {{
    width: 38px;
    height: 38px;
    border-radius: 10px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.25rem;
    flex-shrink: 0;
}}
.cx-verdict-title {{
    font-size: 1.12rem;
    font-weight: 800;
    line-height: 1.15;
}}
.cx-verdict-conf {{
    font-size: 0.80rem;
    color: #e2e8f0;
    margin-top: 3px;
}}

/* Risk Level 5-segment meter */
.cx-risk-label {{
    font-size: 0.78rem;
    font-weight: 600;
    color: #cbd5e1;
    margin-bottom: 5px;
}}
.cx-risk-bar {{
    display: flex;
    align-items: center;
    gap: 5px;
}}
.cx-risk-seg {{
    flex: 1;
    height: 10px;
    border-radius: 4px;
    background: rgba(148, 163, 184, 0.14);
    border: 1px solid rgba(148, 163, 184, 0.18);
}}
.cx-risk-text {{
    font-size: 0.80rem;
    font-weight: 700;
    margin-left: 8px;
    white-space: nowrap;
}}

/* ---- Model Spec KV List ---- */
.cx-kv {{
    display: grid;
    grid-template-columns: 78px 10px 1fr;
    row-gap: 5px;
    font-size: 0.80rem;
    color: #cbd5e1;
    margin-top: 8px;
}}
.cx-kv-k {{ color: #94a3b8; }}
.cx-kv-v {{ color: #f8fafc; font-weight: 600; }}
.cx-dot-active {{
    display: inline-block;
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: #10b981;
    box-shadow: 0 0 8px #10b981;
    margin-right: 5px;
}}

/* ---- KPI Metric Cards ---- */
.cx-kpi {{
    background: linear-gradient(155deg, rgba(18, 22, 48, 0.95) 0%, rgba(12, 15, 36, 0.98) 100%);
    border: 1px solid #242b52;
    border-radius: 14px;
    padding: 13px 14px;
    display: flex;
    align-items: center;
    gap: 12px;
    height: 100%;
    box-shadow: 0 4px 18px rgba(4, 5, 18, 0.45);
}}
.cx-kpi-icon {{
    width: 44px;
    height: 44px;
    border-radius: 12px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    font-size: 1.25rem;
    flex-shrink: 0;
}}
.cx-kpi-val {{
    font-size: 1.38rem;
    font-weight: 800;
    color: #f8fafc;
    line-height: 1.1;
}}
.cx-kpi-lbl {{
    font-size: 0.74rem;
    color: #94a3b8;
    margin-top: 3px;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
}}
.cx-kpi-delta-up {{ color: #34d399; font-weight: 600; font-size: 0.72rem; }}
.cx-kpi-delta-dn {{ color: #fb7185; font-weight: 600; font-size: 0.72rem; }}

/* ---- Right Models List Item ---- */
.cx-model-item {{
    background: rgba(15, 19, 44, 0.82);
    border: 1px solid #232a52;
    border-radius: 12px;
    padding: 9px 10px;
    margin-bottom: 7px;
    display: flex;
    align-items: center;
    gap: 9px;
}}
.cx-model-item.active {{
    border-color: rgba(124, 92, 255, 0.65);
    background: linear-gradient(120deg, rgba(124, 92, 255, 0.16) 0%, rgba(15, 19, 44, 0.92) 100%);
    box-shadow: 0 0 14px rgba(124, 92, 255, 0.22);
}}
.cx-model-badge {{
    width: 32px;
    height: 32px;
    border-radius: 9px;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    flex-shrink: 0;
    font-weight: 700;
    font-size: 0.78rem;
}}
.cx-model-name {{
    font-size: 0.80rem;
    font-weight: 700;
    color: #f8fafc;
    line-height: 1.2;
}}
.cx-model-stats {{
    font-size: 0.70rem;
    color: #94a3b8;
    margin-top: 2px;
}}
.cx-active-pill {{
    display: inline-block;
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 0.65rem;
    font-weight: 700;
    background: rgba(16, 185, 129, 0.18);
    border: 1px solid rgba(16, 185, 129, 0.45);
    color: #34d399;
    margin-left: 5px;
}}

/* ---- Recent Predictions Table ---- */
.cx-table {{
    width: 100%;
    border-collapse: collapse;
    font-size: 0.82rem;
}}
.cx-table th {{
    text-align: left;
    padding: 7px 10px;
    color: #94a3b8;
    font-weight: 600;
    font-size: 0.74rem;
    border-bottom: 1px solid #232a50;
}}
.cx-table td {{
    padding: 8px 10px;
    color: #e2e8f0;
    border-bottom: 1px solid rgba(36, 42, 80, 0.55);
    vertical-align: middle;
}}
.cx-table tr:last-child td {{ border-bottom: none; }}
.cx-thumb {{
    width: 40px;
    height: 40px;
    border-radius: 8px;
    object-fit: cover;
    border: 1px solid rgba(148, 163, 184, 0.3);
    display: block;
}}
.cx-pill {{
    display: inline-block;
    padding: 3px 10px;
    border-radius: 8px;
    font-size: 0.74rem;
    font-weight: 700;
    white-space: nowrap;
}}

/* ---- Segmented Control / Tabs polish ---- */
div[data-baseweb="button-group"] button[aria-pressed="true"],
div[data-baseweb="button-group"] button[aria-checked="true"] {{
    background: linear-gradient(90deg, #6d4aff 0%, #8b5cf6 100%) !important;
    color: #ffffff !important;
    border-color: rgba(196, 181, 253, 0.5) !important;
}}
</style>
"""
    st.html(css)


def render_sidebar_brand() -> None:
    logo_b64 = load_asset_b64("logo_lungs.png")
    img_html = (
        f'<img src="data:image/png;base64,{logo_b64}" alt="COVID-XRay AI logo" />'
        if logo_b64
        else ""
    )
    st.sidebar.html(
        f"""
<div class="cx-brand">
  {img_html}
  <div>
    <div class="cx-brand-title">COVID-XRay AI</div>
    <div class="cx-brand-sub">Chest X-Ray Analysis</div>
  </div>
</div>
"""
    )


def render_sidebar_promo() -> None:
    nn_b64 = load_asset_b64("neural_net_icon.png")
    img_html = (
        f'<img src="data:image/png;base64,{nn_b64}" alt="Neural network icon" />'
        if nn_b64
        else ""
    )
    st.sidebar.html(
        f"""
<div class="cx-promo">
  {img_html}
  <div class="cx-promo-title">CNN Powered<br/>COVID-19 Detection</div>
  <div class="cx-promo-text">Analyze chest X-rays and detect COVID-19 using Deep Learning.</div>
</div>
"""
    )


def render_card_header(title: str, icon_glyph: str = "◈") -> None:
    safe_title = html.escape(title)
    st.html(
        f'<div class="cx-card-hdr"><span class="cx-card-hdr-icon">{icon_glyph}</span><span>{safe_title}</span></div>'
    )


def render_hero_header(title: str, subtitle: str) -> None:
    safe_title = html.escape(title)
    safe_sub = html.escape(subtitle)
    st.html(
        f"""
<div class="cx-hero">
  <div>
    <div class="cx-hero-title">{safe_title}</div>
    <div class="cx-hero-sub">{safe_sub}</div>
  </div>
</div>
"""
    )


def render_kpi_card(
    icon_glyph: str,
    value: str,
    label: str,
    delta_text: str,
    delta_positive: bool,
    accent_hex: str,
) -> None:
    delta_cls = "cx-kpi-delta-up" if delta_positive else "cx-kpi-delta-dn"
    arrow = "↑" if delta_positive else "↓"
    st.html(
        f"""
<div class="cx-kpi">
  <div class="cx-kpi-icon" style="background:{accent_hex}22;border:1px solid {accent_hex}55;color:{accent_hex};">{icon_glyph}</div>
  <div style="flex:1;min-width:0;">
    <div class="cx-kpi-val">{html.escape(value)}</div>
    <div class="cx-kpi-lbl">
      <span>{html.escape(label)}</span>
      <span class="{delta_cls}">{arrow} {html.escape(delta_text)}</span>
    </div>
  </div>
</div>
"""
    )


def render_prediction_verdict_html(pred: dict[str, Any]) -> None:
    cls = pred["predicted_class"]
    meta = CLASS_DISPLAY_META.get(cls, CLASS_DISPLAY_META["Normal"])
    conf_pct = pred["confidence"] * 100.0
    glyph = "☣" if cls == "Covid" else ("✓" if cls == "Normal" else "⚠")

    segs_html = ""
    for i in range(1, 6):
        if i <= pred["risk_segments"]:
            segs_html += (
                f'<div class="cx-risk-seg" style="background:{pred["risk_color"]};'
                f'border-color:{pred["risk_color"]};box-shadow:0 0 8px {pred["risk_color"]}66;"></div>'
            )
        else:
            segs_html += '<div class="cx-risk-seg"></div>'

    st.html(
        f"""
<div class="cx-verdict" style="background:{meta['bg']};border:1px solid {meta['border']};">
  <div class="cx-verdict-row">
    <div class="cx-verdict-icon" style="background:{meta['color']}28;border:1px solid {meta['color']}66;color:{meta['color']};">{glyph}</div>
    <div>
      <div class="cx-verdict-title" style="color:{meta['color']};">{html.escape(meta['headline'])}</div>
      <div class="cx-verdict-conf">Confidence: <strong>{conf_pct:.1f}%</strong></div>
    </div>
  </div>
</div>
<div class="cx-risk-label">Risk Level</div>
<div class="cx-risk-bar">
  {segs_html}
  <span class="cx-risk-text" style="color:{pred['risk_color']};">{html.escape(pred['risk_label'])}</span>
</div>
"""
    )


def render_model_spec_kv(info: dict[str, Any], active: bool = True) -> None:
    r = info.get("report", {})
    acc = r.get("test_accuracy", 0.0) * 100.0
    in_sz = info.get("input_size", [128, 128])
    status_html = (
        '<span class="cx-dot-active"></span><span style="color:#34d399;">Active</span>'
        if active
        else '<span style="color:#94a3b8;">Standby</span>'
    )
    st.html(
        f"""
<div class="cx-kv">
  <span class="cx-kv-k">Type</span><span>:</span><span class="cx-kv-v">{html.escape(info.get('model_type', 'CNN'))}</span>
  <span class="cx-kv-k">Accuracy</span><span>:</span><span class="cx-kv-v">{acc:.1f}%</span>
  <span class="cx-kv-k">Input Size</span><span>:</span><span class="cx-kv-v">{in_sz[0]} × {in_sz[1]}</span>
  <span class="cx-kv-k">Status</span><span>:</span><span class="cx-kv-v">{status_html}</span>
</div>
"""
    )


def render_model_list_card(name: str, info: dict[str, Any], is_active: bool) -> None:
    r = info.get("report", {})
    acc = r.get("test_accuracy", 0.0) * 100.0
    auc = r.get("macro_roc_auc", 0.0)
    accent = MODEL_ACCENTS.get(name, {"color": "#7c5cff", "short": name[:2].upper()})
    color = accent["color"]
    initials = "".join(w[0] for w in name.replace("+", " ").split()[:2]).upper()
    active_cls = "active" if is_active else ""
    pill = '<span class="cx-active-pill">Active</span>' if is_active else ""
    st.html(
        f"""
<div class="cx-model-item {active_cls}">
  <div class="cx-model-badge" style="background:{color}22;border:1px solid {color}66;color:{color};">{html.escape(initials)}</div>
  <div style="flex:1;min-width:0;">
    <div class="cx-model-name">{html.escape(name)}{pill}</div>
    <div class="cx-model-stats">Acc: {acc:.1f}% &nbsp;|&nbsp; AUC: {auc:.2f}</div>
  </div>
</div>
"""
    )


def render_recent_predictions_table(history: list[dict[str, Any]]) -> None:
    if not history:
        st.caption(
            "No predictions yet. Upload a chest X-ray above or run a sample test scan to see results here."
        )
        return

    rows_html = []
    for idx, item in enumerate(history, start=1):
        meta = CLASS_DISPLAY_META.get(
            item["predicted_class"], CLASS_DISPLAY_META["Normal"]
        )
        thumb_src = f"data:image/jpeg;base64,{item['thumb_b64']}"
        short_model = MODEL_ACCENTS.get(item["model"], {}).get("short", item["model"])
        rows_html.append(
            f"""
<tr>
  <td style="color:#94a3b8;width:28px;">{idx}</td>
  <td style="width:58px;"><img class="cx-thumb" src="{thumb_src}" alt="X-ray thumbnail for {html.escape(item['filename'])}" /></td>
  <td><span class="cx-pill" style="background:{meta['bg']};border:1px solid {meta['border']};color:{meta['color']};">{html.escape(meta['label'])}</span></td>
  <td style="font-weight:700;">{item['confidence']*100:.1f}%</td>
  <td style="color:#cbd5e1;">{html.escape(short_model)}</td>
  <td style="color:#94a3b8;font-size:0.77rem;">{html.escape(item['timestamp'])}</td>
</tr>
"""
        )

    st.html(
        f"""
<table class="cx-table">
  <thead>
    <tr>
      <th>#</th><th>Image</th><th>Result</th><th>Confidence</th><th>Model</th><th>Date &amp; Time</th>
    </tr>
  </thead>
  <tbody>
    {''.join(rows_html)}
  </tbody>
</table>
"""
    )

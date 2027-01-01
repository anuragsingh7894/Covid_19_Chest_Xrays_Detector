"""Interactive Apache ECharts builders styled for the dark neon COVID-XRay AI dashboard."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from model_utils import CLASS_DISPLAY_META, MODEL_ACCENTS

BAR_COLORS = ["#7c5cff", "#3b82f6", "#06b6d4", "#10b981", "#a78bfa", "#f59e0b"]
CLASS_COLORS = {
    "Covid": "#7c5cff",
    "Normal": "#06b6d4",
    "Viral Pneumonia": "#3b82f6",
}


def model_comparison_bar_option(
    comp_df: pd.DataFrame, active_model: str | None = None
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Neon vertical bar chart comparing test accuracy across all notebook models."""
    plot_df = comp_df.copy()
    plot_df["Short"] = plot_df["Model"].map(
        lambda m: MODEL_ACCENTS.get(m, {}).get("short", m[:12])
    )
    plot_df["AccuracyPct"] = (plot_df["Test Accuracy"] * 100.0).round(1)

    bars = []
    for idx, row in plot_df.iterrows():
        color = BAR_COLORS[idx % len(BAR_COLORS)]
        is_active = active_model is not None and row["Model"] == active_model
        bars.append(
            {
                "value": float(row["AccuracyPct"]),
                "itemStyle": {
                    "color": color,
                    "borderRadius": [6, 6, 0, 0],
                    "borderColor": "#ffffff" if is_active else "transparent",
                    "borderWidth": 1.5 if is_active else 0,
                    "shadowBlur": 14 if is_active else 6,
                    "shadowColor": f"{color}99",
                },
            }
        )

    option = {
        "backgroundColor": "transparent",
        "tooltip": {
            "trigger": "axis",
            "axisPointer": {"type": "shadow"},
            "formatter": "{b}: {c}%",
        },
        "grid": {"left": 38, "right": 10, "top": 28, "bottom": 42},
        "xAxis": {
            "type": "category",
            "data": plot_df["Short"].tolist(),
            "axisLabel": {"color": "#cbd5e1", "fontSize": 10, "interval": 0, "rotate": 12},
            "axisLine": {"lineStyle": {"color": "#28305a"}},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 100,
            "axisLabel": {"color": "#94a3b8", "fontSize": 10, "formatter": "{value}%"},
            "splitLine": {"lineStyle": {"color": "rgba(148,163,184,0.12)"}},
        },
        "series": [
            {
                "name": "Test Accuracy",
                "type": "bar",
                "barMaxWidth": 34,
                "label": {
                    "show": True,
                    "position": "top",
                    "color": "#f8fafc",
                    "fontSize": 10,
                    "fontWeight": 700,
                    "formatter": "{c}%",
                },
                "data": bars,
            }
        ],
    }
    return option, plot_df


def confusion_matrix_option(
    cm: list[list[int]], class_names: list[str]
) -> dict[str, Any]:
    """Glowing 3x3 confusion matrix heatmap with diagonal green / off-diagonal crimson."""
    short_names = [CLASS_DISPLAY_META.get(c, {}).get("label", c) for c in class_names]
    short_names = [n.replace("Viral Pneumonia", "Viral Pneu.") for n in short_names]

    data = []
    max_val = max((v for row in cm for v in row), default=1) or 1
    n = len(class_names)
    for r in range(n):
        for c in range(n):
            val = int(cm[r][c])
            is_diag = r == c
            if is_diag:
                ratio = 0.35 + 0.55 * (val / max_val)
                bg = f"rgba(16, 185, 129, {ratio:.2f})"
                border = "rgba(52, 211, 153, 0.55)"
            else:
                ratio = 0.16 + 0.58 * (val / max_val) if val > 0 else 0.10
                bg = f"rgba(244, 63, 94, {ratio:.2f})"
                border = "rgba(251, 113, 133, 0.35)"
            data.append(
                {
                    "value": [c, n - 1 - r, val],
                    "itemStyle": {
                        "color": bg,
                        "borderColor": border,
                        "borderWidth": 1,
                        "borderRadius": 5,
                    },
                }
            )

    return {
        "backgroundColor": "transparent",
        "tooltip": {
            "position": "top",
            "formatter": "Count: {@[2]}",
        },
        "grid": {"left": 68, "right": 10, "top": 12, "bottom": 38},
        "xAxis": {
            "type": "category",
            "name": "Predicted",
            "nameLocation": "middle",
            "nameGap": 24,
            "nameTextStyle": {"color": "#94a3b8", "fontSize": 10},
            "data": short_names,
            "axisLabel": {"color": "#cbd5e1", "fontSize": 9, "interval": 0},
            "splitArea": {"show": False},
            "axisLine": {"lineStyle": {"color": "#28305a"}},
        },
        "yAxis": {
            "type": "category",
            "name": "Actual",
            "nameLocation": "middle",
            "nameGap": 54,
            "nameTextStyle": {"color": "#94a3b8", "fontSize": 10},
            "data": list(reversed(short_names)),
            "axisLabel": {"color": "#cbd5e1", "fontSize": 9},
            "splitArea": {"show": False},
            "axisLine": {"lineStyle": {"color": "#28305a"}},
        },
        "series": [
            {
                "name": "Confusion Matrix",
                "type": "heatmap",
                "data": data,
                "label": {
                    "show": True,
                    "color": "#ffffff",
                    "fontSize": 12,
                    "fontWeight": 700,
                },
            }
        ],
    }


def roc_curve_option(report: dict[str, Any], compact: bool = False) -> dict[str, Any]:
    """Multi-class OvR ROC curves with dashed random baseline and AUC values."""
    roc = report.get("roc_plot", {})
    fprs = roc.get("false_positive_rates", [])
    tprs_map = roc.get("true_positive_rates", {})
    per_class_auc = report.get("per_class_auc", {})
    macro_auc = float(report.get("macro_roc_auc", 0.0))

    series: list[dict[str, Any]] = []
    if fprs and tprs_map:
        for cls_name, tpr_vals in tprs_map.items():
            auc_val = per_class_auc.get(cls_name)
            label = CLASS_DISPLAY_META.get(cls_name, {}).get("label", cls_name)
            if auc_val is not None:
                series_name = f"{label} ({auc_val:.2f})"
            else:
                series_name = label
            color = CLASS_COLORS.get(cls_name, "#7c5cff")
            series.append(
                {
                    "name": series_name,
                    "type": "line",
                    "smooth": True,
                    "showSymbol": False,
                    "lineStyle": {"width": 2.4, "color": color},
                    "itemStyle": {"color": color},
                    "areaStyle": (
                        {"color": "rgba(124, 92, 255, 0.14)"}
                        if cls_name == "Covid"
                        else None
                    ),
                    "data": [[round(float(x), 3), round(float(y), 3)] for x, y in zip(fprs, tpr_vals)],
                }
            )

    # Diagonal chance baseline
    series.append(
        {
            "name": "Random",
            "type": "line",
            "showSymbol": False,
            "silent": True,
            "lineStyle": {"type": "dashed", "width": 1.2, "color": "#64748b"},
            "data": [[0, 0], [1, 1]],
        }
    )

    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "item", "formatter": "{a}: ({c})"},
        "legend": {
            "bottom": 0 if not compact else 2,
            "textStyle": {"color": "#cbd5e1", "fontSize": 9 if compact else 11},
            "itemWidth": 12,
            "itemHeight": 6,
        },
        "title": (
            {
                "text": f"Macro AUC = {macro_auc:.3f}",
                "right": 10,
                "bottom": 28,
                "textStyle": {"color": "#c4b5fd", "fontSize": 10, "fontWeight": 700},
                "backgroundColor": "rgba(124,92,255,0.18)",
                "borderColor": "rgba(124,92,255,0.5)",
                "borderWidth": 1,
                "borderRadius": 5,
                "padding": [4, 7],
            }
            if compact
            else {
                "text": f"Macro OvR ROC-AUC = {macro_auc:.4f}",
                "right": 18,
                "top": 4,
                "textStyle": {"color": "#c4b5fd", "fontSize": 12, "fontWeight": 700},
            }
        ),
        "grid": {"left": 38, "right": 12, "top": 18 if compact else 32, "bottom": 46 if compact else 42},
        "xAxis": {
            "type": "value",
            "min": 0,
            "max": 1,
            "name": "FPR" if compact else "False Positive Rate",
            "nameLocation": "middle",
            "nameGap": 22,
            "nameTextStyle": {"color": "#94a3b8", "fontSize": 10},
            "axisLabel": {"color": "#94a3b8", "fontSize": 9},
            "splitLine": {"lineStyle": {"color": "rgba(148,163,184,0.1)"}},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 1,
            "name": "TPR" if compact else "True Positive Rate",
            "nameTextStyle": {"color": "#94a3b8", "fontSize": 10},
            "axisLabel": {"color": "#94a3b8", "fontSize": 9},
            "splitLine": {"lineStyle": {"color": "rgba(148,163,184,0.1)"}},
        },
        "series": series,
    }


def training_history_option(
    report: dict[str, Any], metric: str = "accuracy"
) -> dict[str, Any]:
    """Training vs Validation Accuracy or Loss curve."""
    hist = report.get("training_history", {})
    train_vals = hist.get(metric, [])
    val_vals = hist.get(f"val_{metric}", [])
    epochs = [f"E{i}" for i in range(1, max(len(train_vals), len(val_vals)) + 1)]
    title = "Accuracy" if metric == "accuracy" else "Loss"

    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis"},
        "legend": {
            "top": 0,
            "textStyle": {"color": "#cbd5e1", "fontSize": 11},
        },
        "grid": {"left": 44, "right": 14, "top": 32, "bottom": 30},
        "xAxis": {
            "type": "category",
            "data": epochs,
            "axisLabel": {"color": "#94a3b8", "fontSize": 10},
            "axisLine": {"lineStyle": {"color": "#28305a"}},
        },
        "yAxis": {
            "type": "value",
            "name": title,
            "nameTextStyle": {"color": "#94a3b8", "fontSize": 10},
            "axisLabel": {"color": "#94a3b8", "fontSize": 10},
            "splitLine": {"lineStyle": {"color": "rgba(148,163,184,0.12)"}},
        },
        "series": [
            {
                "name": f"Training {title}",
                "type": "line",
                "smooth": True,
                "data": [round(float(v), 4) for v in train_vals],
                "lineStyle": {"width": 2.5, "color": "#7c5cff"},
                "itemStyle": {"color": "#7c5cff"},
            },
            {
                "name": f"Validation {title}",
                "type": "line",
                "smooth": True,
                "data": [round(float(v), 4) for v in val_vals],
                "lineStyle": {"width": 2.5, "color": "#06b6d4"},
                "itemStyle": {"color": "#06b6d4"},
            },
        ],
    }


def dataset_donut_option(class_counts: dict[str, int]) -> dict[str, Any]:
    """Glowing thick donut chart showing exact class distribution."""
    data = []
    for cls_name, count in class_counts.items():
        label = CLASS_DISPLAY_META.get(cls_name, {}).get("label", cls_name)
        color = CLASS_COLORS.get(cls_name, "#7c5cff")
        data.append(
            {
                "name": label,
                "value": int(count),
                "itemStyle": {"color": color, "borderColor": "#0d1025", "borderWidth": 2},
            }
        )

    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "item", "formatter": "{b}: {c} ({d}%)"},
        "legend": {
            "orient": "vertical",
            "right": 0,
            "top": "middle",
            "textStyle": {"color": "#e2e8f0", "fontSize": 11},
            "itemWidth": 10,
            "itemHeight": 10,
        },
        "series": [
            {
                "name": "Dataset Classes",
                "type": "pie",
                "radius": ["56%", "84%"],
                "center": ["31%", "50%"],
                "avoidLabelOverlap": True,
                "label": {"show": False},
                "data": data,
            }
        ],
    }


def split_distribution_option(
    split_counts: dict[str, list[int]], class_names: list[str]
) -> dict[str, Any]:
    """Grouped bar chart of Training / Validation / Test counts per class."""
    labels = [CLASS_DISPLAY_META.get(c, {}).get("label", c) for c in class_names]
    palette = ["#7c5cff", "#3b82f6", "#10b981"]
    series = []
    for idx, (split_name, vals) in enumerate(split_counts.items()):
        series.append(
            {
                "name": split_name,
                "type": "bar",
                "data": [int(v) for v in vals],
                "itemStyle": {"color": palette[idx % len(palette)], "borderRadius": [5, 5, 0, 0]},
                "label": {"show": True, "position": "top", "color": "#e2e8f0", "fontSize": 10},
            }
        )
    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0, "textStyle": {"color": "#cbd5e1"}},
        "grid": {"left": 40, "right": 14, "top": 34, "bottom": 32},
        "xAxis": {
            "type": "category",
            "data": labels,
            "axisLabel": {"color": "#cbd5e1"},
            "axisLine": {"lineStyle": {"color": "#28305a"}},
        },
        "yAxis": {
            "type": "value",
            "axisLabel": {"color": "#94a3b8"},
            "splitLine": {"lineStyle": {"color": "rgba(148,163,184,0.12)"}},
        },
        "series": series,
    }


def aspect_ratio_hist_option(eda_df: pd.DataFrame) -> dict[str, Any]:
    """Histogram of original image aspect ratios (width / height)."""
    if eda_df.empty:
        return {}
    counts, edges = np.histogram(eda_df["aspect_ratio"].values, bins=12)
    labels = [f"{edges[i]:.2f}-{edges[i+1]:.2f}" for i in range(len(counts))]
    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis", "formatter": "Ratio {b}: {c} images"},
        "grid": {"left": 38, "right": 12, "top": 20, "bottom": 46},
        "xAxis": {
            "type": "category",
            "data": labels,
            "axisLabel": {"color": "#94a3b8", "fontSize": 9, "rotate": 25},
        },
        "yAxis": {
            "type": "value",
            "axisLabel": {"color": "#94a3b8", "fontSize": 10},
            "splitLine": {"lineStyle": {"color": "rgba(148,163,184,0.12)"}},
        },
        "series": [
            {
                "name": "Images",
                "type": "bar",
                "data": [int(c) for c in counts],
                "itemStyle": {"color": "#3b82f6", "borderRadius": [4, 4, 0, 0]},
            }
        ],
    }


def brightness_summary_option(eda_df: pd.DataFrame) -> dict[str, Any]:
    """Mean grayscale brightness by class with min/max bars."""
    if eda_df.empty:
        return {}
    grouped = eda_df.groupby("class")["brightness"].agg(["min", "mean", "max"]).reset_index()
    labels = [CLASS_DISPLAY_META.get(c, {}).get("label", c) for c in grouped["class"]]
    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis"},
        "legend": {"top": 0, "textStyle": {"color": "#cbd5e1"}},
        "grid": {"left": 44, "right": 12, "top": 32, "bottom": 28},
        "xAxis": {"type": "category", "data": labels, "axisLabel": {"color": "#cbd5e1"}},
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 1,
            "axisLabel": {"color": "#94a3b8"},
            "splitLine": {"lineStyle": {"color": "rgba(148,163,184,0.12)"}},
        },
        "series": [
            {
                "name": "Min",
                "type": "bar",
                "data": grouped["min"].round(3).tolist(),
                "itemStyle": {"color": "#06b6d4", "borderRadius": [4, 4, 0, 0]},
            },
            {
                "name": "Mean",
                "type": "bar",
                "data": grouped["mean"].round(3).tolist(),
                "itemStyle": {"color": "#7c5cff", "borderRadius": [4, 4, 0, 0]},
            },
            {
                "name": "Max",
                "type": "bar",
                "data": grouped["max"].round(3).tolist(),
                "itemStyle": {"color": "#10b981", "borderRadius": [4, 4, 0, 0]},
            },
        ],
    }


def tuner_trials_option(trials_df: pd.DataFrame) -> dict[str, Any]:
    """Keras Tuner RandomSearch validation accuracy across all 15 trials."""
    best_id = trials_df.loc[trials_df["val_accuracy"].idxmax(), "trial_id"]
    bars = []
    for _, row in trials_df.iterrows():
        is_best = row["trial_id"] == best_id
        color = "#10b981" if is_best else "#7c5cff"
        bars.append(
            {
                "value": round(float(row["val_accuracy"]) * 100.0, 2),
                "itemStyle": {
                    "color": color,
                    "borderRadius": [5, 5, 0, 0],
                    "shadowBlur": 12 if is_best else 0,
                    "shadowColor": "rgba(16,185,129,0.65)",
                },
            }
        )
    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis", "formatter": "{b}: {c}% val_acc"},
        "grid": {"left": 44, "right": 14, "top": 24, "bottom": 36},
        "xAxis": {
            "type": "category",
            "data": [f"T{t}" for t in trials_df["trial_id"]],
            "axisLabel": {"color": "#cbd5e1", "fontSize": 10},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 100,
            "axisLabel": {"color": "#94a3b8", "formatter": "{value}%"},
            "splitLine": {"lineStyle": {"color": "rgba(148,163,184,0.12)"}},
        },
        "series": [{"name": "Val Accuracy", "type": "bar", "data": bars}],
    }


def multi_model_metrics_option(comp_df: pd.DataFrame) -> dict[str, Any]:
    """Grouped bar chart comparing Accuracy, Precision, Recall, F1, and AUC."""
    labels = [MODEL_ACCENTS.get(m, {}).get("short", m) for m in comp_df["Model"]]
    metrics = [
        ("Test Accuracy", "#7c5cff"),
        ("Precision", "#3b82f6"),
        ("Recall", "#06b6d4"),
        ("F1-Score", "#10b981"),
        ("Macro AUC", "#a78bfa"),
    ]
    series = [
        {
            "name": col,
            "type": "bar",
            "data": (comp_df[col] * 100.0).round(2).tolist(),
            "itemStyle": {"color": color, "borderRadius": [4, 4, 0, 0]},
        }
        for col, color in metrics
    ]
    return {
        "backgroundColor": "transparent",
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "shadow"}},
        "legend": {"top": 0, "textStyle": {"color": "#cbd5e1", "fontSize": 11}},
        "grid": {"left": 44, "right": 14, "top": 36, "bottom": 36},
        "xAxis": {
            "type": "category",
            "data": labels,
            "axisLabel": {"color": "#cbd5e1", "fontSize": 11},
        },
        "yAxis": {
            "type": "value",
            "min": 0,
            "max": 100,
            "axisLabel": {"color": "#94a3b8", "formatter": "{value}%"},
            "splitLine": {"lineStyle": {"color": "rgba(148,163,184,0.12)"}},
        },
        "series": series,
    }

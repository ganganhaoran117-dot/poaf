from __future__ import annotations

from pathlib import Path
from typing import Callable

import pandas as pd
import plotly.graph_objects as go

from .ui_components import feature_label


def load_global_importance(model_dir: Path) -> pd.DataFrame:
    path = model_dir / "global_feature_importance.csv"
    if not path.exists():
        return pd.DataFrame(columns=["Feature", "Mean_abs_SHAP"])
    df = pd.read_csv(path)
    expected = {"Feature", "Mean_abs_SHAP"}
    if not expected.issubset(df.columns):
        return pd.DataFrame(columns=["Feature", "Mean_abs_SHAP"])
    df = df[["Feature", "Mean_abs_SHAP"]].copy()
    df["Label"] = df["Feature"].map(feature_label)
    return df.sort_values("Mean_abs_SHAP", ascending=False)


def build_global_signal_figure(global_importance: pd.DataFrame) -> go.Figure:
    df = global_importance.copy()
    if df.empty:
        df = pd.DataFrame(
            {
                "Label": ["Model signal unavailable"],
                "Mean_abs_SHAP": [0.0],
            }
        )
    df = df.sort_values("Mean_abs_SHAP", ascending=True)

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["Mean_abs_SHAP"],
            y=df["Label"],
            orientation="h",
            marker=dict(color="#BED2F2", line=dict(color="#9CBCE8", width=1)),
            hovertemplate="%{y}<br>Mean absolute SHAP: %{x:.4f}<extra></extra>",
        )
    )
    fig.update_layout(
        height=390,
        margin=dict(l=20, r=20, t=42, b=42),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title=dict(
            text="Global Feature Contribution<br><sup>Mean absolute SHAP from the frozen final model</sup>",
            x=0.5,
            xanchor="center",
            font=dict(size=14, color="#0F172A"),
        ),
        xaxis=dict(
            title="Mean absolute SHAP value",
            showgrid=True,
            gridcolor="#E2E8F0",
            zeroline=False,
            tickfont=dict(color="#64748B"),
        ),
        yaxis=dict(tickfont=dict(color="#0F172A", size=12)),
        showlegend=False,
    )
    return fig


def compute_local_signal(
    user_inputs: dict[str, float],
    defaults: dict[str, float],
    predict_func: Callable[[dict[str, float]], float],
) -> pd.DataFrame:
    current_risk = predict_func(user_inputs)
    rows = []
    for feature in user_inputs:
        perturbed = dict(user_inputs)
        perturbed[feature] = defaults.get(feature, user_inputs[feature])
        comparator = predict_func(perturbed)
        rows.append(
            {
                "Feature": feature,
                "Label": feature_label(feature),
                "Contribution": current_risk - comparator,
            }
        )
    return pd.DataFrame(rows).sort_values("Contribution", ascending=False)


def build_local_signal_figure(local_signal: pd.DataFrame) -> go.Figure:
    df = local_signal.copy()
    if df.empty:
        df = pd.DataFrame({"Label": ["No local signal"], "Contribution": [0.0]})

    df = df.sort_values("Contribution", ascending=True)
    colors = ["#0EA36A" if value >= 0 else "#2563EB" for value in df["Contribution"]]
    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            x=df["Contribution"] * 100.0,
            y=df["Label"],
            orientation="h",
            marker=dict(color=colors),
            hovertemplate="%{y}<br>Risk change: %{x:.2f} percentage points<extra></extra>",
        )
    )
    fig.add_vline(x=0, line_width=1, line_color="#94A3B8")
    fig.update_layout(
        height=260,
        margin=dict(l=20, r=20, t=10, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(
            title="Risk change vs training-median comparator (percentage points)",
            showgrid=True,
            gridcolor="#E2E8F0",
            tickfont=dict(color="#64748B"),
        ),
        yaxis=dict(tickfont=dict(color="#0F172A", size=11)),
        showlegend=False,
    )
    return fig


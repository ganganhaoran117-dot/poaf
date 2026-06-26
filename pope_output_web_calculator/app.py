from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from utils.prediction import predict_risk
from utils.preprocessing import (
    get_default_inputs,
    get_selected_features,
    load_model_artifacts,
)
from utils.shap_utils import (
    build_global_signal_figure,
    build_local_signal_figure,
    compute_local_signal,
    load_global_importance,
)
from utils.ui_components import (
    FEATURE_CONFIG,
    clinical_interpretation,
    feature_label,
    risk_bar_html,
    risk_category,
)


APP_DIR = Path(__file__).resolve().parent
MODEL_DIR = APP_DIR / "models"
ASSET_DIR = APP_DIR / "assets"


st.set_page_config(
    page_title="POPE Risk Navigator",
    page_icon=":hospital:",
    layout="wide",
    initial_sidebar_state="collapsed",
)


def inject_css() -> None:
    css_path = ASSET_DIR / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def cached_model_artifacts():
    return load_model_artifacts(MODEL_DIR)


@st.cache_data(show_spinner=False)
def cached_global_importance():
    return load_global_importance(MODEL_DIR)


def render_header() -> None:
    st.markdown(
        """
        <section class="pope-hero">
          <div class="pope-eyebrow">CARDIAC SURGERY RECOVERY MODEL</div>
          <h1>POPE Risk Navigator</h1>
          <p>Interpretable machine learning-based prediction for postoperative pericardial effusion after cardiac surgery.</p>
        </section>
        """,
        unsafe_allow_html=True,
    )


def render_input_form(selected_features: list[str], defaults: dict[str, float]) -> dict[str, float]:
    st.markdown('<span class="input-panel-anchor"></span>', unsafe_allow_html=True)
    st.markdown('<div class="panel-inner-pad">', unsafe_allow_html=True)
    st.markdown('<div class="panel-kicker">PATIENT SIGNAL ENTRY</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Echo, operative, renal, and laboratory profile</div>', unsafe_allow_html=True)

    values: dict[str, float] = {}
    with st.form("pope_patient_inputs", clear_on_submit=False):
        numeric_and_binary = selected_features
        cols = st.columns(2, gap="medium")
        for idx, feature in enumerate(numeric_and_binary):
            cfg = FEATURE_CONFIG.get(feature, {"type": "numeric"})
            with cols[idx % 2]:
                label = feature_label(feature)
                help_text = str(cfg.get("help", "Final model input variable."))
                if cfg.get("type") == "binary":
                    default_binary = int(round(defaults.get(feature, 0.0)))
                    option = st.selectbox(
                        label,
                        options=["No", "Yes"],
                        index=1 if default_binary == 1 else 0,
                        key=f"input_{feature}",
                        help=help_text,
                    )
                    values[feature] = 1.0 if option == "Yes" else 0.0
                else:
                    values[feature] = float(
                        st.number_input(
                            label,
                            min_value=float(cfg.get("min", 0.0)),
                            max_value=float(cfg.get("max", 9999.0)),
                            value=float(defaults.get(feature, 0.0)),
                            step=float(cfg.get("step", 1.0)),
                            format=str(cfg.get("format", "%.2f")),
                            key=f"input_{feature}",
                            help=help_text,
                        )
                    )

        submitted = st.form_submit_button("Calculate POPE Risk", type="primary", use_container_width=True)
        if submitted:
            st.session_state["last_submit"] = True

    st.markdown("</div>", unsafe_allow_html=True)
    return values


def render_risk_panel(result: dict, local_signal: pd.DataFrame) -> None:
    risk = float(result["risk"])
    threshold = float(result["threshold"])
    model_name = str(result["model_name"])
    category = risk_category(risk, threshold)
    interpretation, footnote = clinical_interpretation(risk, threshold, model_name)

    st.markdown('<span class="result-panel-anchor"></span>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="panel-inner-pad">
          <div class="risk-top">
            <div>
              <div class="panel-kicker">POSTOPERATIVE PERICARDIAL EFFUSION</div>
              <div class="risk-number">{risk * 100:.2f}<span>%</span></div>
            </div>
            <div class="risk-pill {category["class"]}">{category["name"]}</div>
          </div>
          {risk_bar_html(risk, threshold)}
          <div class="clinical-box">
            <h3>Clinical interpretation</h3>
            <p>{interpretation}</p>
            <div class="clinical-footnote">{footnote}</div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown('<div class="subpanel-title">Local patient signal</div>', unsafe_allow_html=True)
    st.plotly_chart(build_local_signal_figure(local_signal), use_container_width=True, config={"displayModeBar": False})


def render_global_panel(global_importance: pd.DataFrame) -> None:
    st.markdown('<span class="global-panel-anchor"></span>', unsafe_allow_html=True)
    st.markdown('<div class="panel-kicker">MODEL EXPLANATION</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Global model signal</div>', unsafe_allow_html=True)
    st.plotly_chart(build_global_signal_figure(global_importance), use_container_width=True, config={"displayModeBar": False})


def render_model_info(bundle: dict, selected_features: list[str], global_importance: pd.DataFrame) -> None:
    threshold = float(bundle.get("final_threshold", 0.28))
    st.markdown('<span class="info-panel-anchor"></span>', unsafe_allow_html=True)
    st.markdown('<div class="panel-kicker">MODEL CARD</div>', unsafe_allow_html=True)
    st.markdown('<div class="panel-title">Clinical use notes</div>', unsafe_allow_html=True)
    st.markdown(
        f"""
        <div class="model-fact"><strong>Outcome</strong><span>Postoperative pericardial effusion</span></div>
        <div class="model-fact"><strong>Model</strong><span>{bundle.get("best_model_name", "ML model")}</span></div>
        <div class="model-fact"><strong>Threshold</strong><span>{threshold * 100:.1f}%</span></div>
        <div class="model-fact"><strong>Input variables</strong><span>{len(selected_features)}</span></div>
        <div class="model-fact"><strong>Global signal source</strong><span>Mean absolute SHAP</span></div>
        """,
        unsafe_allow_html=True,
    )

    chips = "".join(f'<span class="feature-chip">{feature_label(f)}</span>' for f in selected_features)
    st.markdown(f'<div class="feature-chip-list">{chips}</div>', unsafe_allow_html=True)
    st.markdown(
        """
        <p class="fine-print">
        This web calculator is intended for research and model presentation use only.
        It should not replace clinical judgement, echocardiographic assessment, local protocols,
        or individualized postoperative management. No original patient-level training data are
        displayed by this application.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if not global_importance.empty:
        top_feature = global_importance.iloc[0]
        st.markdown(
            f"""
            <p class="fine-print">
            The strongest global model signal in the exported SHAP table is
            <strong>{feature_label(str(top_feature["Feature"]))}</strong>
            with mean absolute SHAP {float(top_feature["Mean_abs_SHAP"]):.4f}.
            </p>
            """,
            unsafe_allow_html=True,
        )


def main() -> None:
    inject_css()

    try:
        bundle, artifact = cached_model_artifacts()
    except Exception as exc:
        st.error(f"Model files could not be loaded: {exc}")
        st.stop()

    selected_features = get_selected_features(bundle)
    defaults = get_default_inputs(bundle, artifact)
    global_importance = cached_global_importance()

    render_header()
    left_col, right_col = st.columns([0.39, 0.61], gap="large")

    with left_col:
        with st.container(border=True):
            user_inputs = render_input_form(selected_features, defaults)

    def risk_only(inputs: dict[str, float]) -> float:
        return float(predict_risk(inputs, bundle, artifact)["risk"])

    try:
        result = predict_risk(user_inputs, bundle, artifact)
        local_signal = compute_local_signal(user_inputs, defaults, risk_only)
    except Exception as exc:
        st.error(f"Prediction failed: {exc}")
        st.stop()

    with right_col:
        with st.container(border=True):
            render_risk_panel(result, local_signal)

    bottom_left, bottom_right = st.columns([0.64, 0.36], gap="large")
    with bottom_left:
        with st.container(border=True):
            render_global_panel(global_importance)
    with bottom_right:
        with st.container(border=True):
            render_model_info(bundle, selected_features, global_importance)


if __name__ == "__main__":
    main()


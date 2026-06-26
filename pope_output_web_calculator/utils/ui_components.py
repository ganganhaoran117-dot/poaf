from __future__ import annotations

from html import escape


LOW_RISK_CUTOFF = 0.10


FEATURE_CONFIG: dict[str, dict[str, object]] = {
    "cpb_time_min": {
        "label": "Cardiopulmonary bypass time",
        "unit": "min",
        "type": "numeric",
        "min": 0.0,
        "max": 600.0,
        "step": 1.0,
        "format": "%.0f",
        "help": "Total cardiopulmonary bypass time in minutes.",
    },
    "GFR": {
        "label": "GFR",
        "unit": "mL/min/1.73 m^2",
        "type": "numeric",
        "min": 5.0,
        "max": 180.0,
        "step": 1.0,
        "format": "%.1f",
        "help": "Estimated glomerular filtration rate.",
    },
    "surgical_atrial_fibrillation_ablation": {
        "label": "Surgical AF ablation",
        "type": "binary",
        "help": "Whether surgical atrial fibrillation ablation was performed.",
    },
    "aortic_cross_clamp_time_min": {
        "label": "Aortic cross-clamp time",
        "unit": "min",
        "type": "numeric",
        "min": 0.0,
        "max": 400.0,
        "step": 1.0,
        "format": "%.0f",
        "help": "Aortic cross-clamp time in minutes.",
    },
    "valve_replacement": {
        "label": "Valve replacement",
        "type": "binary",
        "help": "Composite valve replacement indicator used by the training workflow.",
    },
    "atrial_fibrillation_or_flutter": {
        "label": "Atrial fibrillation/flutter",
        "type": "binary",
        "help": "History or presence of atrial fibrillation or atrial flutter.",
    },
    "tricuspid_valvuloplasty": {
        "label": "Tricuspid valvuloplasty",
        "type": "binary",
        "help": "Whether tricuspid valvuloplasty was performed.",
    },
    "urea": {
        "label": "Urea",
        "unit": "mmol/L",
        "type": "numeric",
        "min": 0.0,
        "max": 60.0,
        "step": 0.1,
        "format": "%.1f",
        "help": "Preoperative urea measurement.",
    },
    "left_atrial_diameter": {
        "label": "Left atrial diameter",
        "unit": "mm",
        "type": "numeric",
        "min": 10.0,
        "max": 100.0,
        "step": 1.0,
        "format": "%.0f",
        "help": "Left atrial diameter on echocardiography.",
    },
    "intraoperative_allogeneic_transfusion": {
        "label": "Allogeneic transfusion",
        "type": "binary",
        "help": "Intraoperative allogeneic blood product transfusion.",
    },
}


def feature_label(feature: str) -> str:
    cfg = FEATURE_CONFIG.get(feature, {})
    label = str(cfg.get("label", feature.replace("_", " ").title()))
    unit = cfg.get("unit")
    return f"{label} ({unit})" if unit else label


def risk_category(risk: float, threshold: float) -> dict[str, str]:
    if risk >= threshold:
        return {"name": "High risk", "class": "risk-high", "color": "#EF4444"}
    if risk >= LOW_RISK_CUTOFF:
        return {"name": "Moderate risk", "class": "risk-moderate", "color": "#F59E0B"}
    return {"name": "Low risk", "class": "risk-low", "color": "#0EA36A"}


def clinical_interpretation(risk: float, threshold: float, model_name: str) -> tuple[str, str]:
    category = risk_category(risk, threshold)["name"]
    if category == "High risk":
        text = (
            "The predicted risk of postoperative pericardial effusion is high. "
            "Close postoperative monitoring and early preventive management are recommended. "
            "Consider early echocardiographic follow-up and careful assessment of drainage, "
            "inflammatory status, hemodynamics, anticoagulation, and clinical symptoms."
        )
    elif category == "Moderate risk":
        text = (
            "The predicted risk of postoperative pericardial effusion is moderate. "
            "Enhanced observation is recommended, especially during the early postoperative period. "
            "Clinicians should reassess drainage trend, inflammatory status, anticoagulation status, "
            "volume status, and echocardiographic findings according to the local protocol."
        )
    else:
        text = (
            "The predicted risk of postoperative pericardial effusion is low. "
            "Routine postoperative observation and protocol-based follow-up are appropriate. "
            "Continue standard monitoring for symptoms, drainage trends, inflammatory status, "
            "and hemodynamic stability."
        )
    footnote = f"Model: {escape(model_name)}. High-risk threshold: {threshold * 100:.1f}%."
    return text, footnote


def risk_bar_html(risk: float, threshold: float) -> str:
    risk_pct = max(0.0, min(100.0, risk * 100.0))
    threshold_pct = max(1.0, min(99.0, threshold * 100.0))
    low_pct = LOW_RISK_CUTOFF * 100.0
    moderate_width = max(0.0, threshold_pct - low_pct)
    high_width = max(0.0, 100.0 - threshold_pct)

    return f"""
    <div class="risk-scale-card">
      <div class="risk-scale-labels">
        <span style="left: 5%;">Low</span>
        <span style="left: {max(12.0, (low_pct + threshold_pct) / 2.0 - 5.0):.2f}%;">Moderate</span>
        <span style="left: {min(88.0, (threshold_pct + 100.0) / 2.0 - 3.0):.2f}%;">High</span>
      </div>
      <div class="risk-scale">
        <div class="risk-segment risk-segment-low" style="width: {low_pct:.2f}%;"></div>
        <div class="risk-segment risk-segment-moderate" style="width: {moderate_width:.2f}%;"></div>
        <div class="risk-segment risk-segment-high" style="width: {high_width:.2f}%;"></div>
        <div class="risk-position" style="left: {risk_pct:.2f}%;"></div>
        <div class="threshold-position" style="left: {threshold_pct:.2f}%;"></div>
      </div>
      <div class="risk-ticks">
        <span style="left: 0%;">0</span>
        <span style="left: {low_pct:.2f}%;">10</span>
        <span style="left: {threshold_pct:.2f}%;">{threshold * 100:.0f}</span>
        <span style="left: 50%;">50</span>
        <span style="left: 100%;">100</span>
      </div>
    </div>
    """


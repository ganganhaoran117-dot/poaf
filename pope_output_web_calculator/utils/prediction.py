from __future__ import annotations

from typing import Any

import numpy as np

from .preprocessing import logit, transform_for_model


def _patch_logistic_calibrator(calibrator: Any) -> None:
    if calibrator is not None and calibrator.__class__.__name__ == "LogisticRegression":
        if not hasattr(calibrator, "multi_class"):
            calibrator.multi_class = "auto"


def _model_score(bundle: dict[str, Any], model_frame) -> tuple[np.ndarray, np.ndarray | None]:
    model = bundle.get("base_model") or bundle.get("model") or bundle.get("best_model")
    if model is None:
        raise ValueError("No base model was found in the model bundle.")

    transform_rule = str(bundle.get("calibration_score_transform", "")).lower()
    eps = float(bundle.get("calibration_score_epsilon", 1e-15))

    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(model_frame), dtype=float)
        positive = proba[:, 1] if proba.ndim == 2 and proba.shape[1] > 1 else proba.ravel()
        if "logit_positive_predict_proba" in transform_rule:
            score = logit(positive, eps=eps)
        else:
            score = positive
        return score.reshape(-1, 1), positive

    if hasattr(model, "decision_function"):
        score = np.asarray(model.decision_function(model_frame), dtype=float).reshape(-1, 1)
        return score, None

    prediction = np.asarray(model.predict(model_frame), dtype=float).reshape(-1, 1)
    return prediction, None


def predict_risk(
    user_inputs: dict[str, float],
    bundle: dict[str, Any],
    artifact: dict[str, Any],
) -> dict[str, Any]:
    raw_frame, model_frame = transform_for_model(user_inputs, bundle, artifact)
    score_frame, base_probability = _model_score(bundle, model_frame)

    calibrator = bundle.get("probability_calibrator")
    if calibrator is not None:
        _patch_logistic_calibrator(calibrator)
        calibrated = calibrator.predict_proba(score_frame)[:, 1]
        risk = float(np.clip(calibrated[0], 0.0, 1.0))
    elif base_probability is not None:
        risk = float(np.clip(base_probability[0], 0.0, 1.0))
    else:
        risk = float(np.clip(1.0 / (1.0 + np.exp(-score_frame[0, 0])), 0.0, 1.0))

    return {
        "risk": risk,
        "threshold": float(bundle.get("final_threshold", 0.28)),
        "model_name": str(bundle.get("best_model_name", "Machine learning model")),
        "raw_frame": raw_frame,
        "model_frame": model_frame,
        "calibration_score": float(score_frame[0, 0]),
        "base_probability": None if base_probability is None else float(base_probability[0]),
    }


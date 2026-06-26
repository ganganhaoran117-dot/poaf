from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


BUNDLE_NAME = "final_selected_calibrated_model_bundle.joblib"
ARTIFACT_NAME = "feature_selection_artifact.joblib"


def _patch_sklearn_estimator(estimator: Any) -> None:
    """Patch small sklearn-version compatibility gaps after unpickling."""
    if estimator is None:
        return
    if estimator.__class__.__name__ == "LogisticRegression" and not hasattr(estimator, "multi_class"):
        estimator.multi_class = "auto"


def load_model_artifacts(model_dir: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    bundle_path = model_dir / BUNDLE_NAME
    artifact_path = model_dir / ARTIFACT_NAME

    if not bundle_path.exists():
        raise FileNotFoundError(f"Model bundle is missing: {bundle_path}")
    if not artifact_path.exists():
        raise FileNotFoundError(f"Feature selection artifact is missing: {artifact_path}")

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        bundle = joblib.load(bundle_path)
        artifact = joblib.load(artifact_path)

    _patch_sklearn_estimator(bundle.get("base_model"))
    _patch_sklearn_estimator(bundle.get("probability_calibrator"))
    return bundle, artifact


def get_selected_features(bundle: dict[str, Any]) -> list[str]:
    features = bundle.get("selected_features")
    if not features:
        raise ValueError("The model bundle does not contain selected_features.")
    return list(features)


def get_training_columns(bundle: dict[str, Any]) -> list[str]:
    scaler = bundle.get("scaler")
    if scaler is not None and hasattr(scaler, "feature_names_in_"):
        return [str(x) for x in scaler.feature_names_in_]

    rules = bundle.get("feature_engineering_rules", {})
    columns = rules.get("train_encoded_columns") or bundle.get("training_columns_raw")
    if not columns:
        raise ValueError("Unable to recover training feature columns from the model bundle.")
    return list(columns)


def get_imputation_values(bundle: dict[str, Any], artifact: dict[str, Any]) -> pd.Series:
    columns = get_training_columns(bundle)
    values = artifact.get("train_imputation_values")

    if isinstance(values, pd.Series):
        series = values.copy()
    elif isinstance(values, dict):
        series = pd.Series(values)
    else:
        scaler = bundle.get("scaler")
        if scaler is None or not hasattr(scaler, "mean_"):
            raise ValueError("Training imputation values are unavailable.")
        series = pd.Series(scaler.mean_, index=columns)

    series = series.reindex(columns)
    return series.astype(float).fillna(0.0)


def get_default_inputs(bundle: dict[str, Any], artifact: dict[str, Any]) -> dict[str, float]:
    imputed = get_imputation_values(bundle, artifact)
    defaults: dict[str, float] = {}
    for feature in get_selected_features(bundle):
        defaults[feature] = float(imputed.get(feature, 0.0))
    return defaults


def build_raw_training_frame(
    user_inputs: dict[str, float],
    bundle: dict[str, Any],
    artifact: dict[str, Any],
) -> pd.DataFrame:
    columns = get_training_columns(bundle)
    row = get_imputation_values(bundle, artifact).to_dict()

    for feature in get_selected_features(bundle):
        if feature not in user_inputs:
            raise ValueError(f"Missing required input feature: {feature}")
        row[feature] = float(user_inputs[feature])

    return pd.DataFrame([row], columns=columns).astype(float)


def transform_for_model(
    user_inputs: dict[str, float],
    bundle: dict[str, Any],
    artifact: dict[str, Any],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    raw_df = build_raw_training_frame(user_inputs, bundle, artifact)
    scaler = bundle.get("scaler")
    selected = get_selected_features(bundle)

    if scaler is None:
        model_df = raw_df[selected].copy()
    else:
        training_columns = get_training_columns(bundle)
        scaled_array = scaler.transform(raw_df[training_columns])
        scaled_df = pd.DataFrame(scaled_array, columns=training_columns, index=raw_df.index)
        model_df = scaled_df[selected].copy()

    return raw_df, model_df.astype(float)


def logit(values: np.ndarray, eps: float = 1e-15) -> np.ndarray:
    clipped = np.clip(values.astype(float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


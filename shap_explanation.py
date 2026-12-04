# -*- coding: utf-8 -*-
"""Patient-specific SHAP for the currently recommended scheme, independent of Streamlit.

The explained quantity is the positive-class, pre-calibration output of predict_proba.
AdaBoost uses ExactExplainer with the fixed 50-sample formal development background;
ExtraTrees uses TreeExplainer. Neither correlations nor static reference images are substitutes.
"""
from __future__ import annotations

from functools import lru_cache
import os

import numpy as np
import pandas as pd
import shap

from inference import _layer2_frame


@lru_cache(maxsize=4)
def _formal_background(project_root: str, target: str) -> pd.DataFrame:
    path = os.path.join(project_root, "assets", "shap_background", f"{target}_background.npz")
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Missing formal SHAP background for {target}: {path}")
    with np.load(path, allow_pickle=False) as archive:
        values = np.asarray(archive["feature_values"], dtype=float)
        names = [str(value) for value in archive["feature_names"].tolist()]
    if values.ndim != 2 or values.shape != (50, len(names)) or not np.isfinite(values).all():
        raise ValueError(f"Invalid shape or values in the formal SHAP background for {target}.")
    return pd.DataFrame(values, columns=names)


def _positive_tree_explanation(model, design: pd.DataFrame) -> tuple[np.ndarray, float, str]:
    explainer = shap.TreeExplainer(model)
    raw_values = explainer.shap_values(design)
    if isinstance(raw_values, list):
        values = raw_values[1] if len(raw_values) > 1 else raw_values[0]
    else:
        values = np.asarray(raw_values, dtype=float)
        # SHAP 0.50的sklearn多输出数组为(sample, feature, output)。
        if values.ndim == 3:
            values = values[:, :, 1]
    values = np.asarray(values, dtype=float)
    expected = np.asarray(explainer.expected_value, dtype=float).reshape(-1)
    base = float(expected[1] if expected.size > 1 else expected[0])
    return values[0], base, "TreeExplainer · pre-calibration positive-class output"


def _adaboost_explanation(project_root: str, target: str, bundle: dict,
                          design: pd.DataFrame) -> tuple[np.ndarray, float, str]:
    features = list(bundle["features"])
    background = _formal_background(project_root, target)
    if list(background.columns) != features:
        raise ValueError(f"Formal SHAP background feature order does not match the model for {target}.")
    model = bundle["model"]

    def predict_positive(array) -> np.ndarray:
        frame = pd.DataFrame(array, columns=features)
        return np.asarray(model.predict_proba(frame), dtype=float)[:, 1]

    masker = shap.maskers.Independent(background, max_samples=len(background))
    explanation = shap.ExactExplainer(predict_positive, masker)(design, silent=True)
    values = np.asarray(explanation.values, dtype=float)
    base_values = np.asarray(explanation.base_values, dtype=float).reshape(-1)
    if values.shape != (1, len(features)) or base_values.size != 1:
        raise ValueError(f"Unexpected ExactExplainer output shape for {target}: {values.shape}")
    return values[0], float(base_values[0]), "ExactExplainer · 50 formal development background samples"


def explain_one(assets: dict, raw: dict, project_root: str) -> dict:
    """Explain the Layer 2 model for the scheme actually recommended by Layer 1."""
    from inference import predict_one

    prediction = predict_one(assets, raw)
    recommendation = int(prediction["layer1"]["recommend"])
    target = f"y_bin{recommendation}"
    bundle = assets["layer2"][target]
    design = _layer2_frame([raw], bundle)
    if target == "y_bin1":
        values, base, method = _adaboost_explanation(project_root, target, bundle, design)
    else:
        values, base, method = _positive_tree_explanation(bundle["model"], design)

    raw_output = float(bundle["model"].predict_proba(design)[0, 1])
    additive_output = float(base + np.sum(values))
    error = abs(additive_output - raw_output)
    if not np.isfinite(values).all() or not np.isclose(additive_output, raw_output, atol=1e-8, rtol=1e-7):
        raise RuntimeError(f"SHAP additivity check failed for {target}: error {error:.3e}.")
    return {
        "target": target,
        "recommend": recommendation,
        "algorithm": bundle["algorithm"],
        "method": method,
        "base_value": base,
        "shap_values": values.tolist(),
        "feature_values": design.iloc[0].to_numpy(dtype=float).tolist(),
        "feature_names": list(bundle["features"]),
        "raw_output": raw_output,
        "additive_output": additive_output,
        "additivity_error": float(error),
        "calibrated_probability": prediction["layer2"][target]["proba"],
    }

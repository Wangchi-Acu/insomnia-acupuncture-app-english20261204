# -*- coding: utf-8 -*-
"""三个第二层模型的患者级SHAP正类输出与加性一致性验证。"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from inference import BIN_TARGETS, _layer2_frame, load_assets  # noqa: E402
from shap_explanation import (_adaboost_explanation, _positive_tree_explanation,  # noqa: E402
                              _formal_background, explain_one)


def main():
    assets = load_assets(PROJECT_ROOT)
    raw = pd.read_csv(os.path.join(PROJECT_ROOT, "assets", "example_patients.csv")).iloc[0].to_dict()
    report = {"status": "PASS", "tolerance": 1e-8, "targets": {}}
    for target in BIN_TARGETS:
        bundle = assets["layer2"][target]
        design = _layer2_frame([raw], bundle)
        if target == "y_bin1":
            values, base, method = _adaboost_explanation(PROJECT_ROOT, target, bundle, design)
            background = _formal_background(PROJECT_ROOT, target)
            assert background.shape == (50, 5)
            assert list(background.columns) == list(bundle["features"])
        else:
            values, base, method = _positive_tree_explanation(bundle["model"], design)
        raw_output = float(bundle["model"].predict_proba(design)[0, 1])
        additive = float(base + np.sum(values))
        error = abs(additive - raw_output)
        assert values.shape == (len(bundle["features"]),)
        assert np.isfinite(values).all()
        assert np.isclose(additive, raw_output, atol=1e-8, rtol=1e-7)
        report["targets"][target] = {"method": method, "n_features": len(values),
                                     "base_value": base, "raw_output": raw_output,
                                     "additive_output": additive, "additivity_error": error}

    explanation = explain_one(assets, raw, PROJECT_ROOT)
    recommendation = int(explanation["recommend"])
    assert recommendation == 3 and explanation["target"] == "y_bin3"
    assert explanation["additivity_error"] <= 1e-8
    assert len(explanation["feature_names"]) == len(explanation["shap_values"])
    report["recommended_example"] = {key: explanation[key] for key in
                                     ("recommend", "target", "method", "raw_output", "additivity_error")}
    path = os.path.join(PROJECT_ROOT, "tests", "reports", "shap_validation.json")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("全部通过：AdaBoost与两个ExtraTrees均使用真实患者构造特征，SHAP正类输出满足加性一致性。")


if __name__ == "__main__":
    main()

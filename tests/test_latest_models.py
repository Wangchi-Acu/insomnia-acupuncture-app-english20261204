# -*- coding: utf-8 -*-
"""最新模型适配验证：网页单例/批量输出与模型包直接推理逐项一致。"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

from inference import (BIN_TARGETS, EXPECTED_LAYER2, load_assets, predict_one,  # noqa: E402
                       predict_batch)

TOL = 1e-12


def direct_layer2(raw_rows, bundle):
    builder = bundle["design_builder"]
    frame = pd.DataFrame([{name: raw.get(name, np.nan) for name in builder.raw_vars} for raw in raw_rows])
    design = builder.transform(frame)
    raw_probability = bundle["model"].predict_proba(design)[:, 1]
    return np.asarray(bundle["calibrator"].predict(raw_probability), dtype=float)


def main():
    assets = load_assets(PROJECT_ROOT)
    examples = pd.read_csv(os.path.join(PROJECT_ROOT, "assets", "example_patients.csv"))
    raws = examples.to_dict("records")
    single = [predict_one(assets, raw) for raw in raws]
    batch = predict_batch(assets, examples)
    report = {"status": "PASS", "tolerance": TOL, "n_single": len(single),
              "n_batch": len(batch), "targets": {}, "layer1": {}}

    recommendations = []
    margins = []
    recommended_confidences = []
    recommended_effect_probabilities = []
    for index, result in enumerate(single):
        score = np.asarray(result["layer1"]["score_raw"])
        recommendation = result["layer1"]["classes"][int(np.argmax(score))]
        assert result["layer1"]["recommend"] == recommendation
        recommendations.append(recommendation)
        margins.append(float(np.sort(score)[-1] - np.sort(score)[-2]))
        class_index = result["layer1"]["classes"].index(recommendation)
        recommended_confidences.append(result["layer1"]["proba"][class_index])
        recommended_effect_probabilities.append(result["layer2"][f"y_bin{recommendation}"]["proba"])
        assert int(batch.iloc[index]["layer1_推荐方案"]) == recommendation
        assert np.allclose(batch.iloc[index][[f"layer1_proba_方案{k}" for k in (1, 2, 3)]].to_numpy(float),
                           result["layer1"]["proba"], atol=TOL, rtol=0)
    assert recommendations == [3], f"唯一展示示例应为原示例1的方案3：{recommendations}"
    assert min(margins) >= .05, f"演示数据第一层区分度不足：{margins}"
    assert recommended_confidences[0] >= .42, "示例1的第一层把握度发生异常下降"
    assert recommended_effect_probabilities[0] >= .80, \
        f"示例1的推荐方案显效概率应超过80%：{recommended_effect_probabilities}"
    report["layer1"] = {"recommendations": recommendations, "top_two_score_margins": margins,
                        "recommended_confidences": recommended_confidences,
                        "recommended_effect_probabilities": recommended_effect_probabilities,
                        "rule": "uncalibrated_argmax", "algorithm": "RBF SVM", "n_features": 15}

    for target in BIN_TARGETS:
        algorithm, n_features = EXPECTED_LAYER2[target]
        bundle = assets["layer2"][target]
        assert bundle["algorithm"] == algorithm and len(bundle["features"]) == n_features
        expected = direct_layer2(raws, bundle)
        for index, result in enumerate(single):
            got = result["layer2"][target]
            assert abs(got["proba"] - expected[index]) <= TOL
            assert abs(batch.iloc[index][f"{target}_有效概率"] - expected[index]) <= TOL
            threshold = float(bundle["youden_threshold"])
            assert got["predict_effective"] == bool(expected[index] >= threshold)
            assert got["threshold"] == threshold
        report["targets"][target] = {
            "algorithm": algorithm, "n_features": n_features,
            "calibration": bundle["calibrator"].method,
            "threshold": float(bundle["youden_threshold"]),
            "single_batch_direct_match": True,
            "probabilities": expected.tolist(),
        }

    # 缺列与缺失值也必须由包内DesignBuilder处理，且单例/批量一致。
    incomplete = examples.drop(columns=["AttentionEntropy", "MSE_4", "PermutationEntropy"]).copy()
    incomplete.loc[0, "BISI"] = np.nan
    incomplete_result = predict_batch(assets, incomplete)
    assert np.isfinite(incomplete_result.filter(like="有效概率").to_numpy(float)).all()
    report["missing_input_imputation"] = "PASS（缺列及NaN均由各DesignBuilder处理）"

    report_path = os.path.join(PROJECT_ROOT, "tests", "reports", "latest_model_validation.json")
    os.makedirs(os.path.dirname(report_path), exist_ok=True)
    with open(report_path, "w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print("全部通过：最新模型直接推理、网页单例、网页批量及演示区分度一致。")


if __name__ == "__main__":
    main()

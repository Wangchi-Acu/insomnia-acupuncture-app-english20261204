# -*- coding: utf-8 -*-
"""资产加载与双层推理，不依赖Streamlit，可独立测试。

第一层：RBF SVM＋15特征；推荐取未校准softmax得分argmax，Platt概率仅供把握度参考。
第二层：分别使用各final_model.pkl内的DesignBuilder、模型、ProbabilityCalibrator和
Youden阈值；不再使用旧版手工特征清单推理或旧train_medians.json作为推理依据。
"""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import pandas as pd
import sklearn

import common  # noqa: F401  第一层pickle按模块名引用BroadClassifier
from common import transform, score_matrix

REQUIRED_SKLEARN_MAJOR_MINOR = (1, 7)
BIN_TARGETS = ["y_bin1", "y_bin2", "y_bin3"]
CLS_TARGET = "y_cls"
CAT_COLS = ["OCC", "EDU"]
EXPECTED_LAYER2 = {
    "y_bin1": ("AdaBoost", 5), "y_bin2": ("ExtraTrees", 20), "y_bin3": ("ExtraTrees", 8),
}


def load_assets(project_root: str) -> dict:
    model_dir = os.path.join(project_root, "models")
    required = ["layer1_multiclass.pkl", "layer1_calibrator.pkl",
                *(f"layer2_{target}.pkl" for target in BIN_TARGETS)]
    missing = [name for name in required if not os.path.isfile(os.path.join(model_dir, name))]
    if missing:
        raise FileNotFoundError(f"Missing finalized model files: {missing}. Older models must not be substituted.")
    with open(os.path.join(model_dir, "model_manifest.json"), encoding="utf-8") as handle:
        manifest = json.load(handle)
    assets = {
        "layer1": joblib.load(os.path.join(model_dir, "layer1_multiclass.pkl")),
        "layer1_calibrator": joblib.load(os.path.join(model_dir, "layer1_calibrator.pkl")),
        "layer2": {target: joblib.load(os.path.join(model_dir, f"layer2_{target}.pkl"))
                   for target in BIN_TARGETS},
        "model_manifest": manifest,
        "required_raw_vars": {},
    }
    for target, bundle in assets["layer2"].items():
        assets["required_raw_vars"][target] = list(bundle["design_builder"].raw_vars)
    self_check(assets)
    return assets


def self_check(assets: dict) -> None:
    major, minor = sklearn.__version__.split(".")[:2]
    if (int(major), int(minor)) != REQUIRED_SKLEARN_MAJOR_MINOR:
        raise RuntimeError(f"scikit-learn version mismatch: found {sklearn.__version__}; version 1.7.x is required.")
    layer1 = assets["layer1"]
    if layer1.get("model_name") != "RBF SVM" or len(layer1.get("features", [])) != 15:
        raise RuntimeError("Layer 1 must be an RBF SVM with 15 features.")
    if list(assets["layer1_calibrator"]["features"]) != list(layer1["features"]):
        raise RuntimeError("The Layer 1 calibrator feature list does not match the SVM.")
    if not hasattr(layer1["model"], "predict"):
        raise RuntimeError("The Layer 1 model does not provide a predict interface.")
    for target in BIN_TARGETS:
        bundle = assets["layer2"][target]
        algorithm, n_features = EXPECTED_LAYER2[target]
        if bundle.get("target") != target:
            raise RuntimeError(f"{target} bundle target is {bundle.get('target')}; check the file mapping.")
        if bundle.get("algorithm") != algorithm or len(bundle.get("features", [])) != n_features:
            raise RuntimeError(f"{target} must use {algorithm} with {n_features} features; the loaded bundle differs.")
        for key in ("model", "design_builder", "calibrator", "youden_threshold"):
            if key not in bundle:
                raise RuntimeError(f"{target} model bundle is missing {key}.")
        if list(bundle["design_builder"].features) != list(bundle["features"]):
            raise RuntimeError(f"{target} design builder and model feature orders differ.")
        if not hasattr(bundle["model"], "predict_proba") or not hasattr(bundle["calibrator"], "predict"):
            raise RuntimeError(f"{target} model or calibrator interface is incomplete.")
        model_n = getattr(bundle["model"], "n_features_in_", None)
        if model_n is not None and int(model_n) != n_features:
            raise RuntimeError(f"{target} model requires {model_n} features, but the manifest lists {n_features}.")
        threshold = float(bundle["youden_threshold"])
        if not 0 <= threshold <= 1 or not np.isclose(threshold, float(bundle["calibrator"].threshold)):
            raise RuntimeError(f"{target} threshold is invalid or inconsistent with the calibrator.")


def _layer1_frame(raw_rows: list[dict], features: list[str]) -> pd.DataFrame:
    frame = pd.DataFrame([{feature: raw.get(feature, np.nan) for feature in features} for raw in raw_rows])
    for column in CAT_COLS:
        if column in frame.columns:
            frame[column] = pd.to_numeric(frame[column], errors="coerce").astype("Int64")
    numeric = [column for column in frame.columns if column not in CAT_COLS]
    frame[numeric] = frame[numeric].apply(pd.to_numeric, errors="coerce")
    return frame


def _layer1_predict(frame: pd.DataFrame, bundle: dict, calibrator: dict):
    transformed = transform(frame[list(bundle["features"])], bundle["preprocess"])
    model = bundle["model"]
    raw_score = score_matrix(model, transformed)
    if hasattr(model, "decision_function"):
        decision = np.asarray(model.decision_function(transformed), float)
        if decision.ndim == 1:
            decision = np.c_[-decision, decision]
    else:
        decision = np.log(np.clip(raw_score, 1e-12, 1.0))
    probability = np.zeros_like(raw_score)
    for k, item in enumerate(calibrator["calibrators"]):
        if calibrator["method"] == "sigmoid":
            probability[:, k] = item.predict_proba(decision[:, k].reshape(-1, 1))[:, 1]
        else:
            probability[:, k] = item.predict(decision[:, k])
    probability = np.clip(probability, 1e-12, None)
    probability /= probability.sum(axis=1, keepdims=True)
    return probability, raw_score


def _layer2_frame(raw_rows: list[dict], bundle: dict) -> pd.DataFrame:
    builder = bundle["design_builder"]
    # 缺列先显式补为NaN，再交由模型包内的DesignBuilder按训练中位数填补。
    frame = pd.DataFrame([{name: raw.get(name, np.nan) for name in builder.raw_vars} for raw in raw_rows])
    return builder.transform(frame)


def _layer2_predict(raw_rows: list[dict], bundle: dict) -> np.ndarray:
    design = _layer2_frame(raw_rows, bundle)
    raw_probability = bundle["model"].predict_proba(design)[:, 1]
    return np.asarray(bundle["calibrator"].predict(raw_probability), dtype=float)


def _layer2_info(target: str, bundle: dict, probability: float) -> dict:
    threshold = float(bundle["youden_threshold"])
    return {"proba": float(probability), "threshold": threshold,
            "predict_effective": bool(probability >= threshold),
            "algorithm": bundle["algorithm"], "n_features": len(bundle["features"]),
            "calibration": bundle["calibrator"].method}


def predict_one(assets: dict, raw: dict) -> dict:
    layer1_probability, layer1_score = _layer1_predict(
        _layer1_frame([raw], assets["layer1"]["features"]), assets["layer1"], assets["layer1_calibrator"])
    probability, score = layer1_probability[0], layer1_score[0]
    classes = [int(value) + 1 for value in assets["layer1_calibrator"]["classes"]]
    layer1 = {"classes": classes, "proba": [float(value) for value in probability],
              "score_raw": [float(value) for value in score],
              "recommend": classes[int(np.argmax(score))], "recommend_basis": "uncalibrated_argmax"}
    layer2 = {}
    for target in BIN_TARGETS:
        bundle = assets["layer2"][target]
        value = _layer2_predict([raw], bundle)[0]
        layer2[target] = _layer2_info(target, bundle, value)
    return {"layer1": layer1, "layer2": layer2}


def predict_batch(assets: dict, raw_df: pd.DataFrame) -> pd.DataFrame:
    raws = raw_df.to_dict("records")
    output = pd.DataFrame(index=raw_df.index)
    probability, score = _layer1_predict(
        _layer1_frame(raws, assets["layer1"]["features"]), assets["layer1"], assets["layer1_calibrator"])
    classes = [int(value) + 1 for value in assets["layer1_calibrator"]["classes"]]
    for j, category in enumerate(classes):
        output[f"layer1_proba_方案{category}"] = probability[:, j]
        output[f"layer1_原始得分_方案{category}"] = score[:, j]
    output["layer1_推荐方案"] = [classes[index] for index in np.argmax(score, axis=1)]
    for target in BIN_TARGETS:
        bundle = assets["layer2"][target]
        values = _layer2_predict(raws, bundle)
        output[f"{target}_有效概率"] = values
        output[f"{target}_判定"] = np.where(values >= float(bundle["youden_threshold"]), "有效", "无效")
    return output

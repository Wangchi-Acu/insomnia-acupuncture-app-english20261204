# -*- coding: utf-8 -*-
"""从定稿模型包重建当前升级版模型资产与审计JSON。

仅处理模型资产，不自动改写表单、示例患者或预测夹具。所有输入先加载并验证，
验证通过后才写入，避免缺少任一最新模型时留下半套资产。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import joblib

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import common  # noqa: F401,E402  pickle反序列化依赖
import binary_analysis.calibration  # noqa: F401,E402
import binary_analysis.features  # noqa: F401,E402

BIN_TARGETS = ("y_bin1", "y_bin2", "y_bin3")
EXPECTED = {"y_bin1": ("AdaBoost", 5), "y_bin2": ("ExtraTrees", 20), "y_bin3": ("ExtraTrees", 8)}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dump_json(path: Path, value) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layer1", type=Path, required=True, help="RBF SVM＋15特征模型包")
    parser.add_argument("--layer1-calibrator", type=Path, required=True, help="第一层Platt/OvR校准器")
    for target in BIN_TARGETS:
        parser.add_argument(f"--{target.replace('_', '-')}", type=Path, required=True,
                            help=f"{target}自包含final_model.pkl")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "models",
                        help="模型资产输出目录，默认项目models/")
    args = parser.parse_args()

    paths = {"layer1": args.layer1, "layer1_calibrator": args.layer1_calibrator,
             **{target: getattr(args, target) for target in BIN_TARGETS}}
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"缺少最新模型文件，未写入任何资产：{missing}")

    layer1 = joblib.load(paths["layer1"])
    calibrator = joblib.load(paths["layer1_calibrator"])
    bundles = {target: joblib.load(paths[target]) for target in BIN_TARGETS}

    if layer1.get("model_name") != "RBF SVM" or len(layer1.get("features", [])) != 15:
        raise ValueError("第一层必须为RBF SVM＋15特征。")
    if list(calibrator.get("features", [])) != list(layer1["features"]):
        raise ValueError("第一层校准器与模型特征清单不一致。")
    for target, bundle in bundles.items():
        algorithm, n_features = EXPECTED[target]
        if bundle.get("target") != target:
            raise ValueError(f"{target}文件内目标为{bundle.get('target')}，映射错误。")
        if bundle.get("algorithm") != algorithm or len(bundle.get("features", [])) != n_features:
            raise ValueError(f"{target}必须为{algorithm}＋{n_features}特征。")
        for key in ("model", "design_builder", "calibrator", "youden_threshold"):
            if key not in bundle:
                raise ValueError(f"{target}模型包缺少{key}。")
        if list(bundle["design_builder"].features) != list(bundle["features"]):
            raise ValueError(f"{target}构造器与模型特征顺序不一致。")

    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(layer1, output / "layer1_multiclass.pkl")
    joblib.dump(calibrator, output / "layer1_calibrator.pkl")
    for target, bundle in bundles.items():
        joblib.dump(bundle, output / f"layer2_{target}.pkl")

    feature_lists = {"y_cls": list(layer1["features"]),
                     **{target: list(bundle["features"]) for target, bundle in bundles.items()}}
    medians = {"y_cls": {}, **{
        target: {key: float(value) for key, value in bundle["design_builder"].medians.items()}
        for target, bundle in bundles.items()
    }}
    thresholds = {target: float(bundle["youden_threshold"]) for target, bundle in bundles.items()}
    manifest = {
        "schema_version": "acupuncture-app-model-manifest-v1",
        "layer1": {"target": "y_cls", "algorithm": "RBF SVM", "n_features": 15,
                   "recommendation": "uncalibrated_argmax", "source_file": paths["layer1"].name,
                   "sha256": sha256(paths["layer1"])},
        "layer2": [{
            "target": target, "algorithm": bundle["algorithm"], "n_features": len(bundle["features"]),
            "calibration": bundle["calibrator"].method,
            "threshold": float(bundle["youden_threshold"]),
            "candidate_id": bundle.get("candidate_id"),
            "selection_run_fingerprint": bundle.get("selection_run_fingerprint"),
            "source_file": paths[target].name, "sha256": sha256(paths[target]),
        } for target, bundle in bundles.items()],
    }
    dump_json(output / "feature_lists.json", feature_lists)
    dump_json(output / "train_medians.json", medians)
    dump_json(output / "thresholds.json", thresholds)
    dump_json(output / "model_manifest.json", manifest)

    print(f"模型与审计JSON已写入：{output}")
    print("请按需同步var_meta.csv、example_patients.csv与测试夹具，并运行两个测试脚本。")


if __name__ == "__main__":
    main()

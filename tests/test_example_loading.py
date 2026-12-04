"""演示示例载入回归：59个表单字段、网页提交与CSV直接推理必须一致。"""
from __future__ import annotations

import os
import pandas as pd
from streamlit.testing.v1 import AppTest

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP_PATH = os.path.join(PROJECT_ROOT, "app.py")
EXAMPLE_PATH = os.path.join(PROJECT_ROOT, "assets", "example_patients.csv")


def main():
    examples = pd.read_csv(EXAMPLE_PATH)
    for index, expected in examples.iterrows():
        app = AppTest.from_file(APP_PATH, default_timeout=60).run()
        assert not app.exception, f"初始页面出现运行异常：{app.exception}"
        initial = app.session_state["form_values"]
        startup_differences = [(key, value, initial[key]) for key, value in expected.items()
                               if abs(float(initial[key]) - float(value)) > 1e-9]
        assert not startup_differences, f"示例{index + 1}未在启动时自动预载：{startup_differences}"
        app.selectbox[0].set_value(index)
        app.button[0].click().run()  # 载入示例
        assert not app.exception, f"载入示例后出现运行异常：{app.exception}"
        actual = app.session_state["form_values"]
        differences = [(key, value, actual[key]) for key, value in expected.items()
                       if abs(float(actual[key]) - float(value)) > 1e-9]
        assert not differences, f"示例{index + 1}载入后字段不一致：{differences}"
        app.button[2].click().run()  # 运行双层预测
        assert not app.exception, f"预测或SHAP绘图出现运行异常：{app.exception}"
        result = app.session_state["single_result"]
        recommendation = result["layer1"]["recommend"]
        class_index = result["layer1"]["classes"].index(recommendation)
        confidence = result["layer1"]["proba"][class_index]
        effect = result["layer2"][f"y_bin{recommendation}"]["proba"]
        assert recommendation == 3, f"示例{index + 1}推荐方案偏离正式回归值：{recommendation}"
        assert abs(confidence - 0.424007) < 5e-7, f"示例{index + 1}把握度偏离正式回归值：{confidence:.8%}"
        assert abs(effect - 0.869780) < 5e-7, f"示例{index + 1}显效概率偏离正式回归值：{effect:.8%}"
        explanation = app.session_state["single_shap"]
        assert explanation["recommend"] == recommendation
        assert explanation["target"] == f"y_bin{recommendation}"
        assert explanation["additivity_error"] <= 1e-8
        print(f"示例{index + 1}通过：方案{recommendation}，把握度{confidence:.4%}，显效概率{effect:.4%}，"
              f"SHAP加性误差{explanation['additivity_error']:.2e}")
    print("全部通过：示例1的59个字段、网页表单、CSV直接推理与患者级SHAP一致。")


if __name__ == "__main__":
    main()

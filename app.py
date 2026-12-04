# -*- coding: utf-8 -*-
"""Two-layer insomnia acupuncture recommendation: desktop research workbench.

Run locally with: streamlit run app.py
The interface is independent of model inference; see README and inference.py.
"""
from __future__ import annotations

import os
import sys

import pandas as pd
import streamlit as st
import yaml

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJECT_ROOT)

from inference import load_assets, predict_one, predict_batch  # noqa: E402
from shap_explanation import explain_one  # noqa: E402
from ui import (inject_styles, render_header, probability_bars, result_banner,  # noqa: E402
                metric_panel, render_model_manifest, panel_heading, render_shap_force,
                render_acupoint_image, render_acupoint_details, render_empty_result)

with open(os.path.join(PROJECT_ROOT, "config.yaml"), encoding="utf-8") as handle:
    CFG = yaml.safe_load(handle)

st.set_page_config(page_title=CFG["app"]["title"], page_icon="assets/brand_mark.svg", layout="wide")
inject_styles()


@st.cache_resource(show_spinner="Loading and validating model assets…")
def get_assets():
    return load_assets(PROJECT_ROOT)


@st.cache_data
def get_var_meta():
    return pd.read_csv(os.path.join(PROJECT_ROOT, CFG["assets_dir"], "var_meta.csv"))


@st.cache_data
def get_example_patients():
    # Keep only anonymized Example 1 in the interface, even if more rows are added later.
    return pd.read_csv(os.path.join(PROJECT_ROOT, CFG["assets_dir"], "example_patients.csv")).iloc[:1].copy()


try:
    ASSETS = get_assets()
except Exception as exc:
    st.error(f"Failed to load model assets: {exc}")
    st.info("Check that all model files and serialization modules are deployed and that dependency versions match requirements.txt.")
    st.stop()

SCHEMES = CFG["schemes"]
render_header(CFG["app"]["title"], CFG["app"]["version"])

mode_col, status_col, manifest_col = st.columns([1.05, 1.75, .55], gap="small")
with mode_col:
    mode = st.radio("Inference mode", ["Single patient", "Batch CSV"], index=0, horizontal=True,
                    label_visibility="collapsed")
with status_col:
    st.markdown("""<div class="workbar"><div><strong>● Model checks passed</strong>
      <span>RBF SVM + three independent binary classifiers</span><span>Research use only · Not a diagnostic device</span></div></div>""",
                unsafe_allow_html=True)
with manifest_col:
    with st.popover("Model manifest", width="stretch"):
        render_model_manifest(ASSETS.get("model_manifest", {}))


def _clear_single_result() -> None:
    st.session_state.pop("single_result", None)
    st.session_state.pop("single_shap", None)
    st.session_state.pop("single_shap_error", None)


def english_batch_output(output: pd.DataFrame) -> pd.DataFrame:
    """Translate only the presentation/download schema, leaving inference untouched."""
    renamed = output.copy()
    columns = {}
    for column in renamed.columns:
        name = column
        for category in (1, 2, 3):
            name = name.replace(f"layer1_proba_方案{category}", f"layer1_probability_scheme_{category}")
            name = name.replace(f"layer1_原始得分_方案{category}", f"layer1_raw_score_scheme_{category}")
        name = name.replace("layer1_推荐方案", "layer1_recommended_scheme")
        for target in ("y_bin1", "y_bin2", "y_bin3"):
            name = name.replace(f"{target}_有效概率", f"{target}_response_probability")
            name = name.replace(f"{target}_判定", f"{target}_response_call")
        columns[column] = name
    renamed = renamed.rename(columns=columns)
    for target in ("y_bin1", "y_bin2", "y_bin3"):
        column = f"{target}_response_call"
        if column in renamed:
            renamed[column] = renamed[column].map({"有效": "Effective", "无效": "Not effective"}).fillna(renamed[column])
    return renamed


def render_result(result: dict) -> None:
    """Synchronize recommendation, probabilities, patient SHAP, and acupoint locations."""
    l1, l2 = result["layer1"], result["layer2"]
    rec = int(l1["recommend"])
    scheme = SCHEMES.get(str(rec), str(rec))
    result_banner(scheme, rec, CFG.get("electroacupuncture_protocol"))

    rec_target = f"y_bin{rec}"
    info = l2[rec_target]
    confidence = float(l1["proba"][l1["classes"].index(rec)])
    col_conf, col_effect = st.columns(2, gap="small")
    with col_conf:
        metric_panel("Scheme confidence · Layer 1 calibrated probability", f"{confidence:.1%}",
                     "Confidence reference for the recommended scheme", confidence)
    with col_effect:
        verdict = "Predicted response" if info["predict_effective"] else "Below response threshold"
        subtitle = f"{verdict} · Threshold {info['threshold']:.3f} · Calibration: {info.get('calibration', 'see model bundle')}"
        metric_panel("Recommended scheme · Calibrated response probability", f"{info['proba']:.1%}", subtitle,
                     info["proba"], "threshold-ok" if info["predict_effective"] else "threshold-no")

    shap_col, acupoint_col = st.columns([1.5, 1], gap="medium")
    with shap_col:
        st.markdown("""<div class="section-title"><span>Patient-level SHAP force plot</span>
          <small><span class="legend-pos">Coral: raises</span> · <span class="legend-neg">Teal: lowers</span></small></div>""",
                    unsafe_allow_html=True)
        explanation = st.session_state.get("single_shap")
        if explanation and explanation.get("recommend") == rec:
            render_shap_force(explanation)
            st.markdown(f"""<div class="shap-caption">{rec_target} · {info.get('algorithm', 'Layer 2 model')} · {explanation['method']}.<br>
              Explains the pre-calibration output ({explanation['raw_output']:.4f}), not the calibrated response probability above. Labels are shown when space permits; bars retain all features. Additivity error: {explanation['additivity_error']:.1e}.</div>""",
                        unsafe_allow_html=True)
        else:
            error = st.session_state.get("single_shap_error")
            st.warning(f"SHAP could not be generated: {error}" if error else "No SHAP explanation is available for this prediction. Please submit again.")
    with acupoint_col:
        st.markdown('<div class="section-title"><span>Acupoint Localization</span><small>Static anatomical diagram · Bilateral markers</small></div>',
                    unsafe_allow_html=True)
        image_rel = CFG.get("acupoint_images", {}).get(str(rec))
        image_path = os.path.join(PROJECT_ROOT, image_rel) if image_rel else None
        if image_path and os.path.exists(image_path):
            render_acupoint_image(image_path, scheme)
            st.markdown('<div class="shap-caption">Diagram synchronized with the recommended scheme.</div>',
                        unsafe_allow_html=True)
        else:
            st.info("Acupoint diagram not found. Check the configured assets path.")
        render_acupoint_details(CFG.get("acupoint_details", {}).get(str(rec), []))

    with st.expander("Technical details & probabilities for all schemes", expanded=False):
        names = [SCHEMES.get(str(c), str(c)) for c in l1["classes"]]
        probability_bars(l1["classes"], names, l1["proba"], "Calibrated probabilities (confidence reference)")
        probability_bars(l1["classes"], names, l1["score_raw"], "Uncalibrated softmax scores (recommendation basis)")
        st.dataframe(pd.DataFrame({"Scheme": names, "Calibrated probability": l1["proba"], "Uncalibrated score": l1["score_raw"]}),
                     hide_index=True, width="stretch")
        st.json({"Recommendation rule": "Argmax of uncalibrated softmax scores", "Layer 2 target": rec_target,
                 "Layer 2 algorithm": info.get("algorithm", "See model bundle"),
                 "Layer 2 feature count": info.get("n_features", "See model bundle"),
                 "Layer 2 calibration": info.get("calibration", "See model bundle"), "Decision threshold": info["threshold"]})


if mode == "Single patient":
    meta = get_var_meta()
    examples = get_example_patients()
    defaults = {r["name"]: (int(r["default"]) if bool(r["is_int"]) else float(r["default"]))
                for _, r in meta.iterrows()}

    def example_form_values(index: int = 0) -> dict:
        """Preserve the original highest-confidence anonymous example as the startup case."""
        example = examples.iloc[index]
        values = defaults.copy()
        for key in values:
            if key in example.index and pd.notna(example[key]):
                # Categorical select boxes require Python ints matching the options.
                values[key] = type(defaults[key])(example[key])
        return values

    if "form_values" not in st.session_state:
        initial_values = example_form_values(0)
        st.session_state["form_values"] = initial_values.copy()
        for key, value in initial_values.items():
            st.session_state[f"in_{key}"] = value

    def load_example() -> None:
        index = int(st.session_state.get("example_index", 0))
        values = example_form_values(index)
        st.session_state["form_values"] = values
        for key, value in values.items():
            st.session_state[f"in_{key}"] = value
        _clear_single_result()

    def reset_form() -> None:
        st.session_state["form_values"] = defaults.copy()
        for key, value in defaults.items():
            st.session_state[f"in_{key}"] = value
        _clear_single_result()

    left, right = st.columns([.78, 1.5], gap="medium")
    with left:
        with st.container(height=570, border=True):
            panel_heading("01 · INPUT", "Patient Data Entry", "Anonymized research input")
            action_a, action_b, action_c = st.columns([1.35, .85, .85], gap="small")
            with action_a:
                st.selectbox("Example", range(len(examples)),
                             format_func=lambda i: f"Example {i + 1}", key="example_index")
            with action_b:
                st.button("Load example", on_click=load_example, width="stretch")
            with action_c:
                st.button("Reset", on_click=reset_form, width="stretch")
            st.markdown(
                '<div class="example-note">Example 1 is preloaded on startup · original highest-confidence anonymized case.</div>',
                unsafe_allow_html=True,
            )

            with st.form("patient_form", clear_on_submit=False):
                submitted = st.form_submit_button("Run prediction & patient SHAP", type="primary", width="stretch")
                groups = meta["group"].unique().tolist()
                short_names = {
                    "PSQI Component Scores (PA–PG)": "PSQI",
                    "Clinical Scales & Disease Duration": "Scales",
                    "Chief Complaint Items (SF)": "Complaints",
                    "Demographics": "Demo",
                    "Accompanying Symptom Items (SS)": "Symptoms",
                    "Comorbidity History Items (DI)": "Comorbid.",
                    "HRV & Entropy Measures": "HRV",
                }
                tabs = st.tabs([short_names.get(group, group) for group in groups])
                for tab, group in zip(tabs, groups):
                    with tab:
                        st.caption(group)
                        subset = meta[meta["group"] == group]
                        grid = st.columns(3, gap="small")
                        for i, (_, row) in enumerate(subset.iterrows()):
                            with grid[i % 3]:
                                name = row["name"]
                                current = st.session_state["form_values"].get(name, row["default"])
                                widget_key = f"in_{name}"
                                if bool(row["is_cat"]):
                                    options = [int(x) for x in str(row["options"]).split("|")]
                                    try:
                                        index = options.index(int(current))
                                    except (ValueError, TypeError):
                                        index = 0
                                    labels = {}
                                    option_labels = row.get("option_labels")
                                    if isinstance(option_labels, str) and option_labels.strip():
                                        for part in option_labels.split("|"):
                                            if "=" in part:
                                                key, label = part.split("=", 1)
                                                labels[int(key.strip())] = label.strip()
                                    default_kwargs = {} if widget_key in st.session_state else {"index": index}
                                    value = st.selectbox(row["label"], options,
                                        format_func=(lambda mapping: lambda x: f"{x}={mapping[x]}" if x in mapping else str(x))(labels),
                                        key=widget_key, **default_kwargs)
                                    st.session_state["form_values"][name] = int(value)
                                elif bool(row["is_int"]):
                                    default_kwargs = ({} if widget_key in st.session_state else
                                                      {"value": int(round(float(current)))})
                                    value = st.number_input(row["label"], step=1,
                                        min_value=int(row["min"]), max_value=int(row["max"]), key=widget_key,
                                        **default_kwargs)
                                    st.session_state["form_values"][name] = int(value)
                                else:
                                    default_kwargs = {} if widget_key in st.session_state else {"value": float(current)}
                                    value = st.number_input(row["label"], step=.01,
                                        min_value=float(row["min"]), max_value=float(row["max"]),
                                        format="%.4f", key=widget_key, **default_kwargs)
                                    st.session_state["form_values"][name] = float(value)

            if submitted:
                _clear_single_result()
                try:
                    with st.spinner("Running two-layer inference…"):
                        st.session_state["single_result"] = predict_one(
                            ASSETS, dict(st.session_state["form_values"]))
                    try:
                        with st.spinner("Computing patient-specific SHAP contributions…"):
                            st.session_state["single_shap"] = explain_one(
                                ASSETS, dict(st.session_state["form_values"]), PROJECT_ROOT)
                    except Exception as shap_exc:
                        st.session_state["single_shap_error"] = str(shap_exc)
                except Exception as exc:
                    _clear_single_result()
                    st.error(f"Prediction could not be completed: {exc}")
                    st.info("Check the entered values and required raw variables. If the problem persists, verify the model bundles and dependency versions.")

    with right:
        with st.container(height=570, border=True):
            panel_heading("02 · RESULT", "Prediction Results", "Scheme · Probability · SHAP · Acupoints")
            if "single_result" in st.session_state:
                render_result(st.session_state["single_result"])
            else:
                render_empty_result()

else:
    examples = get_example_patients()
    left, right = st.columns([.78, 1.5], gap="medium")
    with left:
        with st.container(height=570, border=True):
            panel_heading("01 · BATCH INPUT", "Batch Patient Prediction", "CSV · UTF-8 or GBK")
            st.download_button("Download input template (Example 1 only)", examples.to_csv(index=False).encode("utf-8-sig"),
                               file_name="insomnia_acupuncture_input_template.csv", mime="text/csv", width="stretch")
            upload = st.file_uploader("Select a CSV file", type=["csv"], accept_multiple_files=False)
            st.caption("One patient per row with raw variable names as columns. Missing columns and values follow each model bundle’s saved rules.")
            if upload is None:
                st.session_state.pop("batch_upload_token", None)
                st.session_state.pop("batch_output", None)
                st.session_state.pop("batch_download", None)
            else:
                upload_token = getattr(upload, "id", None) or f"{upload.name}:{upload.size}"
                if st.session_state.get("batch_upload_token") != upload_token:
                    st.session_state.pop("batch_output", None)
                    st.session_state.pop("batch_download", None)
                    st.session_state["batch_upload_token"] = upload_token
                try:
                    try:
                        raw_df = pd.read_csv(upload)
                    except UnicodeDecodeError:
                        upload.seek(0)
                        raw_df = pd.read_csv(upload, encoding="gbk")
                    if raw_df.empty:
                        st.warning("The file contains no patient records. Upload at least one row.")
                    else:
                        st.success(f"Loaded {len(raw_df)} rows and {len(raw_df.columns)} columns.")
                        required = set().union(*(set(v) for v in ASSETS.get("required_raw_vars", {}).values())) \
                            if ASSETS.get("required_raw_vars") else set()
                        missing = sorted(required.difference(raw_df.columns)) if required else []
                        if missing:
                            st.warning(f"{len(missing)} required raw variables are missing and will use model-bundle medians: {', '.join(missing)}")
                        if st.button("Run batch two-layer prediction", type="primary", width="stretch"):
                            try:
                                with st.spinner(f"Predicting {len(raw_df)} patients…"):
                                    output = english_batch_output(predict_batch(ASSETS, raw_df))
                                st.session_state["batch_output"] = output
                                st.session_state["batch_download"] = pd.concat(
                                    [raw_df.reset_index(drop=True), output.reset_index(drop=True)], axis=1)
                            except Exception as exc:
                                st.session_state.pop("batch_output", None)
                                st.error(f"Batch prediction failed: {exc}")
                except Exception as exc:
                    st.error(f"Failed to read CSV: {exc}")
                    st.info("Use a UTF-8 or GBK CSV with variable names in the first row and no merged cells.")

    with right:
        with st.container(height=570, border=True):
            panel_heading("02 · BATCH RESULT", "Batch Prediction Results", "Full output available for download")
            if "batch_output" in st.session_state:
                output = st.session_state["batch_output"]
                st.dataframe(output, width="stretch", hide_index=True, height=390)
                st.download_button("Download complete predictions",
                                   st.session_state["batch_download"].to_csv(index=False).encode("utf-8-sig"),
                                   file_name="insomnia_acupuncture_predictions.csv", mime="text/csv", width="stretch")
                st.caption("The download includes the original uploaded columns and all model outputs.")
            else:
                render_empty_result(batch=True)

st.markdown("<div class='footer-note'><strong>ACUPUNCTURE × PREDICTIVE ANALYTICS</strong> · Two-Layer Research Workbench</div>",
            unsafe_allow_html=True)
st.warning(CFG["app"]["disclaimer"])

# Two-Layer Intelligent Acupuncture Recommendation for Insomnia

An English-language Streamlit desktop research workbench for SCI figure preparation and reproducible model demonstration. The interface combines meridian and acupoint imagery, AI graphics, and ECG elements. Anonymous patient data are entered on the left; the recommended scheme, confidence, calibrated response probability, patient-specific SHAP force plot, and acupoint diagram are shown on the right.

> **Research disclaimer:** This system is for research use only and does not provide clinical diagnoses or treatment recommendations. Predicted probabilities support risk stratification and confidence assessment rather than absolute risk estimation. Acupoint diagrams are for reference only; point selection and needling must be performed by a licensed acupuncturist.

## Current Version

`v2.4-english-sci-static-diagrams-20261204`

- Independent English project; the Chinese application and previous deployment ZIPs are not overwritten.
- Desktop-first full-width header and two-column workspace. The two main panels use translucent frosted surfaces, while nested SHAP, metric, and acupoint rows retain natural heights to prevent overlap. The background-overlay opacity is reduced by 30% relative to the deployment revision.
- All **59 raw variables**, group names, field labels, and categorical options are in English. Raw variable names, encodings, defaults, and valid ranges are unchanged.
- Only **Example 1** is available. The original highest-confidence anonymized case is preloaded on startup as well as through **Load example**; loading or resetting clears the previous prediction and SHAP state.
- Result order: **recommended scheme → electroacupuncture protocol → Layer 1 confidence → calibrated response probability → patient SHAP → acupoint localization → collapsible technical details**.
- The protocol strip states **30 min**, **2 Hz**, and **intensity adjusted to patient tolerance**. These are display parameters, not model outputs.
- Standardized surface-anatomical descriptions are provided for every displayed acupoint. Cun denotes proportional bone-cun; Scheme 2 presents bilateral Back-Shu points on a posterior anatomical view.
- The three user-supplied anatomical figures replace the previous scheme diagrams. They are bundled as static, web-optimized PNGs with their complete compositions and original aspect ratios preserved; all former GIF files and interface motion effects are removed.
- Batch table and CSV download use English output columns and `Effective` / `Not effective` classifications.

## Models and Inference

### Layer 1: Scheme Recommendation

- RBF SVM with 15 raw features.
- Uses the bundled `preprocess` object through `transform(...)` and `score_matrix(...)`.
- **The recommended class is the argmax of uncalibrated softmax scores.**
- Platt/OvR calibrated probabilities are shown only as scheme-confidence references and do not rank schemes.

### Layer 2: Response Probability for the Recommended Scheme

| Target | Algorithm | Engineered features | Calibration | Youden threshold |
|---|---:|---:|---|---:|
| `y_bin1` | AdaBoost | 5 | identity | 0.6296316824 |
| `y_bin2` | ExtraTrees | 20 | identity | 0.6333333333 |
| `y_bin3` | ExtraTrees | 8 | sigmoid | 0.7701449648 |

Inference strictly uses each finalized `final_model.pkl` bundle:

1. `design_builder.transform()` for raw-variable imputation and feature construction;
2. `model.predict_proba()` for the pre-calibration binary probability;
3. `calibrator.predict()` for bundle-specific calibration;
4. `youden_threshold` for response classification.

The three binary models are independently calibrated; their probabilities must not be compared directly across schemes. The single-patient result highlights only the Layer 2 model corresponding to the Layer 1 recommendation.

## Patient-Specific SHAP

After each single-patient submission, `shap_explanation.py` repeats the real inference and feature-construction pipeline. A static reference image is never substituted for the computed explanation.

- `y_bin2` and `y_bin3`: `TreeExplainer` explains the ExtraTrees positive-class, pre-calibration output.
- `y_bin1`: AdaBoost uses `ExactExplainer` with the **50×5** formal development background in `assets/shap_background/y_bin1_background.npz`, in the model’s feature order.
- Only the Layer 2 model associated with the recommended scheme is explained. Coral raises the output; teal lowers it.
- Feature names and values come from the current patient’s engineered features. Bars retain all features; labels are hidden only when they cannot fit completely.
- Every calculation checks `base value + sum(SHAP values) = pre-calibration model output`, with tolerance `1e-8`. The measured additivity error is displayed.
- **The SHAP raw output is not the calibrated response probability shown above it.**
- If SHAP fails, the prediction remains visible and the SHAP area reports the error. The app does not fall back to a static or fabricated explanation.
- Batch mode performs real batch inference but does not compute row-level SHAP.

## Demonstration Data

`assets/example_patients.csv` contains **1 row × 59 columns**, retaining the original anonymized Example 1 without reconstructing a patient record.

| Demonstration | Recommended scheme | Layer 1 confidence | Calibrated response probability | SHAP target |
|---|---|---:|---:|---|
| Example 1 | Scheme 3 (Governor Vessel & Heart Nourishment) | 42.4007% | 86.9780% | `y_bin3` |

The demonstration contains no direct identifiers such as names. It is intended for interface demonstration and regression testing, not clinical interpretation. A predicted response probability does not imply certain clinical benefit.

## Project Structure

```text
insomnia-acupuncture-app-english/
├── app.py                         # Streamlit desktop interface and interactions
├── ui.py                          # Visual system, SHAP force plot, and components
├── inference.py                   # Asset validation and two-layer inference
├── shap_explanation.py            # Real patient SHAP and additivity checks
├── common.py                      # Layer 1 pickle deserialization module
├── binary_analysis/
│   ├── features.py                # Layer 2 DesignBuilder deployment implementation
│   └── calibration.py             # Layer 2 ProbabilityCalibrator implementation
├── config.yaml                    # English interface, schemes, images, and disclaimer
├── requirements.txt               # Runtime dependencies
├── Dockerfile                     # Container entry point
├── models/                        # Finalized models and audit JSON files
├── assets/
│   ├── var_meta.csv               # English metadata for 59 form fields
│   ├── example_patients.csv       # Example 1 template and demonstration row
│   ├── reference/                 # Body template and English technology background
│   ├── shap_background/           # Formal AdaBoost SHAP background
│   └── acupoint/                  # Three static anatomical PNG schemes
├── tests/
│   ├── test_consistency.py
│   ├── test_latest_models.py
│   ├── test_shap_explanation.py
│   ├── test_example_loading.py
│   ├── test_static_acupoint_assets.py
│   ├── fixtures/
│   └── reports/
└── tools/build_assets_from_formal_models.py
```

`common.py` and `binary_analysis/` contain class and module paths required for pickle deserialization. Do not remove or rename them during deployment.

## Local Installation and Run

Python 3.12 is recommended:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The deployment revision exactly pins all direct runtime dependencies to prevent unreviewed upgrades during cloud installation. The complete combination was installed and exercised with model loading, real Example 1 inference, all three Layer 2 SHAP explainers, numerical regression tests, and a full Streamlit page run. Python 3.12 is the recommended cloud runtime; Python 3.13 was also tested.

Startup validates model structure, targets, algorithms, feature counts, design builders, calibrators, thresholds, and prediction interfaces. Missing required models cause an explicit error and stop the application; **older models are never substituted**.

## Usage

### Single Patient

1. Select **Single patient** at the top.
2. **Example 1 is preloaded on startup**. You may also select **Load example**, reset to generic defaults, or complete the 59 fields across the seven groups.
3. Select **Run prediction & patient SHAP**.
4. Review the recommendation, electroacupuncture protocol, probabilities, current patient SHAP, and corresponding acupoint diagram with standardized anatomical descriptions. Expand the technical panel for all scheme probabilities and model details.
5. **Reset** clears the current result and restores defaults.

### Batch CSV

1. Select **Batch CSV**.
2. Download the Example 1 template or upload a UTF-8/GBK CSV with one patient per row and raw variable names as columns.
3. Select **Run batch two-layer prediction**.
4. Review the model outputs and download the complete CSV. The download contains the original uploaded columns plus 13 English model-output columns; Example 1 produces **1 row × 72 columns**.

Missing raw columns and null values follow each model bundle’s saved rules. Missing columns are listed in the interface. Empty files, CSV parsing errors, and prediction errors have separate messages. Changing the uploaded file clears the previous batch result.

## Tests

```bash
python tests/test_consistency.py
python tests/test_latest_models.py
python tests/test_shap_explanation.py
python tests/test_example_loading.py
python tests/test_static_acupoint_assets.py
```

- `test_consistency.py`: numerical regression for fixed inputs and recommendation-diversity sentinel.
- `test_latest_models.py`: direct bundle, single-patient web, and batch-web predictions agree within `1e-12`; also verifies Layer 1 argmax, all Layer 2 targets, and missing-column/NaN handling.
- `test_shap_explanation.py`: real SHAP for AdaBoost and both ExtraTrees models, background shape, feature order, finite values, and additivity.
- `test_example_loading.py`: automatic startup preloading and manual loading of all 59 Example 1 fields, real form submission, direct CSV inference, matching SHAP target, and no app runtime exceptions.
- `test_static_acupoint_assets.py`: configured scheme-to-image mapping, exact static-PNG dimensions, single-frame assets, no GIF files or references, and no interface transition/smooth-scroll effects.
- `tests/reports/browser_validation.json`: desktop browser validation record.
- `tests/reports/screenshots/`: actual English desktop screenshots for figure selection.

Warnings are not globally suppressed. Streamlit context and component-deprecation warnings are not treated as evidence of model correctness.

## Replacing Models or Rebuilding Assets

Model files, runtime modules, and dependency versions must remain compatible. Back up the complete project, then use explicit finalized paths:

```bash
python tools/build_assets_from_formal_models.py \
  --layer1 /path/SVM.joblib \
  --layer1-calibrator /path/calibrator_sigmoid.joblib \
  --y-bin1 /path/final_model_y_bin1.pkl \
  --y-bin2 /path/final_model_y_bin2.pkl \
  --y-bin3 /path/final_model_y_bin3.pkl
```

The script checks bundle structure and the required algorithm combination before writing. It does not automatically update form metadata, demonstration data, SHAP backgrounds, or test fixtures. If raw variables change, update all dependent assets and rerun the complete test suite. After replacing a model or calibrator, recalculate and validate SHAP backgrounds and patient-level explanations.

## Docker

```bash
docker build -t insomnia-acupuncture-english .
docker run --rm -p 8501:8501 insomnia-acupuncture-english
```

Open `http://localhost:8501`.

## Streamlit Community Cloud Deployment

### Recommended repository layout

Extract the ZIP and upload the **contents** of `insomnia-acupuncture-app-english/` to the GitHub repository root. The root must directly contain `app.py`, `requirements.txt`, `common.py`, `binary_analysis/`, `models/`, and `assets/`; do not upload only the ZIP file.

Configure the application as follows:

- **Main file path:** `app.py`
- **Advanced settings → Python version:** **3.12**
- **Dependency manifest:** keep only `requirements.txt`. Do not add `uv.lock`, `Pipfile`, `environment.yml`, or `pyproject.toml` to the repository or entry-file directory, because Streamlit may select a different manifest according to its dependency-file precedence.

If the containing folder is intentionally retained in GitHub, use **Main file path** `insomnia-acupuncture-app-english/app.py` instead. In that layout, keep `requirements.txt` beside `app.py`; do not accidentally point Streamlit to a nonexistent root-level `app.py`.

### Redeployment and diagnosis

1. Commit the complete corrected project, including the exact-pin `requirements.txt`, and deploy a new app with Python 3.12.
2. After changing dependencies in an existing app, push the change and use **Manage app → Reboot**. If the old environment remains cached, delete and redeploy the app. Changing the selected Python version also requires deleting and redeploying the app.
3. `Error installing requirements` is an installation-stage message, not evidence of a model or SHAP failure. If installation still fails, open **Manage app** and retain the **first** `ERROR`, `Failed`, or `Caused by` block in the terminal; the generic page message alone does not identify the root cause.
4. Distinguish dependency installation from later application startup. A successful installation followed by a model-loading error, health-check failure, or resource-limit termination requires a different diagnosis.

The original broad dependency ranges and the exact-pin revision were both installable in local clean-environment checks, so a previous cloud failure cannot be attributed to a specific package without its terminal log. This revision removes dependency-version drift and documents the repository/path settings; it does not claim that an external cloud deployment has already succeeded.

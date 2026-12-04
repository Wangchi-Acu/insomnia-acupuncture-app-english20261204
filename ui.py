# -*- coding: utf-8 -*-
"""Visual system and display components for the desktop research workbench."""
from __future__ import annotations

import base64
from html import escape
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

COLORS = {
    "paper": "#F4FAF8", "ink": "#123F46", "teal": "#087F78",
    "deep": "#073A50", "cyan": "#16B8B0", "coral": "#D96355",
    "muted": "#557078", "line": "#C7DEDA", "surface": "#F6FBF9",
}


def _data_uri(path: str | Path, mime: str) -> str:
    data = Path(path).read_bytes()
    return f"data:{mime};base64,{base64.b64encode(data).decode('ascii')}"


def inject_styles() -> None:
    root = Path(__file__).resolve().parent
    background = _data_uri(root / "assets/reference/acupuncture_ai_background.jpg", "image/jpeg")
    st.markdown(f"""
    <style>
    :root {{
      --paper:{COLORS['paper']}; --ink:{COLORS['ink']}; --teal:{COLORS['teal']};
      --deep:{COLORS['deep']}; --cyan:{COLORS['cyan']}; --coral:{COLORS['coral']};
      --muted:{COLORS['muted']}; --line:{COLORS['line']}; --surface:{COLORS['surface']};
      --workspace-height:clamp(570px,calc(100vh - 310px),900px);
    }}
    html, body, [class*="css"], .stApp {{
      font-family:"Aptos","Helvetica Neue","Arial",sans-serif;
      color:var(--ink); font-size:15px; line-height:1.5;
    }}
    .stApp {{
      background-color:transparent;
      background-image:linear-gradient(rgba(3,42,67,.098),rgba(3,68,78,.154)),url("{background}");
      background-size:cover; background-position:center; background-attachment:fixed;
    }}
    .stAppViewBlockContainer, [data-testid="stMainBlockContainer"] {{
      max-width:none; width:100%; padding:12px 18px 6px;
    }}
    [data-testid="stHeader"] {{ display:none; }}
    [data-testid="stToolbar"], .stAppDeployButton {{ display:none !important; }}
    [data-testid="stMain"] [data-testid="stVerticalBlock"] {{ gap:.55rem; }}
    h1,h2,h3,h4,p,label,.stMarkdown {{ color:var(--ink); }}
    h2,h3 {{ letter-spacing:-.01em; }}
    h2 {{ font-size:1.25rem !important; margin:0 !important; }}
    h3 {{ font-size:1rem !important; margin:.2rem 0 !important; }}
    .hero {{
      position:relative; overflow:hidden; width:100%; min-height:132px; border:1px solid rgba(139,229,220,.48);
      border-radius:16px; padding:17px 30px; margin-bottom:2px;
      background-image:linear-gradient(102deg,rgba(4,40,73,.97) 0%,rgba(3,91,116,.86) 56%,rgba(4,143,145,.36) 100%),url("{background}");
      background-size:cover; background-position:center;
      box-shadow:0 14px 38px rgba(1,34,53,.18);
    }}
    .hero::before {{
      content:""; position:absolute; inset:0; opacity:.22; pointer-events:none;
      background-image:radial-gradient(circle at 1px 1px,#9CF7E8 1px,transparent 0);
      background-size:29px 29px; mask-image:linear-gradient(90deg,transparent 35%,#000 100%);
    }}
    .hero-copy {{ position:relative; z-index:2; width:88%; max-width:1420px; }}
    .brandline {{ display:flex; align-items:center; gap:9px; color:#8CE6D9; font-size:.72rem;
      font-weight:700; letter-spacing:.12em; margin-bottom:5px; }}
    .brand-dot {{ width:8px; height:8px; border:2px solid #8CE6D9; border-radius:50%; }}
    .hero h1 {{ color:#F4FFFC; font-size:clamp(1.6rem,2.15vw,2.2rem); line-height:1.2;
      margin:0 0 7px; padding:0 !important; font-weight:700; letter-spacing:.01em; }}
    .hero p {{ margin:0; color:#D6F3EF; max-width:1120px; width:100%; font-size:.96rem; }}
    .hero-meta {{ display:flex; gap:18px; margin-top:8px; color:#9FD9D3; font-size:.72rem; }}
    .hero-visual {{ position:absolute; z-index:1; right:20px; top:4px; width:25%; height:126px; opacity:.82; }}
    .workbar {{ display:flex; align-items:center; justify-content:space-between; padding:1px 5px;
      color:#E7FAF7; font-size:.76rem; min-height:30px; }}
    .workbar strong {{ color:#fff; }} .workbar span {{ margin-left:12px; }}
    [data-testid="stRadio"] {{ background:rgba(3,58,80,.36); border:1px solid rgba(163,230,220,.25);
      border-radius:9px; padding:2px 10px 4px; }}
    [data-testid="stRadio"] label, [data-testid="stRadio"] p {{ color:#EFFDFA !important; font-size:.82rem; }}
    .panel-heading {{ display:flex; align-items:flex-end; justify-content:space-between; gap:12px;
      position:relative; margin:-2px -2px 9px; padding:5px 2px 10px;
      border-bottom:1px solid rgba(118,164,158,.38); background:rgba(246,251,249,.88);
      backdrop-filter:blur(17px) saturate(118%); -webkit-backdrop-filter:blur(17px) saturate(118%); }}
    .panel-heading h2 {{ padding:0; }}
    .panel-index {{ color:var(--teal); font-size:.68rem; font-weight:750; letter-spacing:.12em; }}
    .panel-note {{ color:var(--muted); font-size:.74rem; text-align:right; white-space:nowrap; }}
    [data-testid="stLayoutWrapper"]:has(> [data-testid="stVerticalBlock"] > [data-testid="stElementContainer"] .workspace-marker) {{
      height:var(--workspace-height) !important; min-height:0; flex:0 0 var(--workspace-height) !important;
    }}
    [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .workspace-marker) {{
      background:rgba(246,251,249,.80) !important; border:1px solid rgba(255,255,255,.62) !important;
      border-radius:18px !important; box-shadow:0 20px 54px rgba(3,42,57,.20),inset 0 1px 0 rgba(255,255,255,.64);
      backdrop-filter:blur(17px) saturate(118%); -webkit-backdrop-filter:blur(17px) saturate(118%);
      height:var(--workspace-height) !important; min-height:0; max-height:none; flex-shrink:0;
      padding:15px 17px !important; overflow-y:auto !important; overflow-x:hidden !important;
      scrollbar-color:#8ABDB5 transparent; scrollbar-width:thin;
    }}
    /* Only the two workspace panels receive a fixed height. Nested result rows must
       retain their natural height; forcing them to viewport height causes overlap. */
    [data-testid="stVerticalBlock"]:has(> [data-testid="stElementContainer"] .workspace-marker)
      > [data-testid="stElementContainer"]:has(.workspace-marker) {{
      position:sticky; top:-15px; z-index:30;
    }}
    [data-testid="stForm"] {{ border:0; padding:0; }}
    [data-testid="stForm"] [data-testid="stVerticalBlock"] {{ gap:.45rem; }}
    [data-testid="stNumberInput"] input, [data-baseweb="input"] input {{ min-height:36px; height:36px; }}
    [data-testid="stNumberInput"] label, [data-testid="stSelectbox"] label {{ font-size:.74rem; }}
    [data-testid="stNumberInput"] button {{ min-height:36px; }}
    [data-testid="stTabs"] button {{ min-height:37px; font-size:.78rem; padding:0 10px; }}
    [data-testid="stTabs"] [data-baseweb="tab-highlight"] {{ background-color:var(--teal); }}
    [data-testid="stTabs"] [data-baseweb="tab-list"] {{ gap:2px; }}
    .example-note {{ color:var(--muted); font-size:.68rem; line-height:1.35; margin:-2px 0 5px; }}
    .result-hero {{ padding:5px 0 0; border-bottom:1px solid rgba(118,164,158,.38); margin-bottom:8px; }}
    .result-label {{ color:var(--teal); font-size:.68rem; font-weight:750; letter-spacing:.10em; }}
    .result-scheme {{ font-size:clamp(1.28rem,1.65vw,1.72rem); line-height:1.22; font-weight:730; margin-top:3px;
      letter-spacing:-.018em; text-wrap:balance; }}
    .protocol-strip {{ display:grid; grid-template-columns:minmax(150px,1.35fr) .65fr .65fr minmax(170px,1.35fr);
      gap:0; align-items:stretch; margin:11px 0 10px; border-top:1px solid rgba(118,164,158,.26);
      border-bottom:1px solid rgba(118,164,158,.26); background:rgba(255,255,255,.24); }}
    .protocol-item {{ min-width:0; padding:7px 11px; border-left:1px solid rgba(118,164,158,.24); }}
    .protocol-item:first-child {{ border-left:0; padding-left:0; }}
    .protocol-item small {{ display:block; color:var(--muted); font-size:.61rem; line-height:1.25; letter-spacing:.04em; text-transform:uppercase; }}
    .protocol-item strong {{ display:block; color:var(--ink); font-size:.76rem; line-height:1.35; font-weight:700; margin-top:2px; }}
    .protocol-title {{ color:var(--teal) !important; font-size:.70rem !important; letter-spacing:.02em !important; text-transform:none !important; }}
    .metric-panel {{ padding:5px 4px 8px; min-width:0; }}
    .metric-title {{ color:var(--muted); font-size:.73rem; font-weight:650; }}
    .metric-value {{ color:var(--ink); font-size:1.95rem; font-weight:730; line-height:1.12;
      font-variant-numeric:tabular-nums; font-feature-settings:"tnum" 1; margin:3px 0; letter-spacing:-.025em; }}
    .metric-sub {{ color:var(--muted); font-size:.69rem; line-height:1.4; margin-top:5px; }}
    .prob-track {{ width:100%; height:5px; background:rgba(190,216,210,.58); border-radius:8px; overflow:hidden; margin:8px 0 4px; }}
    .prob-fill {{ height:100%; background:linear-gradient(90deg,var(--teal),var(--cyan)); border-radius:8px; }}
    .threshold-ok {{ color:#146B5C; }} .threshold-no {{ color:var(--coral); }}
    .section-title {{ display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:4px 10px;
      color:var(--ink); font-size:.86rem; font-weight:700; margin:7px 0 4px; line-height:1.35; }}
    .section-title small {{ color:var(--muted); font-weight:450; font-size:.64rem; }}
    .legend-pos {{ color:var(--coral); }} .legend-neg {{ color:var(--teal); }}
    .shap-shell {{ margin-top:3px; border:1px solid rgba(190,216,210,.58); border-radius:11px; overflow:hidden;
      background:rgba(252,254,253,.72); box-shadow:inset 0 1px 0 rgba(255,255,255,.64); }}
    .shap-caption {{ color:var(--muted); font-size:.66rem; line-height:1.45; margin-top:5px; }}
    .acupoint-image {{ display:block; width:100%; height:auto; margin:0;
      border:1px solid rgba(190,216,210,.52); border-radius:11px; background:rgba(255,255,255,.42); }}
    .acupoint-details {{ margin:7px 0 10px; border-top:1px solid rgba(118,164,158,.32); padding-top:5px; }}
    .acupoint-details summary {{ cursor:pointer; color:var(--teal); font-size:.68rem; font-weight:700; line-height:1.4;
      list-style-position:outside; margin-left:15px; }}
    .acupoint-list {{ margin:6px 0 0; padding:0; list-style:none; }}
    .acupoint-list li {{ display:grid; grid-template-columns:minmax(82px,.72fr) 1.6fr; gap:8px; padding:6px 0;
      border-top:1px solid rgba(190,216,210,.38); }}
    .acupoint-list li:first-child {{ border-top:0; }}
    .acupoint-name {{ color:var(--ink); font-size:.69rem; font-weight:700; line-height:1.35; }}
    .acupoint-code {{ display:block; color:var(--teal); font-size:.60rem; font-weight:650; line-height:1.35; margin-top:1px; }}
    .acupoint-location {{ color:var(--muted); font-size:.68rem; line-height:1.45; }}
    .acupoint-standard {{ color:var(--muted); font-size:.62rem; line-height:1.45; margin-top:7px; padding-bottom:3px; }}
    .empty-result {{ min-height:clamp(410px,calc(100vh - 490px),620px); display:flex; flex-direction:column; justify-content:center;
      align-items:center; text-align:center; padding:28px; }}
    .empty-orbit {{ width:82px; height:82px; border:1px solid #7FC6BC; border-radius:50%;
      display:grid; place-items:center; color:var(--teal); font-size:1.35rem; font-weight:700;
      box-shadow:inset 0 0 0 12px rgba(8,127,120,.05); margin-bottom:18px; }}
    .empty-result h3 {{ font-size:1.1rem !important; }} .empty-result p {{ color:var(--muted); max-width:44ch; }}
    .empty-flow {{ display:flex; gap:20px; color:var(--teal); font-size:.75rem; margin-top:15px; }}
    .info-panel {{ background:transparent; border-top:1px solid var(--line); padding:8px 0; }}
    .score-row {{ display:grid; grid-template-columns:minmax(120px,1.1fr) 3fr 60px; gap:10px;
      align-items:center; margin:7px 0; }}
    .score-name {{ font-size:.82rem; }} .score-num {{ text-align:right; font-variant-numeric:tabular-nums; font-size:.8rem; }}
    .score-track {{ height:6px; background:#E0ECE8; border-radius:8px; overflow:hidden; }}
    .score-fill {{ height:100%; background:var(--teal); }}
    .status-line {{ font-size:.82rem; color:var(--muted); }}
    .footer-note {{ color:#E1F6F2; font-size:.72rem; padding:4px 5px 0; text-shadow:0 1px 3px #164553; }}
    .footer-note strong {{ color:#fff; }}
    [data-testid="stAlert"] {{ border-radius:10px; padding:.55rem .8rem; }}
    [data-testid="stAlert"] p {{ font-size:.75rem; }}
    [data-testid="stDataFrame"] {{ border:1px solid var(--line); border-radius:9px; overflow:hidden; }}
    div.stButton > button, div.stDownloadButton > button, div.stFormSubmitButton > button {{
      min-height:37px; border-radius:8px; border:1px solid #8FB9B0; font-weight:650; padding:.3rem .75rem;
    }}
    div.stButton > button:hover, div.stDownloadButton > button:hover {{ border-color:var(--teal); color:var(--teal); }}
    div.stFormSubmitButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primaryFormSubmit"],
    div.stButton > button[kind="primary"] {{ background:var(--teal); border-color:var(--teal); color:#F7FFFC; }}
    div.stFormSubmitButton > button[kind="primary"] p, div.stFormSubmitButton > button[kind="primaryFormSubmit"] p,
    div.stButton > button[kind="primary"] p {{ color:#F7FFFC; }}
    div.stFormSubmitButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primaryFormSubmit"]:hover,
    div.stButton > button[kind="primary"]:hover {{ background:#056A64; }}
    button:focus-visible, input:focus-visible, [role="combobox"]:focus-visible, [data-baseweb="select"] > div:focus-within {{
      outline:3px solid rgba(217,99,85,.35) !important; outline-offset:2px !important;
    }}
    .stProgress > div > div > div > div {{ background-color:var(--teal); }}
    iframe[title="streamlit_components.v1.html"] {{ border:0; }}
    </style>
    """, unsafe_allow_html=True)


def render_header(title: str, version: str) -> None:
    st.markdown(f"""
    <header class="hero">
      <div class="hero-copy">
        <div class="brandline"><span class="brand-dot"></span>ACUPUNCTURE · ARTIFICIAL INTELLIGENCE</div>
        <h1>{escape(title)}</h1>
        <p>A two-layer prediction framework integrates scheme recommendation, confidence, and estimated response probability with auditable, patient-level explanations.</p>
        <div class="hero-meta"><span>Meridians & Acupoints × Machine Learning</span><span>Patient-Level SHAP Explanations</span><span>{escape(version)}</span></div>
      </div>
      <svg class="hero-visual" viewBox="0 0 520 130" aria-hidden="true" focusable="false">
        <g fill="none" stroke="#9CF7E8" stroke-opacity=".58">
          <circle cx="411" cy="61" r="43"/><circle cx="411" cy="61" r="52" stroke-dasharray="3 6"/>
          <path d="M5 78h55l9-8 8 9 12-1 8-51 11 82 12-49 9 18h57l12-9 11 9h62"/>
          <path d="M292 19c38 10 29 83 77 93M279 109c42-23 57-5 90-25" stroke-opacity=".3"/>
        </g>
        <g fill="#B5FFF1"><circle cx="307" cy="31" r="3"/><circle cx="329" cy="90" r="4"/><circle cx="278" cy="78" r="3"/></g>
        <text x="411" y="75" text-anchor="middle" fill="#E9FFFB" font-size="40" font-weight="700" font-family="Aptos,Arial">AI</text>
      </svg>
    </header>
    """, unsafe_allow_html=True)


def panel_heading(index: str, title: str, note: str = "") -> None:
    st.markdown(f"""<div class="panel-heading"><div><div class="panel-index">{escape(index)}</div><h2>{escape(title)}</h2></div>
      <div class="panel-note">{escape(note)}</div></div><div class="workspace-marker"></div>""", unsafe_allow_html=True)


def probability_bars(classes, names, values, title: str) -> None:
    rows = []
    for name, value in zip(names, values):
        pct = max(0.0, min(100.0, float(value) * 100))
        rows.append(f"""<div class="score-row"><span class="score-name">{escape(str(name))}</span>
        <span class="score-track"><span class="score-fill" style="display:block;width:{pct:.3f}%"></span></span>
        <span class="score-num">{float(value):.1%}</span></div>""")
    st.markdown(f'<div class="info-panel"><div class="metric-title">{escape(title)}</div>{"".join(rows)}</div>',
                unsafe_allow_html=True)


def result_banner(scheme: str, category: int, protocol: dict | None = None) -> None:
    del category  # The category description is intentionally omitted; retain the interface signature.
    protocol = protocol or {}
    st.markdown(f"""<div class="result-hero"><div class="result-label">RECOMMENDED SCHEME</div>
      <div class="result-scheme">{escape(scheme)}</div>
      <div class="protocol-strip" aria-label="Electroacupuncture protocol">
        <div class="protocol-item"><small class="protocol-title">Electroacupuncture protocol</small></div>
        <div class="protocol-item"><small>Duration</small><strong>{escape(str(protocol.get('duration', '30 min')))}</strong></div>
        <div class="protocol-item"><small>Frequency</small><strong>{escape(str(protocol.get('frequency', '2 Hz')))}</strong></div>
        <div class="protocol-item"><small>Intensity</small><strong>{escape(str(protocol.get('intensity', 'Adjusted to patient tolerance')))}</strong></div>
      </div></div>""", unsafe_allow_html=True)


def metric_panel(title: str, value: str, subtitle: str, probability: float, value_class: str = "") -> None:
    pct = max(0.0, min(100.0, probability * 100))
    st.markdown(f"""<div class="metric-panel"><div class="metric-title">{escape(title)}</div>
      <div class="metric-value {value_class}">{escape(value)}</div><div class="prob-track"><div class="prob-fill" style="width:{pct:.3f}%"></div></div>
      <div class="metric-sub">{escape(subtitle)}</div></div>""", unsafe_allow_html=True)


def render_shap_force(explanation: dict) -> None:
    """Draw the current patient with SHAP's native additive layout; only display precision is formatted."""
    import shap

    names = list(explanation["feature_names"])
    values = np.asarray(explanation["shap_values"], dtype=float)
    features = np.asarray([f"{float(value):.4g}" for value in explanation["feature_values"]], dtype=str)
    visual = shap.plots.force(
        float(explanation["base_value"]), values, features=features, feature_names=names,
        out_names="Raw model output", link="identity",
        plot_cmap=[COLORS["coral"], COLORS["teal"]], matplotlib=False,
        contribution_threshold=.08,
    )
    document = f"""<!doctype html><html><head><meta charset="utf-8">{shap.getjs()}<style>
      html,body{{margin:0;padding:0;background:transparent;overflow:hidden;font-family:'Aptos','Arial',sans-serif;}}
      .shap-stage{{padding:12px 5px 2px;background:rgba(252,254,253,.72);}}
      .force-plot,.force-plot *{{font-family:'Aptos','Arial',sans-serif !important;}}
      .force-plot .force-bar-labels{{font-size:10px !important;}}
    </style></head><body><div class="shap-stage">{visual.html()}</div><script>
      function fitShapLabels() {{
        document.querySelectorAll('svg').forEach(svg => {{
          const sr = svg.getBoundingClientRect(); let previousRight = -Infinity;
          svg.querySelectorAll('.force-bar-labels').forEach(label => {{
            label.style.display = '';
            const box = label.getBoundingClientRect();
            const left = box.left - sr.left, right = box.right - sr.left;
            if (left < 2 || right > sr.width - 2 || left < previousRight + 4) {{
              label.style.display = 'none';
            }} else {{ previousRight = right; }}
          }});
          svg.querySelectorAll('text:not(.force-bar-labels)').forEach(label => {{
            label.style.display = '';
            const box = label.getBoundingClientRect();
            if (box.left - sr.left < 1 || box.right - sr.left > sr.width - 1) label.style.display = 'none';
          }});
        }});
      }}
      setTimeout(fitShapLabels, 60); setTimeout(fitShapLabels, 350);
      window.addEventListener('resize', () => setTimeout(fitShapLabels, 60));
      try {{ window.parent.addEventListener('resize', () => setTimeout(fitShapLabels, 90)); }} catch (e) {{}}
      const shapResizeObserver = new ResizeObserver(() => setTimeout(fitShapLabels, 40));
      shapResizeObserver.observe(document.body);
      document.querySelectorAll('svg').forEach(svg => shapResizeObserver.observe(svg));
    </script></body></html>"""
    st.markdown('<div class="shap-shell">', unsafe_allow_html=True)
    components.html(document, height=204, scrolling=False)
    st.markdown('</div>', unsafe_allow_html=True)


def render_acupoint_image(path: str | Path, scheme: str) -> None:
    """Render a static anatomical PNG; animated image formats are not accepted."""
    if Path(path).suffix.lower() != ".png":
        raise ValueError("Acupoint diagrams must be static PNG files.")
    st.markdown(f'<img class="acupoint-image" src="{_data_uri(path, "image/png")}" alt="{escape(scheme)} acupoint localization diagram"/>',
                unsafe_allow_html=True)


def render_acupoint_details(points: list[dict]) -> None:
    """Render selectable, standardized anatomical descriptions beside the schematic."""
    items = []
    for point in points:
        items.append(f"""<li><div><span class="acupoint-name">{escape(str(point['name']))}</span>
          <span class="acupoint-code">{escape(str(point['code']))}</span></div>
          <div class="acupoint-location">{escape(str(point['location']))}</div></li>""")
    st.markdown(f"""<details class="acupoint-details" open><summary>Precise anatomical localization · standard surface landmarks</summary>
      <ul class="acupoint-list">{''.join(items)}</ul>
      <div class="acupoint-standard">Cun denotes proportional bone-cun. Back-Shu points are shown on the posterior view; bilateral points are marked on both sides. Diagrams support research visualization and do not replace identification by a licensed acupuncturist.</div>
      </details>""", unsafe_allow_html=True)


def render_empty_result(batch: bool = False) -> None:
    title = "Awaiting batch prediction" if batch else "Awaiting patient inference"
    description = ("Upload a CSV and run prediction to display every patient’s recommended scheme and model outputs, with a complete downloadable result."
                   if batch else "Submit the patient data on the left to generate the recommended scheme, response probability, patient-specific SHAP force plot, and corresponding acupoint diagram.")
    steps = (("01 CSV validation", "02 Batch prediction", "03 Result download") if batch else
             ("01 Two-layer prediction", "02 Patient explanation", "03 Acupoint localization"))
    st.markdown(f"""<div class="empty-result"><div class="empty-orbit">AI</div>
      <h3>{title}</h3><p>{description}</p>
      <div class="empty-flow"><span>{steps[0]}</span><span>{steps[1]}</span><span>{steps[2]}</span></div></div>""",
                unsafe_allow_html=True)


def render_model_manifest(manifest: dict) -> None:
    if not manifest:
        st.caption("Asset versions, feature lists, and prediction interfaces were validated at startup.")
        return
    layer1 = manifest.get("layer1", {})
    st.markdown(f"**Layer 1**　{escape(str(layer1.get('algorithm', 'RBF SVM')))} · {layer1.get('n_features', 15)} features")
    for item in manifest.get("layer2", []):
        st.markdown(
            f"**{escape(item['target'])}**　{escape(item['algorithm'])} · {item['n_features']} features  \n"
            f"<span class='status-line'>Calibration: {escape(item['calibration'])}　Threshold: {item['threshold']:.6f}</span>",
            unsafe_allow_html=True)

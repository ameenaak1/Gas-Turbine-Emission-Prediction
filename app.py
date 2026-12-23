"""
Gas Turbine Emission Prediction – Streamlit Frontend
Models : models/co_prediction_model.pkl   (CO  – Carbon Monoxide)
         models/nox_prediction_model.pkl  (NOx – Nitrogen Oxides)
Run    : streamlit run app.py
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

# ------------------------------------------------------------------ CONFIG
st.set_page_config(
    page_title="Gas Turbine Emission Predictor",
    page_icon="🔥",
    layout="wide",
)

BASE = Path(__file__).parent
MODEL_PATHS = {
    "CO": BASE / "models" / "co_prediction_model.pkl",
    "NOX": BASE / "models" / "nox_prediction_model.pkl",
}

# Sensor info taken from df.describe() in your notebooks:
# key: (label, unit, min, max, median, step, description)
SENSORS = {
    "AT":   ("Ambient Temperature",        "°C",  -6.23,  37.10,   17.80, 0.1,  "Temperature of the surrounding air"),
    "AP":   ("Ambient Pressure",           "mbar", 985.85, 1036.60, 1012.60, 0.1, "Atmospheric pressure"),
    "AH":   ("Ambient Humidity",           "%",    24.09,  100.20,  80.47, 0.1,  "Relative humidity of the air"),
    "AFDP": ("Air Filter Diff. Pressure",  "mbar", 2.09,   7.61,    3.94,  0.01, "Pressure drop across the air filter"),
    "GTEP": ("Gas Turbine Exhaust Press.", "mbar", 17.70,  40.72,   25.10, 0.1,  "Exhaust pressure of the turbine"),
    "TIT":  ("Turbine Inlet Temperature",  "°C",   1000.8, 1100.9,  1085.9, 0.1, "Temperature at turbine inlet"),
    "TAT":  ("Turbine After Temperature",  "°C",   511.04, 550.61,  549.88, 0.1, "Temperature after the turbine"),
    "TEY":  ("Turbine Energy Yield",       "MWh",  100.02, 179.50,  133.73, 0.1, "Energy output of the turbine"),
    "CDP":  ("Compressor Discharge Press.", "mbar", 9.85,  15.16,   11.97, 0.01, "Pressure at compressor discharge"),
}
# Columns that exist in the saved models but are not turbine sensors
EXTRA_DEFAULTS = {"Unnamed: 0": 18367, "CO": 1.7135, "NOX": 63.849}

PRESETS = {
    "Typical (median)": {k: v[4] for k, v in SENSORS.items()},
    "Low load":  {"AT": 25.0, "AP": 1010.0, "AH": 60.0, "AFDP": 3.2, "GTEP": 19.5,
                  "TIT": 1050.0, "TAT": 546.0, "TEY": 108.0, "CDP": 10.2},
    "High load": {"AT": 8.0, "AP": 1018.0, "AH": 85.0, "AFDP": 4.6, "GTEP": 35.0,
                  "TIT": 1098.0, "TAT": 550.0, "TEY": 160.0, "CDP": 14.0},
}

# ------------------------------------------------------------------ STYLE
st.markdown(
    """
<style>
.block-container {padding-top: 1.5rem; max-width: 1250px;}
.hero {
    background: linear-gradient(120deg, #0f2027 0%, #203a43 50%, #2c5364 100%);
    padding: 2rem 2.2rem; border-radius: 18px; color: #fff; margin-bottom: 1.4rem;
    box-shadow: 0 8px 24px rgba(0,0,0,.18);
}
.hero h1 {margin: 0; font-size: 2.1rem; color: #fff;}
.hero p  {margin: .4rem 0 0; opacity: .85; font-size: 1.02rem;}
.card {
    border-radius: 16px; padding: 1.3rem 1.4rem; color: #fff;
    box-shadow: 0 6px 18px rgba(0,0,0,.15);
}
.card h4 {margin: 0; font-weight: 500; opacity: .9; font-size: 1rem; color:#fff;}
.card .val {font-size: 2.6rem; font-weight: 700; line-height: 1.2;}
.card .sub {opacity: .85; font-size: .9rem;}
.co  {background: linear-gradient(135deg, #f7971e, #ff5e62);}
.nox {background: linear-gradient(135deg, #2193b0, #6dd5ed);}
.badge {display:inline-block; padding:.25rem .8rem; border-radius:999px;
        font-weight:600; font-size:.85rem; margin-top:.5rem;}
.good {background:#d4f5dd; color:#14683a;}
.mid  {background:#fff0c2; color:#8a6100;}
.bad  {background:#ffd6d6; color:#a11a1a;}
div.stButton > button {
    border-radius: 12px; font-weight: 600; padding: .6rem 1rem;
}
</style>
""",
    unsafe_allow_html=True,
)


# ------------------------------------------------------------------ HELPERS
@st.cache_resource(show_spinner="Loading models…")
def load_models():
    out = {}
    for key, path in MODEL_PATHS.items():
        if path.exists():
            out[key] = joblib.load(path)
    return out


def build_frame(model_bundle, sensor_values: dict, extras: dict) -> pd.DataFrame:
    """Create a one-row DataFrame in the exact column order used in training."""
    row = {**EXTRA_DEFAULTS, **extras, **sensor_values}
    cols = model_bundle["columns"]
    return pd.DataFrame([[row[c] for c in cols]], columns=cols)


def level(value, low, high):
    if value <= low:
        return "Low", "good"
    if value <= high:
        return "Moderate", "mid"
    return "High", "bad"


def gauge(value, title, max_val, steps, color):
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=value,
            title={"text": title, "font": {"size": 16}},
            number={"font": {"size": 34}},
            gauge={
                "axis": {"range": [0, max_val]},
                "bar": {"color": color, "thickness": 0.28},
                "steps": steps,
            },
        )
    )
    fig.update_layout(height=270, margin=dict(l=20, r=20, t=60, b=10),
                      paper_bgcolor="rgba(0,0,0,0)")
    return fig


# ------------------------------------------------------------------ HEADER
st.markdown(
    """
<div class="hero">
  <h1>🔥 Gas Turbine Emission Predictor</h1>
  <p>Predict <b>Carbon Monoxide (CO)</b> and <b>Nitrogen Oxides (NOx)</b> emissions
  from gas turbine sensor readings using machine-learning models.</p>
</div>
""",
    unsafe_allow_html=True,
)

models = load_models()
if not models:
    st.error(
        "No model files found. Put `co_prediction_model.pkl` and "
        "`nox_prediction_model.pkl` inside a **models/** folder next to app.py."
    )
    st.stop()

# ------------------------------------------------------------------ SIDEBAR
with st.sidebar:
    st.header("⚙️ Sensor Inputs")
    preset = st.selectbox("Quick preset", list(PRESETS.keys()))
    st.caption("Choose a preset, then fine-tune any slider.")
    st.divider()

    values = {}
    for key, (label, unit, lo, hi, _med, step, tip) in SENSORS.items():
        default = float(np.clip(PRESETS[preset][key], lo, hi))
        values[key] = st.slider(
            f"{label} ({key}) – {unit}",
            min_value=float(lo), max_value=float(hi),
            value=default, step=float(step), help=tip,
            key=f"{key}_{preset}",
        )

    with st.expander("Advanced (model extra columns)"):
        st.caption(
            "Your notebooks trained each model with the *other* gas as an input "
            "(CO model uses NOX, NOx model uses CO) plus the row index. "
            "Defaults are dataset medians."
        )
        extras = {
            "CO": st.number_input("CO (used by NOx model)", value=EXTRA_DEFAULTS["CO"], format="%.4f"),
            "NOX": st.number_input("NOX (used by CO model)", value=EXTRA_DEFAULTS["NOX"], format="%.3f"),
        }

# ------------------------------------------------------------------ TABS
tab1, tab2, tab3 = st.tabs(["🎯 Prediction", "📂 Batch Prediction", "ℹ️ About Models"])

# ---------------------------------------------------------- TAB 1
with tab1:
    run = st.button("🚀 Predict Emissions", type="primary", use_container_width=True)

    if run or "last" in st.session_state:
        if run:
            preds = {}
            for key, bundle in models.items():
                X_row = build_frame(bundle, values, extras)
                preds[key] = float(bundle["model"].predict(X_row)[0])
            st.session_state["last"] = preds
        preds = st.session_state["last"]

        c1, c2 = st.columns(2)

        if "CO" in preds:
            lvl, cls = level(preds["CO"], 1.5, 4.0)
            c1.markdown(
                f"""<div class="card co"><h4>Carbon Monoxide (CO)</h4>
                <div class="val">{preds['CO']:.3f}</div>
                <div class="sub">mg/m³</div>
                <span class="badge {cls}">{lvl} emission</span></div>""",
                unsafe_allow_html=True,
            )
            c1.plotly_chart(
                gauge(preds["CO"], "CO level", 10,
                      [{"range": [0, 1.5], "color": "#d4f5dd"},
                       {"range": [1.5, 4], "color": "#fff0c2"},
                       {"range": [4, 10], "color": "#ffd6d6"}], "#ff5e62"),
                use_container_width=True,
            )

        if "NOX" in preds:
            lvl, cls = level(preds["NOX"], 60, 80)
            c2.markdown(
                f"""<div class="card nox"><h4>Nitrogen Oxides (NOx)</h4>
                <div class="val">{preds['NOX']:.2f}</div>
                <div class="sub">mg/m³</div>
                <span class="badge {cls}">{lvl} emission</span></div>""",
                unsafe_allow_html=True,
            )
            c2.plotly_chart(
                gauge(preds["NOX"], "NOx level", 120,
                      [{"range": [0, 60], "color": "#d4f5dd"},
                       {"range": [60, 80], "color": "#fff0c2"},
                       {"range": [80, 120], "color": "#ffd6d6"}], "#2193b0"),
                use_container_width=True,
            )

        with st.expander("📋 Input values used"):
            st.dataframe(
                pd.DataFrame(
                    [(f"{SENSORS[k][0]} ({k})", v, SENSORS[k][1]) for k, v in values.items()],
                    columns=["Sensor", "Value", "Unit"],
                ),
                use_container_width=True, hide_index=True,
            )
    else:
        st.info("👈 Set the sensor values in the sidebar and press **Predict Emissions**.")

# ---------------------------------------------------------- TAB 2
with tab2:
    st.subheader("Predict from a CSV file")
    st.caption("CSV must contain these columns: " + ", ".join(SENSORS.keys()))

    template = pd.DataFrame([{k: v[4] for k, v in SENSORS.items()}])
    st.download_button("⬇️ Download CSV template", template.to_csv(index=False),
                       "template.csv", "text/csv")

    up = st.file_uploader("Upload CSV", type="csv")
    if up is not None:
        data = pd.read_csv(up)
        missing = [c for c in SENSORS if c not in data.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            result = data.copy()
            for key, bundle in models.items():
                tmp = data.copy()
                for col in bundle["columns"]:
                    if col not in tmp.columns:
                        tmp[col] = EXTRA_DEFAULTS.get(col, 0)
                result[f"Predicted_{key}"] = bundle["model"].predict(tmp[bundle["columns"]])
            st.success(f"Predicted {len(result)} rows")
            st.dataframe(result, use_container_width=True)
            st.download_button("⬇️ Download results", result.to_csv(index=False),
                               "predictions.csv", "text/csv")

# ---------------------------------------------------------- TAB 3
with tab3:
    st.subheader("Model information")
    cols = st.columns(len(models))
    for col, (key, b) in zip(cols, models.items()):
        with col:
            st.markdown(f"**{'Carbon Monoxide (CO)' if key == 'CO' else 'Nitrogen Oxides (NOx)'}**")
            st.write(f"Algorithm: `{b['model_name']}`")
            st.write(f"Target: `{b['target']}`")
            st.write(f"Input columns: {len(b['columns'])}")

    st.markdown("#### Test-set performance (from your notebooks)")
    st.dataframe(
        pd.DataFrame(
            {"Model": ["CO – Random Forest", "NOx – Random Forest"],
             "MAE": [0.359, 1.730], "RMSE": [0.980, 2.817], "R²": [0.823, 0.940]}
        ),
        hide_index=True, use_container_width=True,
    )

    st.markdown("#### Sensor glossary")
    st.dataframe(
        pd.DataFrame(
            [(k, v[0], v[1], f"{v[2]} – {v[3]}", v[6]) for k, v in SENSORS.items()],
            columns=["Code", "Name", "Unit", "Range", "Meaning"],
        ),
        hide_index=True, use_container_width=True,
    )

st.caption("Built with Streamlit • Models: scikit-learn • Dataset: Gas Turbine CO and NOx Emission")
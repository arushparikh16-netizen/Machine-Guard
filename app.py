from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

# Paths, model inputs and supported failure modes
ROOT = Path(__file__).resolve().parent
MODEL_1_PATH = ROOT / "Machine_guard.pkl"
MODEL_2_PATH = ROOT / "Machine_guard_failure_modes.pkl"
FEATURES = [
    "Type", "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]",
]
MODES = {
    "TWF": "Tool Wear Failure",
    "HDF": "Heat Dissipation Failure",
    "PWF": "Power Failure",
    "OSF": "Overstrain Failure",
}

st.set_page_config(page_title="MachineGuard", page_icon="⚙️", layout="wide")
st.markdown("""
<style>
.block-container {max-width:1100px; padding-top:2rem; padding-bottom:3rem;}
.hero {background:linear-gradient(115deg,#14243b,#174353); border:1px solid #29445b;
       border-radius:16px; padding:1.7rem 1.9rem; margin-bottom:1.2rem;}
.eyebrow {color:#5eead4; font-size:.72rem; font-weight:750; letter-spacing:.13em;}
.hero h1 {color:#f8fafc; margin:.4rem 0; font-size:2.25rem;}
.hero p, .muted {color:#aebfd2; margin:0;}
.section {font-size:1.2rem; font-weight:700; color:#f1f5f9; margin:1.5rem 0 .35rem;}
.subtext {color:#9fb0c5; font-size:.9rem; margin-bottom:.8rem;}
.panel {background:#111c2e; border:1px solid #2a3b52; border-radius:12px;
        padding:1rem 1.1rem; min-height:105px;}
.panel small {color:#67e8d2; font-weight:700; letter-spacing:.1em;}
.panel h4 {color:#f8fafc; margin:.35rem 0;}
.panel p {color:#adbed1; font-size:.88rem; margin:0;}
div[data-testid="stMetric"] {background:#111c2e; border:1px solid #2a3b52;
  border-radius:12px; padding:.85rem 1rem;}
div[data-testid="stMetricLabel"] p {color:#aebfd2 !important;}
div[data-testid="stMetricValue"] {color:#f8fafc !important;}
div[data-testid="stWidgetLabel"] p {color:#e2eaf4 !important; font-weight:600;}
div[data-testid="stForm"] {background:#111c2e; border:1px solid #2a3b52;
  border-radius:13px; padding:1.1rem 1.25rem;}
div[data-baseweb="input"] > div, div[data-baseweb="select"] > div {
  background:#0b1627 !important; border-color:#3a4d66 !important; color:#f8fafc !important;}
input {color:#f8fafc !important;}
button[kind="primary"] {background:#2dd4bf !important; color:#06201e !important;
  border:0 !important; border-radius:9px !important; font-weight:750 !important;}
button[kind="primary"]:hover {background:#5eead4 !important;}
[data-testid="stAlert"] {border-radius:10px;}
.footer {color:#71839b; text-align:center; font-size:.78rem; margin-top:2rem;}
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Loading trained models...")
def load_models():
    missing = [p.name for p in (MODEL_1_PATH, MODEL_2_PATH) if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model file(s): {', '.join(missing)}")
    model_1, model_2 = joblib.load(MODEL_1_PATH), joblib.load(MODEL_2_PATH)
    for model in (model_1, model_2):
        if list(getattr(model, "feature_names_in_", [])) != FEATURES:
            raise ValueError("Model inputs do not match the feature order expected by the app.")
    return model_1, model_2


def get_mode_probabilities(model, row):
    probabilities = model.predict_proba(row)
    estimators = model.named_steps["ml_model"].estimators_
    return [
        float(prob[0, list(est.classes_).index(1)]) if 1 in est.classes_ else 0.0
        for prob, est in zip(probabilities, estimators)
    ]


# Project heading and key facts
st.markdown("""
<div class="hero">
  <div class="eyebrow">PREDICTIVE MAINTENANCE · MACHINE LEARNING</div>
  <h1>⚙️ MachineGuard</h1>
  <p>Detect potential machine failures and estimate likely failure modes from operating conditions.</p>
</div>
""", unsafe_allow_html=True)

m1, m2, m3 = st.columns(3)
m1.metric("Dataset", "10,000 records", "AI4I 2020")
m2.metric("Model 1 accuracy", "98.68%", "Failure detection")
m3.metric("Model 2 macro F1", "0.880", "Failure-mode prediction")
st.markdown('<p class="muted">Metrics are from the holdout evaluations documented in the notebook.</p>',
            unsafe_allow_html=True)

# Explain the two-stage flow
st.markdown('<div class="section">How it works</div>', unsafe_allow_html=True)
a, b = st.columns(2)
with a:
    st.markdown('<div class="panel"><small>STAGE 01</small><h4>Failure detection</h4>'
                '<p>Gradient Boosting predicts whether the machine is likely to fail.</p></div>',
                unsafe_allow_html=True)
with b:
    st.markdown('<div class="panel"><small>STAGE 02</small><h4>Failure-mode prediction</h4>'
                '<p>If failure is predicted, a multi-output Random Forest checks four supported modes.</p></div>',
                unsafe_allow_html=True)

# Clearly named input sections and fields
st.markdown('<div class="section">Machine analysis</div>', unsafe_allow_html=True)
st.markdown('<div class="subtext">Choose the product category, then enter the current operating values.</div>',
            unsafe_allow_html=True)
with st.form("machine_analysis"):
    st.markdown("**01 · Product specification**")
    product_type = st.selectbox(
        "Product quality category", ["L", "M", "H"], index=1,
        format_func=lambda x: {"L": "L — Low quality", "M": "M — Medium quality", "H": "H — High quality"}[x],
        help="Select the product type being processed by the machine.",
    )
    st.markdown("**02 · Operating conditions**")
    left, right = st.columns(2)
    with left:
        air_temp = st.number_input("Air temperature (K)", 250.0, 400.0, 300.0, 0.1)
        speed = st.number_input("Rotational speed (rpm)", 0, 5000, 1500, 10)
        wear = st.number_input("Tool wear (minutes)", 0, 1000, 100, 5)
    with right:
        process_temp = st.number_input("Process temperature (K)", 250.0, 450.0, 310.0, 0.1)
        torque = st.number_input("Torque (Nm)", 0.0, 100.0, 40.0, 0.5)
    submitted = st.form_submit_button("Run machine analysis", type="primary", use_container_width=True)

# Run Model 1, then Model 2 only for predicted failures
if submitted:
    row = pd.DataFrame([[product_type, air_temp, process_temp, speed, torque, wear]], columns=FEATURES)
    try:
        model_1, model_2 = load_models()
        failed = int(model_1.predict(row)[0])
        failure_probability = float(model_1.predict_proba(row)[0, 1])
        st.markdown('<div class="section">Analysis result</div>', unsafe_allow_html=True)
        result, probability = st.columns([1.35, 1])
        with result:
            if failed:
                st.error("Potential machine failure detected")
                st.write("Model 1 predicts a failure. Model 2 has analysed the possible failure modes below.")
            else:
                st.success("No machine failure predicted")
                st.write("Model 1 does not currently predict a failure, so Model 2 was not run.")
        with probability:
            st.metric("Machine failure probability", f"{failure_probability:.1%}")
            st.progress(failure_probability)

        if failed:
            predictions = model_2.predict(row)[0]
            scores = get_mode_probabilities(model_2, row)
            labels = [code for code, value in zip(MODES, predictions) if int(value) == 1]
            st.markdown("**Failure-mode analysis**")
            if labels:
                st.warning("Predicted mode(s): " + " · ".join(labels))
            else:
                st.info("No supported mode crossed the default 50% threshold.")
            cols = st.columns(2)
            for i, (code, name, score, prediction) in enumerate(zip(MODES, MODES.values(), scores, predictions)):
                with cols[i % 2]:
                    status = "Predicted" if int(prediction) else "Not predicted"
                    st.markdown(f"**{code} — {name}**")
                    st.progress(score, text=f"{score:.1%} · {status}")
            st.caption("Probabilities are model estimates, not confirmed diagnoses. Multiple modes may be predicted.")
    except Exception as error:
        st.error(f"Analysis could not be completed: {error}")
        st.caption("Check the two .pkl files and the scikit-learn version used to create them.")

# Short model explanation
st.markdown('<div class="section">About the models</div>', unsafe_allow_html=True)
with st.expander("Architecture, metrics and limitations"):
    st.markdown("**Model 1 — Gradient Boosting Classifier**  \n"
                "Predicts machine failure from the six inputs. Holdout accuracy: 98.68%; precision: 87.14%; "
                "recall: 71.76%; F1: 78.71%.")
    st.markdown("**Model 2 — Multi-output Random Forest**  \n"
                "Runs after a positive Model 1 prediction. Supports TWF (Tool Wear), HDF (Heat Dissipation), "
                "PWF (Power) and OSF (Overstrain). Holdout macro F1: 0.880.")
    st.info("RNF is excluded because the failed-machine subset has only one RNF-positive example, "
            "which is insufficient for meaningful training and validation.")

st.markdown('<div class="footer">MachineGuard · AI4I 2020 Predictive Maintenance Dataset · '
            'Educational demonstration, not a certified industrial safety system.</div>',
            unsafe_allow_html=True)

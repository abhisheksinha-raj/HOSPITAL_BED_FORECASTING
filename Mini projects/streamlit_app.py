import streamlit as st
import numpy as np
import pickle
import os
from tensorflow.keras.models import load_model

BASE_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(BASE_DIR, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "cricket_model.h5")
SCALER_PATH = os.path.join(MODELS_DIR, "scaler.pkl")

# ── Page config ───────────────────────────────────────────────
st.set_page_config(
    page_title="Cricket Win Predictor",
    page_icon="🏏",
    layout="wide"
)

# ── Load model & scaler ───────────────────────────────────────
@st.cache_resource
def load_assets():
    model  = load_model(MODEL_PATH)
    with open(SCALER_PATH, "rb") as f:
        scaler = pickle.load(f)
    return model, scaler

SEQ_LEN  = 10
FEATURES = ["score", "wickets", "runs_required",
            "balls_remaining", "crr", "rrr", "recent_rr"]

# ── UI ────────────────────────────────────────────────────────
st.title("🏏 Cricket Match Win Probability Predictor")
st.markdown("Enter the **current match state** to predict the batting team's win probability.")
st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    score       = st.number_input("Current Score",        min_value=0,   max_value=300, value=80,  step=1)
    wickets     = st.slider("Wickets Fallen",              min_value=0,   max_value=10,  value=2)
    runs_req    = st.number_input("Runs Required",         min_value=0,   max_value=300, value=60,  step=1)

with col2:
    balls_rem   = st.number_input("Balls Remaining",       min_value=0,   max_value=120, value=54,  step=1)
    crr         = st.number_input("Current Run Rate",      min_value=0.0, max_value=36.0,value=7.5, step=0.1, format="%.2f")
    rrr         = st.number_input("Required Run Rate",     min_value=0.0, max_value=36.0,value=6.7, step=0.1, format="%.2f")

with col3:
    recent_rr   = st.number_input("Recent Runs (last 6 balls)", min_value=0, max_value=60, value=8, step=1)
    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("🔮 Predict Win Probability", use_container_width=True)

st.markdown("---")

# ── Prediction ────────────────────────────────────────────────
if predict_btn:
    try:
        model, scaler = load_assets()

        state = [[score, wickets, runs_req, balls_rem, crr, rrr, recent_rr]]
        state_scaled = scaler.transform(state)

        # Repeat to fill the sequence window
        sequence = np.tile(state_scaled, (SEQ_LEN, 1))
        sequence = sequence.reshape(1, SEQ_LEN, len(FEATURES))

        prob      = float(model.predict(sequence, verbose=0)[0][0])
        loss_prob = 1 - prob

        # Display
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            st.metric("🏏 Win Probability (Batting Team)",  f"{prob * 100:.1f}%")
            st.progress(prob)

        with res_col2:
            st.metric("❌ Loss Probability",               f"{loss_prob * 100:.1f}%")
            st.progress(loss_prob)

        # Verdict
        st.markdown("### Verdict")
        if prob >= 0.70:
            st.success(f"✅ Strong Win Chance — {prob*100:.1f}% probability of winning!")
        elif prob >= 0.50:
            st.info(f"⚖️ Slight Advantage — {prob*100:.1f}% probability of winning.")
        elif prob >= 0.30:
            st.warning(f"⚠️ Under Pressure — only {prob*100:.1f}% chance of winning.")
        else:
            st.error(f"❌ Difficult situation — only {prob*100:.1f}% chance of winning.")

        # Match state summary
        st.markdown("---")
        st.markdown("### Match State Summary")
        summary_cols = st.columns(5)
        summary_cols[0].metric("Score",           f"{score}")
        summary_cols[1].metric("Wickets",         f"{wickets}/10")
        summary_cols[2].metric("Runs Required",   f"{runs_req}")
        summary_cols[3].metric("Balls Remaining", f"{balls_rem}")
        summary_cols[4].metric("RRR",             f"{rrr:.2f}")

    except FileNotFoundError:
        st.error("❌ Model not found. Please run `python train.py` first to train and save the model.")
    except Exception as e:
        st.error(f"❌ Error during prediction: {e}")

# ── Sidebar info ──────────────────────────────────────────────
with st.sidebar:
    st.markdown("## ℹ️ About")
    st.markdown("""
    This app predicts the **win probability** of the batting team
    in a T20 cricket match using a trained **LSTM deep learning model**.

    **Features used:**
    - Current Score
    - Wickets Fallen
    - Runs Required
    - Balls Remaining
    - Current Run Rate (CRR)
    - Required Run Rate (RRR)
    - Recent Runs (last 6 balls)

    **Model:** LSTM (Long Short-Term Memory)  
    **Dataset:** [Cricsheet](https://cricsheet.org/)
    """)
    st.markdown("---")
    st.markdown("Built as part of End-to-End Deep Learning Project")

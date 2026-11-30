"""Streamlit UI. Talks to the FastAPI backend over HTTP; contains no model code."""
import os

import requests
import streamlit as st

API_BASE_URL = os.environ.get("API_BASE_URL", "http://localhost:8000").rstrip("/")
TIMEOUT_S = 60  # free-tier hosts can take ~30-60 s to wake from sleep

st.set_page_config(page_title="Churn Predictor", page_icon="📉")
st.title("📉 Customer Churn Predictor")
st.caption("Demo model trained on synthetic data. Not a validated production model.")


@st.cache_data(ttl=30, show_spinner=False)
def fetch_model_info(base_url: str):
    r = requests.get(f"{base_url}/model-info", timeout=TIMEOUT_S)
    r.raise_for_status()
    return r.json()


with st.sidebar:
    st.header("Backend")
    st.code(API_BASE_URL)
    try:
        info = fetch_model_info(API_BASE_URL)
        st.success("API reachable, model ready")
        st.write(f"**Model:** {info['model_name']} v{info['model_version']}")
        st.write(f"**Trained:** {info['trained_at_utc']}")
        st.write(f"**Test ROC-AUC:** {info['metrics']['test']['roc_auc']}")
    except requests.RequestException:
        st.error("API unreachable or model not loaded")

with st.form("predict_form"):
    tenure = st.number_input("Tenure (months)", min_value=0, max_value=120, value=12, step=1)
    charges = st.number_input("Monthly charges (USD)", min_value=0.0, max_value=500.0, value=70.0, step=1.0)
    submitted = st.form_submit_button("Predict churn risk")

if submitted:
    payload = {"tenure_months": int(tenure), "monthly_charges_usd": float(charges)}
    try:
        with st.spinner("Contacting API..."):
            resp = requests.post(f"{API_BASE_URL}/predict", json=payload, timeout=TIMEOUT_S)
        if resp.status_code == 200:
            result = resp.json()
            prob = result["churn_probability"]
            col1, col2 = st.columns(2)
            col1.metric("Churn probability", f"{prob:.1%}")
            col2.metric("Risk level", result["risk_level"].title())
            st.progress(min(max(prob, 0.0), 1.0))
            if result["prediction"] == 1:
                st.warning("Predicted to churn. Consider a retention offer.")
            else:
                st.success("Predicted to stay.")
            st.caption(f"Model version {result['model_version']}")
        elif resp.status_code == 422:
            st.error("Invalid input: " + "; ".join(f"{e['field']}: {e['message']}" for e in resp.json().get("errors", [])))
        elif resp.status_code == 503:
            st.error("The model is not ready yet. Try again in a moment.")
        else:
            st.error(f"Unexpected response from API (HTTP {resp.status_code}).")
    except requests.Timeout:
        st.error("The API took too long to respond. If it just woke up, try again.")
    except requests.ConnectionError:
        st.error(f"Could not connect to the API at {API_BASE_URL}.")
    except (requests.RequestException, ValueError, KeyError):
        st.error("Something went wrong reading the API response.")

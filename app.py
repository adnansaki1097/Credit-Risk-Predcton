import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Credit Risk Predictor",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E3A8A;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        color: #4B5563;
        font-size: 1.05rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #F9FAFB;
        border-radius: 10px;
        padding: 18px;
        border: 1px solid #E5E7EB;
        text-align: center;
    }
    .badge-approved {
        background-color: #DEF7EC;
        color: #03543F;
        padding: 12px 20px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.3rem;
        text-align: center;
        border: 1px solid #31C48D;
    }
    .badge-rejected {
        background-color: #FDE8E8;
        color: #9B1C1C;
        padding: 12px 20px;
        border-radius: 8px;
        font-weight: 700;
        font-size: 1.3rem;
        text-align: center;
        border: 1px solid #F98080;
    }
</style>
""", unsafe_allow_html=True)

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "credit_risk_model.joblib")

@st.cache_resource
def load_model_artifact():
    if not os.path.exists(MODEL_PATH):
        return None
    return joblib.load(MODEL_PATH)

artifact = load_model_artifact()

# Sidebar: System status and model information
with st.sidebar:
    st.image("https://img.icons8.com/color/96/000000/bank-building.png", width=64)
    st.title("System Specs")
    
    if artifact is not None:
        st.success("Model Status: Online")
        st.markdown(f"**Model Type:** HistGradientBoosting")
        st.markdown(f"**Test ROC-AUC:** `0.9505`")
        st.markdown(f"**Default Catch Rate:** `86.3%`")
        st.markdown(f"**Base Cost Threshold:** `{artifact['threshold']:.2f}`")
    else:
        st.error("Model file not found. Please run train.py first.")

    st.markdown("---")
    st.subheader("Decision Sensitivity")
    threshold_override = st.slider(
        "Risk Decision Threshold",
        min_value=0.10,
        max_value=0.90,
        value=float(artifact["threshold"]) if artifact else 0.37,
        step=0.01,
        help="Applicants with default probability equal to or higher than this cutoff will be flagged for review or rejection."
    )
    st.caption("Lower threshold = Higher caution (catches more defaults, protects capital).")

# Main Page Header
st.markdown('<div class="main-title">💳 AI Credit Risk Assessment Portal</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-title">Evaluate loan applicant default probability using machine learning calibrated with business cost risk profiles.</div>', unsafe_allow_html=True)

if artifact is None:
    st.error("No model found at `models/credit_risk_model.joblib`. Please ensure the model is trained.")
    st.stop()

# Input Form
with st.form("applicant_form"):
    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("### 👤 Personal Details")
        person_age = st.number_input("Borrower Age", min_value=18, max_value=100, value=28, step=1)
        person_income = st.number_input("Annual Income ($)", min_value=5000, max_value=2000000, value=45000, step=1000)
        person_home_ownership = st.selectbox("Home Ownership", ["RENT", "MORTGAGE", "OWN", "OTHER"], index=0)
        person_emp_length = st.number_input("Employment Length (years)", min_value=0, max_value=60, value=4, step=1)

    with col2:
        st.markdown("### 📄 Loan Information")
        loan_intent = st.selectbox("Loan Purpose", ["PERSONAL", "EDUCATION", "MEDICAL", "VENTURE", "DEBTCONSOLIDATION", "HOMEIMPROVEMENT"])
        loan_grade = st.selectbox("Credit Grade", ["A", "B", "C", "D", "E", "F", "G"], index=2, help="Lender assigned tier. A is lowest risk, G is highest.")
        loan_amnt = st.number_input("Loan Amount Requested ($)", min_value=500, max_value=100000, value=12000, step=500)
        loan_int_rate = st.number_input("Interest Rate (%)", min_value=3.0, max_value=35.0, value=12.5, step=0.1)

    with col3:
        st.markdown("### 📊 Credit History")
        cb_person_default_on_file = st.selectbox(
            "Historical Default on Record?",
            ["N", "Y"],
            index=0,
            format_func=lambda x: "Yes" if x == "Y" else "No",
        )
        cb_person_cred_hist_length = st.number_input("Credit History Length (years)", min_value=1, max_value=40, value=5, step=1)
        
        # Computed live metrics
        loan_percent_income = round(loan_amnt / max(person_income, 1), 2)
        st.markdown("#### Live Indicators")
        st.metric(label="Loan-to-Income Ratio", value=f"{loan_percent_income * 100:.1f}%")
        if loan_percent_income > 0.35:
            st.warning("⚠️ High debt burden (> 35% of income)")

    submitted = st.form_submit_button("⚡ Evaluate Credit Risk", use_container_width=True, type="primary")

def add_features(data):
    d = data.copy()
    d["log_income"] = np.log1p(d["person_income"])
    d["log_loan_amnt"] = np.log1p(d["loan_amnt"])
    d["monthly_interest_burden"] = (d["loan_amnt"] * d["loan_int_rate"] / 100 / 12) / (d["person_income"] / 12)
    d["credit_history_ratio"] = d["cb_person_cred_hist_length"] / d["person_age"]
    d["employment_ratio"] = d["person_emp_length"] / d["person_age"]
    d["high_loan_to_income"] = (d["loan_percent_income"] > 0.30).astype(int)
    return d

if submitted:
    applicant_data = {
        "person_age": person_age,
        "person_income": person_income,
        "person_home_ownership": person_home_ownership,
        "person_emp_length": person_emp_length,
        "loan_intent": loan_intent,
        "loan_grade": loan_grade,
        "loan_amnt": loan_amnt,
        "loan_int_rate": loan_int_rate,
        "loan_percent_income": loan_percent_income,
        "cb_person_default_on_file": cb_person_default_on_file,
        "cb_person_cred_hist_length": cb_person_cred_hist_length
    }

    df_app = pd.DataFrame([applicant_data])
    df_fe = add_features(df_app)
    
    # Predict probability
    pipeline = artifact["pipeline"]
    model_features = artifact["features"]
    prob = pipeline.predict_proba(df_fe[model_features])[0, 1]
    
    is_high_risk = prob >= threshold_override
    
    st.markdown("---")
    st.subheader("📋 Assessment Decision")
    
    res_col1, res_col2 = st.columns([1, 1])
    
    with res_col1:
        if is_high_risk:
            st.markdown('<div class="badge-rejected">❌ REJECT / HIGH RISK</div>', unsafe_allow_html=True)
            st.error(f"The calculated default probability ({prob*100:.1f}%) exceeds the risk threshold ({threshold_override*100:.1f}%).")
        else:
            st.markdown('<div class="badge-approved">✅ APPROVE / LOW RISK</div>', unsafe_allow_html=True)
            st.success(f"The calculated default probability ({prob*100:.1f}%) is within safe bounds (< {threshold_override*100:.1f}%).")

    with res_col2:
        st.metric(
            label="Predicted Default Probability",
            value=f"{prob * 100:.2f}%",
            delta=f"{(prob - threshold_override) * 100:+.2f}% vs threshold",
            delta_color="inverse"
        )
        st.progress(float(min(max(prob, 0.0), 1.0)))

    # Risk Factor Breakdown
    st.markdown("### 🔍 Risk Factor Breakdown")
    fcol1, fcol2, fcol3 = st.columns(3)
    
    with fcol1:
        st.markdown("**Financial Capacity**")
        st.write(f"- Monthly interest burden: `{(df_fe['monthly_interest_burden'].iloc[0]*100):.2f}%` of income")
        st.write(f"- Loan amount to annual income: `{loan_percent_income * 100:.1f}%`")
        
    with fcol2:
        st.markdown("**Stability & Tenancy**")
        st.write(f"- Housing tenure: `{person_home_ownership}`")
        st.write(f"- Career stability: `{person_emp_length}` yrs ({df_fe['employment_ratio'].iloc[0]*100:.1f}% of life)")
        
    with fcol3:
        st.markdown("**Credit Track Record**")
        st.write(f"- Historical default on record: `{'Yes (High penalty)' if cb_person_default_on_file == 'Y' else 'None'}`")
        st.write(f"- Assigned loan grade: `Grade {loan_grade}`")

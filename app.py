import streamlit as st
import pandas as pd
import joblib

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Loan Default Predictor",
    page_icon="💳",
    layout="centered"
)

# ── Load artefacts ─────────────────────────────────────────────────────────────
@st.cache_resource
def load_artifacts():
    model        = joblib.load("model.pkl")
    preprocessor = joblib.load("preprocessor.pkl")
    return model, preprocessor

try:
    model, preprocessor = load_artifacts()
except Exception as e:
    st.error(f"Could not load model artefacts: {e}")
    st.stop()

# ══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════════════════════
st.title("💳 Loan Default Predictor")
st.caption("Enter applicant details below to predict loan default risk.")
st.divider()

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1 — Personal Information
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("👤 Personal Information")

c1, c2, c3 = st.columns(3)
with c1:
    age = st.number_input("Age", min_value=18, max_value=69, value=35, step=1)
with c2:
    income = st.number_input("Annual Income ($)", min_value=10000, max_value=500000, value=60000, step=1000)
with c3:
    months_employed = st.number_input("Months Employed", min_value=0, max_value=119, value=36, step=1)

c4, c5, c6 = st.columns(3)
with c4:
    education = st.selectbox("Education", ["High School", "Bachelor's", "Master's", "PhD"])
with c5:
    employment_type = st.selectbox("Employment Type", ["Full-time", "Part-time", "Self-employed", "Unemployed"])
with c6:
    marital_status = st.selectbox("Marital Status", ["Divorced", "Married", "Single"])

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2 — Loan Details
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("💰 Loan Details")

c7, c8, c9 = st.columns(3)
with c7:
    loan_amount = st.number_input("Loan Amount ($)", min_value=1000, max_value=500000, value=50000, step=500)
with c8:
    interest_rate = st.number_input("Interest Rate (%)", min_value=0.10, max_value=30.0, value=10.0, step=0.01, format="%.2f")
with c9:
    dti_ratio = st.number_input("DTI Ratio", min_value=0.10, max_value=0.90, value=0.40, step=0.01, format="%.2f")

c10, c11, c12 = st.columns(3)
with c10:
    loan_term = st.selectbox("Loan Term (months)", [12, 24, 36, 48, 60])
with c11:
    loan_purpose = st.selectbox("Loan Purpose", ["Auto", "Business", "Education", "Home", "Other"])
with c12:
    has_cosigner = st.selectbox("Has Co-Signer", ["Yes", "No"])

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3 — Credit Profile
# ══════════════════════════════════════════════════════════════════════════════
st.subheader("📊 Credit Profile")

c13, c14, c15, c16 = st.columns(4)
with c13:
    credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650, step=1)
with c14:
    num_credit_lines = st.selectbox("Credit Lines", [1, 2, 3, 4])
with c15:
    has_mortgage = st.selectbox("Has Mortgage", ["Yes", "No"])
with c16:
    has_dependents = st.selectbox("Has Dependents", ["Yes", "No"])

st.divider()

# ══════════════════════════════════════════════════════════════════════════════
#  PREDICT
# ══════════════════════════════════════════════════════════════════════════════
if st.button("🔮 Predict Default Risk", use_container_width=True, type="primary"):

    input_df = pd.DataFrame([{
        "Age":            age,
        "Income":         income,
        "LoanAmount":     loan_amount,
        "CreditScore":    credit_score,
        "MonthsEmployed": months_employed,
        "NumCreditLines": num_credit_lines,
        "InterestRate":   interest_rate,
        "LoanTerm":       loan_term,
        "DTIRatio":       dti_ratio,
        "Education":      education,
        "EmploymentType": employment_type,
        "MaritalStatus":  marital_status,
        "HasMortgage":    has_mortgage,
        "HasDependents":  has_dependents,
        "LoanPurpose":    loan_purpose,
        "HasCoSigner":    has_cosigner,
    }])

    try:
        X_transformed = preprocessor.transform(input_df)
        prediction    = model.predict(X_transformed)[0]
        proba         = model.predict_proba(X_transformed)[0]

        st.divider()
        r1, r2, r3 = st.columns([1, 2, 1])
        with r2:
            if prediction == 1:
                st.error("### ⚠️ DEFAULT\nThis applicant is **likely to default**.")
            else:
                st.success("### ✅ NOT DEFAULT\nThis applicant is **unlikely to default**.")

            st.metric(label="Default Probability",     value=f"{proba[1]*100:.1f}%")
            st.metric(label="Not-Default Probability", value=f"{proba[0]*100:.1f}%")

    except Exception as e:
        st.error(f"Prediction failed: {e}")
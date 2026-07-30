import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st

import model_pipeline as mp

st.set_page_config(
    page_title="Dream Housing Finance | Loan Eligibility Assistant",
    page_icon="🏠",
    layout="wide",
)

sns.set_style("whitegrid")

# ---------------------------------------------------------------- styling ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Source+Serif+4:wght@600;700&family=Inter:wght@400;500;600&family=IBM+Plex+Mono:wght@500&display=swap');

html, body, .stApp { font-family: 'Inter', sans-serif; background-color: #FAF9F6; }
h1, h2, h3 { font-family: 'Source Serif 4', serif !important; color: #1E2A4A; }
[data-testid="stMetricValue"] { font-family: 'IBM Plex Mono', monospace; color: #1E2A4A; }

.eyebrow { font-family:'Inter',sans-serif; letter-spacing:.12em; text-transform:uppercase;
           font-size:.72rem; color:#A6752A; font-weight:600; margin-bottom:.25rem; }

.eligibility-banner { padding:1.25rem 1.5rem; border-radius:10px; margin:.25rem 0 1rem 0; }
.eligibility-approved { background-color:#E9F3EA; border-left:6px solid #2E7D32; }
.eligibility-rejected { background-color:#FBEAE8; border-left:6px solid #B03A2E; }
.eligibility-banner h2 { margin:0 0 .2rem 0; font-size:1.5rem; }
.eligibility-banner p { margin:0; color:#33415C; }
.prob-number { font-family:'IBM Plex Mono', monospace; font-weight:600; }

.empty-state { padding:2.5rem 1.5rem; border-radius:10px; background-color:#EFEAE0;
               text-align:center; color:#5B6470; }

hr.divider { border:none; border-top:1px solid #E4DFD3; margin:1.75rem 0; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Training the eligibility model on the historical loan data…")
def get_bundle():
    return mp.train()


bundle = get_bundle()
m = bundle["metrics"]

# ------------------------------------------------------------------ header ---
st.markdown('<div class="eyebrow">Dream Housing Finance</div>', unsafe_allow_html=True)
st.title("Loan Eligibility Assistant")
st.write(
    "A first-pass eligibility check for home loan applications — built to be fast **and** "
    "explainable, so a loan officer can see exactly which factors drove the result."
)
st.markdown('<hr class="divider">', unsafe_allow_html=True)

left, right = st.columns([1.1, 1], gap="large")

# ------------------------------------------------------------------- form ---
with left:
    st.subheader("Application details")
    with st.form("eligibility_form"):
        st.markdown("**Applicant**")
        c1, c2, c3 = st.columns(3)
        with c1:
            gender = st.selectbox("Gender", ["Male", "Female"])
        with c2:
            married = st.selectbox("Marital status", ["Yes", "No"])
        with c3:
            dependents = st.selectbox("Dependents", [0, 1, 2, 3], format_func=lambda x: "3+" if x == 3 else str(x))

        c4, c5 = st.columns(2)
        with c4:
            education = st.selectbox("Education", ["Graduate", "Not Graduate"])
        with c5:
            self_employed = st.selectbox("Self-employed", ["No", "Yes"])

        st.markdown("**Income & loan**")
        c6, c7 = st.columns(2)
        with c6:
            applicant_income = st.number_input("Applicant's monthly income (₹)", min_value=0, max_value=200000, value=4000, step=500)
        with c7:
            coapplicant_income = st.number_input("Co-applicant's monthly income (₹)", min_value=0, max_value=100000, value=0, step=500)

        c8, c9 = st.columns(2)
        with c8:
            loan_amount = st.number_input("Loan amount requested (₹ thousands)", min_value=0, max_value=1000, value=128, step=5)
        with c9:
            loan_term = st.selectbox("Loan term (months)", [12, 36, 60, 84, 120, 180, 240, 300, 360, 480], index=8)

        st.markdown("**Credit history & property**")
        c10, c11 = st.columns(2)
        with c10:
            credit_choice = st.selectbox("Credit history", ["Meets guidelines", "Does not meet guidelines", "Not available / unknown"])
        with c11:
            property_area = st.selectbox("Property area", ["Urban", "Semiurban", "Rural"])

        submitted = st.form_submit_button("Check eligibility", width="stretch")

    if submitted:
        if credit_choice == "Meets guidelines":
            credit_history, credit_missing = 1, 0
        elif credit_choice == "Does not meet guidelines":
            credit_history, credit_missing = 0, 0
        else:
            credit_history = int(bundle["raw_df"]["Credit_History"].mode()[0])
            credit_missing = 1

        form = {
            "Gender": gender, "Married": married, "Dependents": dependents,
            "Education": education, "Self_Employed": self_employed,
            "ApplicantIncome": applicant_income, "CoapplicantIncome": coapplicant_income,
            "LoanAmount": loan_amount, "Loan_Amount_Term": loan_term,
            "Credit_History": credit_history, "Credit_History_Missing": credit_missing,
            "Property_Area": property_area,
        }
        st.session_state["result"] = mp.predict_one(bundle, form)

# ---------------------------------------------------------------- results ---
with right:
    st.subheader("Result")
    result = st.session_state.get("result")

    if result is None:
        st.markdown(
            '<div class="empty-state">Fill in the form and click <b>Check eligibility</b> '
            'to see a result here.</div>',
            unsafe_allow_html=True,
        )
    else:
        approved = result["prediction"] == 1
        proba = result["proba_approved"]
        css_class = "eligibility-approved" if approved else "eligibility-rejected"
        headline = "Likely Approved" if approved else "Likely Rejected"
        st.markdown(f"""
        <div class="eligibility-banner {css_class}">
            <h2>{headline}</h2>
            <p>Modeled probability of approval: <span class="prob-number">{proba:.0%}</span></p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**Why this result**")
        top = pd.concat([result["contributions"].head(4), result["contributions"].tail(3)])
        top = top.sort_values("contribution")
        colors = ["#B03A2E" if c < 0 else "#2E7D32" for c in top["contribution"]]

        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.barh(top["feature"], top["contribution"], color=colors)
        ax.axvline(0, color="#1E2A4A", linewidth=0.8)
        ax.set_xlabel("Push toward approval →  ←  Push toward rejection")
        fig.patch.set_facecolor("#FAF9F6")
        ax.set_facecolor("#FAF9F6")
        plt.tight_layout()
        st.pyplot(fig, width="stretch")

        best = result["contributions"].iloc[0]
        worst = result["contributions"].iloc[-1]
        st.caption(
            f"Biggest factor toward approval: **{best['feature']}**. "
            f"Biggest factor toward rejection: **{worst['feature']}**."
        )

st.markdown('<hr class="divider">', unsafe_allow_html=True)

# ------------------------------------------------------------- model info ---
with st.expander("About this model"):
    st.write(
        "Logistic Regression trained on the public "
        "[Kaggle Loan Prediction dataset](https://www.kaggle.com/datasets/altruistdelhite04/loan-prediction-problem-dataset) "
        "(614 historical applications). Retrained fresh each time this app starts, using the same "
        "cleaning and feature engineering as the accompanying analysis notebook."
    )
    mc1, mc2, mc3, mc4 = st.columns(4)
    mc1.metric("Accuracy", f"{m['accuracy']:.1%}")
    mc2.metric("Precision", f"{m['precision']:.1%}")
    mc3.metric("Recall", f"{m['recall']:.1%}")
    mc4.metric("F1 score", f"{m['f1']:.1%}")
    st.caption(f"Evaluated on a held-out {m['n_test']}-row test set ({m['n_train']} rows used for training).")

    st.markdown("**Global feature importance** (overall, not specific to any one application)")
    coef_df = bundle["coef_df"].sort_values("coefficient")
    colors_g = ["#B03A2E" if c < 0 else "#2E7D32" for c in coef_df["coefficient"]]
    fig2, ax2 = plt.subplots(figsize=(7, 4.5))
    ax2.barh(coef_df["feature"], coef_df["coefficient"], color=colors_g)
    ax2.axvline(0, color="#1E2A4A", linewidth=0.8)
    ax2.set_xlabel("Logistic regression coefficient (standardized)")
    fig2.patch.set_facecolor("#FAF9F6")
    ax2.set_facecolor("#FAF9F6")
    plt.tight_layout()
    st.pyplot(fig2, width="stretch")

    st.caption(
        "⚠️ Educational project only — not used for real credit decisions. Trained on a small, "
        "public practice dataset and will reflect any historical bias present in it."
    )

st.caption("Built with Streamlit · Loan Approval Prediction project")

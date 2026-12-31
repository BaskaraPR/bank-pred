from pathlib import Path
import joblib
import pandas as pd
import streamlit as st
import xgboost as xgb

st.set_page_config(page_title="UAP ML App", layout="wide")

st.title("Bank Marketing Predictor")
st.write("A predictor for telemarketing")

BASE_DIR = Path(__file__).resolve().parent

@st.cache_resource
def load_model(model_name: str):
    paths = {
        "Random Forest": BASE_DIR / "random_forest_model.pkl",
        "XGBOOST": BASE_DIR / "xgboost_model.pkl",
    }
    return joblib.load(paths[model_name])


testing, info, eva = st.tabs(["Test", "Model Info", "Evaluation"])

JOB_MAP = {
    "Admin / Office": "admin.",
    "Blue-collar / Manual Labor": "blue-collar",
    "Entrepreneur": "entrepreneur",
    "Housemaid / Domestic Worker": "housemaid",
    "Management": "management",
    "Retired": "retired",
    "Self-employed": "self-employed",
    "Services": "services",
    "Student": "student",
    "Technician": "technician",
    "Unemployed": "unemployed",
    "Unknown / Prefer not to say": "unknown",
}

EDU_MAP = {
    "Basic (4 years)": "basic.4y",
    "Basic (6 years)": "basic.6y",
    "Basic (9 years)": "basic.9y",
    "High School": "high.school",
    "Illiterate": "illiterate",
    "Professional Course": "professional.course",
    "University Degree": "university.degree",
    "Unknown": "unknown",
}

MONTH_MAP = {
    "March": "mar", "April": "apr", "May": "may", "June": "jun",
    "July": "jul", "August": "aug", "September": "sep",
    "October": "oct", "November": "nov", "December": "dec",
}

DAY_MAP = {
    "Monday": "mon", "Tuesday": "tue", "Wednesday": "wed",
    "Thursday": "thu", "Friday": "fri",
}

POUTCOME_MAP = {
    "Never contacted before": "nonexistent",
    "Declined / Failed": "failure",
    "Subscribed / Succeeded": "success",
}

ECON_PRESETS = {
    "Normal / Baseline (2008–2010 avg)": {
        "emp.var.rate": 1.1, "cons.price.idx": 93.994,
        "cons.conf.idx": -36.4, "euribor3m": 4.857, "nr.employed": 5191.0,
    },
    "Strong Economy (Low Unemployment)": {
        "emp.var.rate": 1.4, "cons.price.idx": 94.465,
        "cons.conf.idx": -41.8, "euribor3m": 4.961, "nr.employed": 5228.1,
    },
    "Recession / Slow Economy": {
        "emp.var.rate": -1.8, "cons.price.idx": 92.893,
        "cons.conf.idx": -46.2, "euribor3m": 1.313, "nr.employed": 5099.1,
    },
}

with testing:
    st.write("Fill in the customer details below to predict whether they will subscribe to a term deposit.")
    option = st.selectbox(
        "Select Model",
        ("Random Forest", "XGBOOST"),
        key="test_model_select",
    )

    with st.form("prediction_form"):
        # Section 1: Customer Profile
        st.subheader("1. Customer Profile")
        c1, c2, c3 = st.columns(3)
        with c1:
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            job_label = st.selectbox("Job", list(JOB_MAP.keys()))
        with c2:
            marital = st.selectbox(
                "Marital Status",
                ["single", "married", "divorced", "unknown"],
                format_func=lambda x: x.capitalize(),
            )
            edu_label = st.selectbox("Education Level", list(EDU_MAP.keys()))
        with c3:
            default = st.selectbox(
                "Has unpaid credit in default?",
                ["no", "yes", "unknown"],
                format_func=lambda x: x.capitalize(),
            )
            housing = st.selectbox(
                "Has a housing loan (mortgage)?",
                ["no", "yes", "unknown"],
                format_func=lambda x: x.capitalize(),
            )
            loan = st.selectbox(
                "Has a personal loan?",
                ["no", "yes", "unknown"],
                format_func=lambda x: x.capitalize(),
            )

        # Section 2: Contact & Campaign History
        st.subheader("2. Contact Details")
        c4, c5, c6 = st.columns(3)
        with c4:
            contact = st.selectbox(
                "How will we contact them?",
                ["cellular", "telephone"],
                format_func=lambda x: "Mobile Phone" if x == "cellular" else "Landline",
            )
            month_label = st.selectbox("Month of Contact", list(MONTH_MAP.keys()), index=2)
        with c5:
            day_label = st.selectbox("Day of Week", list(DAY_MAP.keys()))
            was_contacted = st.checkbox(
                "Contacted in a previous campaign?",
                value=False,
                help="Leave unchecked if this is the first time the bank is reaching out.",
            )
        with c6:
            if was_contacted:
                pdays = st.number_input("Days since last contact", min_value=0, max_value=30, value=7)
                previous = st.number_input("Number of past contacts", min_value=1, value=1)
                poutcome_label = st.selectbox(
                    "Outcome of previous campaign",
                    ["Declined / Failed", "Subscribed / Succeeded"],
                )
            else:
                st.caption("First-time contact selected (no prior history needed).")
                pdays = 999
                previous = 0
                poutcome_label = "Never contacted before"

        # Section 3: Economic Context (simplified)
        st.subheader("3. Economic Conditions")
        econ_choice = st.selectbox(
            "Overall Economic Climate",
            list(ECON_PRESETS.keys()),
            help="Sets standard macroeconomic indicators automatically. Expand below to enter custom values.",
        )
        preset = ECON_PRESETS[econ_choice]

        with st.expander("Advanced: Manually edit economic indicators"):
            e1, e2, e3 = st.columns(3)
            with e1:
                emp_var_rate = st.number_input(
                    "Employment Variation Rate",
                    value=preset["emp.var.rate"], format="%.2f",
                    help="Quarterly rate of employment change (emp.var.rate).",
                )
                cons_price_idx = st.number_input(
                    "Consumer Price Index",
                    value=preset["cons.price.idx"], format="%.3f",
                    help="Monthly inflation indicator (cons.price.idx).",
                )
            with e2:
                cons_conf_idx = st.number_input(
                    "Consumer Confidence Index",
                    value=preset["cons.conf.idx"], format="%.1f",
                    help="Monthly consumer sentiment score (cons.conf.idx).",
                )
                euribor3m = st.number_input(
                    "Euribor 3-Month Rate (%)",
                    value=preset["euribor3m"], format="%.3f",
                    help="Daily European interbank interest rate (euribor3m).",
                )
            with e3:
                nr_employed = st.number_input(
                    "Number of Employees (thousands)",
                    value=preset["nr.employed"], format="%.1f",
                    help="Quarterly total employed workforce (nr.employed).",
                )

        submitted = st.form_submit_button("Predict")

    if submitted:
        raw_input = pd.DataFrame([{
            "age": age,
            "job": JOB_MAP[job_label],
            "marital": marital,
            "education": EDU_MAP[edu_label],
            "default": default,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "month": MONTH_MAP[month_label],
            "day_of_week": DAY_MAP[day_label],
            "poutcome": POUTCOME_MAP[poutcome_label],
            "pdays": pdays,
            "previous": previous,
            "was_previously_contacted": int(was_contacted),
            "emp.var.rate": emp_var_rate,
            "cons.price.idx": cons_price_idx,
            "cons.conf.idx": cons_conf_idx,
            "euribor3m": euribor3m,
            "nr.employed": nr_employed,
        }])

        # One-hot encode categorical columns
        cat_cols = [
            "job", "marital", "education", "default", "housing",
            "loan", "contact", "month", "day_of_week", "poutcome",
        ]
        input_encoded = pd.get_dummies(raw_input, columns=cat_cols, dtype=int)

        try:
            model = load_model(option)

            # Align to the exact columns the model was trained on
            if hasattr(model, "feature_names_in_"):
                input_final = input_encoded.reindex(columns=model.feature_names_in_, fill_value=0)
            else:
                input_final = input_encoded

            pred = model.predict(input_final)[0]
            if pred == 1:
                st.success(f"**{option}** predicts: **Yes** (likely to subscribe)")
            else:
                st.warning(f"**{option}** predicts: **No** (unlikely to subscribe)")
        except FileNotFoundError:
            st.error(f"Model file for **{option}** not found. Update the path in `load_model()`.")

with info:
    st.header("Model General Information")
    option_i = st.selectbox(
        "Select Model",
        ("Random Forest", "XGBOOST"),
        key="info_model_select",
    )

    st.title(f"{option_i}")

    if option_i == "Random Forest":
        st.write(
            "**Random Forest** is an ensemble learning method that builds multiple "
            "independent decision trees and combines their predictions through majority voting."
        )
        st.markdown(
            """
            * **Approach:** Bagging (trees trained in parallel on random subsets of data & features)
            * **Strengths:** Resistant to overfitting, handles non-linear data well, minimal tuning needed
            * **Limitations:** Larger model file size and slower inference with many trees
            """
        )
    else:
        st.write(
            "**XGBoost** (eXtreme Gradient Boosting) is a gradient-boosting algorithm "
            "that builds decision trees sequentially, where each new tree corrects errors made by previous ones."
        )
        st.markdown(
            """
            * **Approach:** Gradient Boosting (sequential trees with built-in regularization)
            * **Strengths:** High accuracy on tabular data, fast, handles missing values natively
            * **Limitations:** More sensitive to hyperparameter tuning and can overfit if unregularized
            """
        )


with eva:
    st.write("Model Performance Evaluation")
    option_e = st.selectbox(
        "Select Model",
        ("Random Forest", "XGBOOST"),
        key="eval_model_select",
    )

    col1, col2, col3 = st.columns(3)
    with col1:
        st.subheader("Confusion Matrix")
        st.image(f"assets/{option_e.lower().replace(' ', '_')}_cm.png")
    with col2:
        st.subheader("Loss Function")
        st.image(f"assets/{option_e.lower().replace(' ', '_')}_loss.png")
    with col3:
        st.subheader("Plot Accuracy")
        st.image(f"assets/{option_e.lower().replace(' ', '_')}_acc.png")

    st.header("Evaluation Metrics")
    if(option_e == "Random Forest"):
        cr = pd.DataFrame({
            "Precision": [0.95, 0.42],
            "Recall": [0.89, 0.63],
            "F1 Score": [0.92, 0.51]
        },
            index=["Not Subscribed", "Subscribed"],
        )
        st.table(cr, alt="Classification Report",)

        st.header("Accuracy: 86%")

    else:
        cr = pd.DataFrame({
            "Precision": [0.95, 0.39],
            "Recall": [0.87, 0.65],
            "F1 Score": [0.91, 0.49]
        },
        index=["Not Subscribed", "Subscribed"],
        )
        st.table(cr, alt="Classification Report",)

        st.header("Accuracy: 85%")




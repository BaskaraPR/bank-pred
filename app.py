import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="UAP ML App", layout="wide")

st.title("Bank Marketing Predictor")
st.write("A predictor for telemarketing")

@st.cache_resource
def load_model(model_name: str):
    paths = {
        "Random Forest": "random_forest_model.pkl",
        "XGBOOST": "xgboost_model.pkl",
    }
    return joblib.load(paths[model_name])


testing, eva = st.tabs(["Test", "Evaluation"])

with testing:
    st.write("Test The Model Here!")
    option = st.selectbox(
        "Select Model",
        ("Random Forest", "XGBOOST"),
        key="test_model_select",
    )

    with st.form("prediction_form"):
        col_a, col_b, col_c = st.columns(3)

        with col_a:
            age = st.number_input("Age", min_value=18, max_value=100, value=35)
            job = st.selectbox(
                "Job",
                [
                    "admin.", "blue-collar", "entrepreneur", "housemaid",
                    "management", "retired", "self-employed", "services",
                    "student", "technician", "unemployed", "unknown",
                ],
            )
            marital = st.selectbox("Marital Status", ["divorced", "married", "single", "unknown"])
            education = st.selectbox(
                "Education",
                [
                    "basic.4y", "basic.6y", "basic.9y", "high.school",
                    "illiterate", "professional.course", "university.degree", "unknown",
                ],
            )
            default = st.selectbox("Credit in Default?", ["no", "unknown", "yes"])
            housing = st.selectbox("Housing Loan?", ["no", "unknown", "yes"])

        with col_b:
            loan = st.selectbox("Personal Loan?", ["no", "unknown", "yes"])
            contact = st.selectbox("Contact Type", ["cellular", "telephone"])
            month = st.selectbox(
                "Last Contact Month",
                ["apr", "aug", "dec", "jul", "jun", "mar", "may", "nov", "oct", "sep"],
            )
            day_of_week = st.selectbox("Day of Week", ["fri", "mon", "thu", "tue", "wed"])
            poutcome = st.selectbox("Previous Outcome", ["failure", "nonexistent", "success"])
            pdays = st.number_input("Days Since Last Contact (999 = never)", min_value=0, max_value=999, value=999)

        with col_c:
            previous = st.number_input("Previous Contacts", min_value=0, value=0)
            emp_var_rate = st.number_input("emp.var.rate", value=1.1, format="%.2f")
            cons_price_idx = st.number_input("cons.price.idx", value=93.994, format="%.3f")
            cons_conf_idx = st.number_input("cons.conf.idx", value=-36.4, format="%.1f")
            euribor3m = st.number_input("euribor3m", value=4.857, format="%.3f")
            nr_employed = st.number_input("nr.employed", value=5191.0, format="%.1f")

        submitted = st.form_submit_button("Predict")

    if submitted:
        raw_input = pd.DataFrame([{
            "age": age,
            "job": job,
            "marital": marital,
            "education": education,
            "default": default,
            "housing": housing,
            "loan": loan,
            "contact": contact,
            "month": month,
            "day_of_week": day_of_week,
            "poutcome": poutcome,
            "pdays": pdays,
            "previous": previous,
            "was_previously_contacted": int(pdays != 999),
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

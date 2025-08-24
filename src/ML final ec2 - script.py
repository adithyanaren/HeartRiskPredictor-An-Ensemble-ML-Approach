import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

# Streamlit page config
st.set_page_config(page_title="Heart Disease Risk Predictor", layout="centered")
st.title("💓 Heart Disease Risk Prediction App")
st.markdown("---")

# Load models
model_files = {
    "Logistic Regression": "logreg_pipe.pkl",
    "Random Forest": "rf_pipe.pkl",
    "XGBoost": "xgb_pipe.pkl",
    "Ensemble (Voting)": "ensemble_model.pkl"
}
models = {}
for name, path in model_files.items():
    try:
        models[name] = joblib.load(path)
    except Exception as e:
        st.error(f"Error loading {name}: {e}")

# Input form
st.subheader("🔍 Enter Symptoms and Risk Factors")
with st.form("input_form"):
    col1, col2 = st.columns(2)

    with col1:
        Chest_Pain = st.selectbox("Chest Pain", [0, 1])
        Shortness_of_Breath = st.selectbox("Shortness of Breath", [0, 1])
        Fatigue = st.selectbox("Fatigue", [0, 1])
        Palpitations = st.selectbox("Palpitations", [0, 1])
        Dizziness = st.selectbox("Dizziness", [0, 1])
        Swelling = st.selectbox("Swelling", [0, 1])
        Pain_Arms_Jaw_Back = st.selectbox("Pain in Arms/Jaw/Back", [0, 1])
        Cold_Sweats_Nausea = st.selectbox("Cold Sweats or Nausea", [0, 1])

    with col2:
        High_BP = st.selectbox("High Blood Pressure", [0, 1])
        High_Cholesterol = st.selectbox("High Cholesterol", [0, 1])
        Diabetes = st.selectbox("Diabetes", [0, 1])
        Smoking = st.selectbox("Smoking", [0, 1])
        Obesity = st.selectbox("Obesity", [0, 1])
        Sedentary_Lifestyle = st.selectbox("Sedentary Lifestyle", [0, 1])
        Family_History = st.selectbox("Family History", [0, 1])
        Chronic_Stress = st.selectbox("Chronic Stress", [0, 1])

    col3, col4 = st.columns([1, 1])
    with col3:
        Gender = st.radio("Gender", ["Male", "Female"], horizontal=True)
    with col4:
        Age = st.number_input("Age", min_value=1, max_value=120, value=30)

    selected_model_name = st.selectbox("🧠 Choose Model", list(models.keys()))
    submitted = st.form_submit_button("🔎 Predict")

# Prediction logic
if submitted:
    user_input = {
        "Chest_Pain": Chest_Pain,
        "Shortness_of_Breath": Shortness_of_Breath,
        "Fatigue": Fatigue,
        "Palpitations": Palpitations,
        "Dizziness": Dizziness,
        "Swelling": Swelling,
        "Pain_Arms_Jaw_Back": Pain_Arms_Jaw_Back,
        "Cold_Sweats_Nausea": Cold_Sweats_Nausea,
        "High_BP": High_BP,
        "High_Cholesterol": High_Cholesterol,
        "Diabetes": Diabetes,
        "Smoking": Smoking,
        "Obesity": Obesity,
        "Sedentary_Lifestyle": Sedentary_Lifestyle,
        "Family_History": Family_History,
        "Chronic_Stress": Chronic_Stress,
        "Gender": 1 if Gender.lower() == "male" else 0,
        "Age": Age
    }

    df_input = pd.DataFrame([user_input])
    model = models[selected_model_name]
    pred = int(model.predict(df_input)[0])
    proba = model.predict_proba(df_input)[0]

    # Result
    st.markdown("### 🩺 Prediction Result")
    label_map = {0: "Low Risk", 1: "High Risk"}
    confidence = proba[pred] * 100
    if pred == 1:
        st.error(f"⚠️ **{label_map[pred]}** (Confidence: {confidence:.2f}%)")
    else:
        st.success(f"✅ **{label_map[pred]}** (Confidence: {confidence:.2f}%)")

    # Confidence Bar Chart
    st.markdown("### 📊 Confidence Level")
    fig, ax = plt.subplots()
    ax.bar(["Low Risk", "High Risk"], [proba[0]*100, proba[1]*100], color=["green", "red"])
    ax.set_ylabel("Probability (%)")
    ax.set_ylim(0, 100)
    st.pyplot(fig)

    # Selected Symptoms Overview
    st.markdown("### 🧠 Selected Symptoms")
    binary_features = [k for k in user_input if k not in ["Gender", "Age"]]
    binary_df = pd.DataFrame.from_dict({k: user_input[k] for k in binary_features}, orient='index', columns=["Selected"])
    binary_df = binary_df.sort_values("Selected", ascending=True)

    fig2, ax2 = plt.subplots(figsize=(6, 5))
    ax2.barh(binary_df.index, binary_df["Selected"], color="skyblue")
    ax2.set_xlabel("Selected (1 = Yes, 0 = No)")
    st.pyplot(fig2)
import joblib
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

model = joblib.load("best_model.pkl")
scaler = joblib.load("scaler.pkl")
feature_names = joblib.load("feature_names.pkl")

st.title("Предсказание риска сердечной недостаточности")
st.write("Введите параметры пациента для оценки риска заболевания.")

st.sidebar.header("Параметры пациента")

age = st.sidebar.slider("Age", 20, 100, 50)
sex = st.sidebar.selectbox("Sex", ["M", "F"])
chest_pain = st.sidebar.selectbox("ChestPainType", ["ATA", "NAP", "ASY", "TA"])
resting_bp = st.sidebar.slider("RestingBP", 80, 200, 120)
cholesterol = st.sidebar.slider("Cholesterol", 100, 600, 200)
fasting_bs = st.sidebar.selectbox("FastingBS", [0, 1])
resting_ecg = st.sidebar.selectbox("RestingECG", ["Normal", "ST", "LVH"])
max_hr = st.sidebar.slider("MaxHR", 60, 220, 150)
exercise_angina = st.sidebar.selectbox("ExerciseAngina", ["N", "Y"])
oldpeak = st.sidebar.slider("Oldpeak", -3.0, 6.0, 1.0, 0.1)
st_slope = st.sidebar.selectbox("ST_Slope", ["Up", "Flat", "Down"])

input_data = {
    "Age": age,
    "Sex": sex,
    "ChestPainType": chest_pain,
    "RestingBP": resting_bp,
    "Cholesterol": cholesterol,
    "FastingBS": fasting_bs,
    "RestingECG": resting_ecg,
    "MaxHR": max_hr,
    "ExerciseAngina": exercise_angina,
    "Oldpeak": oldpeak,
    "ST_Slope": st_slope,
}

input_df = pd.DataFrame([input_data])
input_df["Age_MaxHR_ratio"] = input_df["Age"] / input_df["MaxHR"]
input_df["BP_Age_interaction"] = input_df["RestingBP"] * input_df["Age"]
input_df["Cholesterol_per_age"] = input_df["Cholesterol"] / input_df["Age"]

categorical_cols = ["Sex", "ChestPainType", "RestingECG", "ExerciseAngina", "ST_Slope"]
input_df = pd.get_dummies(input_df, columns=categorical_cols, drop_first=True)
input_df = input_df.reindex(columns=feature_names, fill_value=0)

X_input = scaler.transform(input_df)
proba = float(model.predict_proba(X_input)[0][1])

st.subheader("Результат")
if proba > 0.5:
    st.error("Высокий риск сердечного заболевания")
else:
    st.success("Низкий риск сердечного заболевания")

st.progress(proba)
st.metric("Вероятность заболевания", f"{proba:.1%}")

st.sidebar.header("Демонстрация гиперпараметра")
n_estimators = st.sidebar.slider("n_estimators", 10, 500, 100, 10)
if st.sidebar.button("Переобучить модель"):
    X_train_scaled = joblib.load("X_train_scaled.pkl")
    y_train = joblib.load("y_train.pkl")
    X_test_scaled = joblib.load("X_test_scaled.pkl")
    y_test = joblib.load("y_test.pkl")

    rf = RandomForestClassifier(n_estimators=n_estimators, random_state=42)
    rf.fit(X_train_scaled, y_train)
    y_proba = rf.predict_proba(X_test_scaled)[:, 1]
    auc = roc_auc_score(y_test, y_proba)

    st.sidebar.metric("Новый ROC-AUC", f"{auc:.3f}")

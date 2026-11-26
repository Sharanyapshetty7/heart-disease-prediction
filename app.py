import streamlit as st
import pandas as pd
import joblib
model=joblib.load('KNN_heart.pkl')
scaler=joblib.load("scaler.pkl")
expected_columns=joblib.load("columns.pkl")
st.title("heart stroke prediction")
st.markdown("provide the following details")
age=st.slider("Age",18,400,40)
sex=st.selectbox("SEX",['M','F'])
chest_pain=st.selectbox("Chest pain type",{"ATA","NAP","TA","ASY"})
resting__bp=st.number_input("resting blood pressure(mm Hg)",80,200,120)
cholesterol=st.number_input("cholestrol (mg/dl)",100,600,200)
fasting_bs=st.selectbox("fasting blood sugar >120mg/dl" ,[0,1])
resting_ecg=st.selectbox("resting ecg",["normal","st","lvh"])
max_hr=st.slider("max heart rate",60,220,150)
exercise_angina=st.selectbox("exercise-induced angina",["Y","N"])
oldpeak=st.slider("oldpeak(ST depression )",0.0,6.0,1.0)
st_slope=st.selectbox("ST slope",["up","flat","down"])
if st.button("predict"):
    raw_input={
        "Age":age,
        "RestingBP":resting__bp,
        "Cholestrol":cholesterol,
        "FastingBS":fasting_bs,
        "MaxHR":max_hr,
        "Oldpeak":oldpeak,
        "Sex_"+sex:1,
        "ChestPainType_"+chest_pain:1,
        "RestingECG_"+resting_ecg:1,
        "ExerciseAngin_"+exercise_angina:1,
        "ST_Slope_"+st_slope:1
    }
    input_df=pd.DataFrame([raw_input])
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col]=0
    input_df=input_df[expected_columns]
    scaled_input=scaler.transform(input_df)
    prediction=model.predict(scaled_input)
    if prediction ==1:
        st.error("high risk of heart disease")
    else:
        st.success("low risk of heart disease")
        
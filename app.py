import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# --- Page Configuration ---
st.set_page_config(page_title="Uganda Dropout Early-Warning", page_icon="🎓", layout="wide")

st.title("🎓 Uganda School Dropout Risk & Resource Allocation Tool")
st.markdown("**Stakeholder:** Ministry of Education and Sports (MoES) & District Education Officers")
st.markdown("This tool uses the trained Machine Learning model on the UNHS 2023/2024 dataset to predict a student's risk of dropping out and recommend targeted interventions.")

# --- Load Model ---
MODEL_FILENAME = "B40082_recommended_model.pkl" # UPDATE THIS to match your actual file name
try:
    model = joblib.load(MODEL_FILENAME)
except FileNotFoundError:
    st.error(f"Model file '{MODEL_FILENAME}' not found. Please ensure the .pkl file is in the same directory as this app.")
    st.stop()

# --- Layout ---
col1, col2 = st.columns([1, 1])

with col1:
    st.subheader("1. Student & Household Inputs")
    st.markdown("Adjust the parameters below based on the student's profile.")
    
    age = st.slider("Student Age (Years)", min_value=6, max_value=24, value=14, help="R07 in UNHS")
    
    sex = st.selectbox("Sex", options=[1, 2], format_func=lambda x: "Male" if x == 1 else "Female", help="R02 in UNHS")
    
    residence = st.selectbox("Residence", options=[1, 2], format_func=lambda x: "Urban" if x == 1 else "Rural", help="Residence in UNHS")
    
    region = st.selectbox("Region", options=[1, 2, 3, 4], format_func=lambda x: {1: "Central", 2: "Eastern", 3: "Northern", 4: "Western"}[x], help="region in UNHS")
    
    dist_km = st.number_input("Distance to School (km)", min_value=0.0, max_value=50.0, value=3.5, step=0.5, help="E15 in UNHS")
    
    ill_30d = st.selectbox("Illness/Injury in Past 30 Days", options=[0, 1], format_func=lambda x: "Yes" if x == 1 else "No", help="HE02 in UNHS")
    
    hh_kids = st.slider("School-Age Youth in Household", min_value=1, max_value=10, value=3, help="Engineered feature: hh_school_age_count")

# --- Prepare Data for Prediction ---
# The ML pipeline expects a DataFrame with exact feature names
input_data = pd.DataFrame([{
    "R07": age,
    "R02": sex,
    "Residence": residence,
    "region": region,
    "E15": dist_km,
    "HE02": ill_30d,
    "hh_school_age_count": hh_kids
}])

# --- Make Prediction ---
# The pipeline handles scaling and one-hot encoding internally
prob = model.predict_proba(input_data)[0, 1]

# --- Display Output ---
with col2:
    st.subheader("2. Prediction Output")
    
    st.metric(label="Predicted Dropout Risk Probability", value=f"{prob * 100:.1f}%")
    
    if prob >= 0.60:
        st.error("🚨 **HIGH RISK:** Immediate targeted intervention recommended.")
    elif prob >= 0.35:
        st.warning("⚠️ **MODERATE RISK:** Preventive monitoring and support advised.")
    else:
        st.success("✅ **LOW RISK:** Standard school retention monitoring.")

    st.subheader("3. Evidence-Based Recommendation Panel")
    
    # Logic to flag if any specific recommendation is triggered
    has_recommendation = False
    
    if prob >= 0.50:
        st.write("💰 **Financial Support:** Prioritize this student for USE/UPE capitation top-up or district bursary voucher (UNHS data shows financial barriers are the leading cause of dropout).")
        has_recommendation = True
        
    if dist_km > 4.0:
        st.write("🚲 **Access & Transport:** Enroll student in school feeding program and consider bicycle/community transport scheme to offset rural distance penalties.")
        has_recommendation = True
        
    if ill_30d == 1:
        st.write("🏥 **School Health Linkage:** Refer household to Village Health Team (VHT) follow-up to prevent illness-induced absenteeism from turning into permanent dropout.")
        has_recommendation = True
        
    if hh_kids >= 5:
        st.write("👨‍👩‍👧‍👦 **Resource Dilution Support:** Large household size detected. Provide extra scholastic materials (uniforms, books) to reduce intra-household resource competition.")
        has_recommendation = True
        
    # Fallback if none of the conditions above are met
    if not has_recommendation:
        st.info("No immediate risk factors identified for this profile. Maintain standard school retention monitoring and encourage continued attendance.")

# --- Footer ---
st.markdown("---")
st.caption("Developed for DSC8203 Data Science Lifecycle Project | Uganda Christian University | Advent 2026")
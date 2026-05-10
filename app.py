import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="HR Attrition Predictor",
    page_icon="👥",
    layout="wide"
)

# ── Load model ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_model():
    return joblib.load("attrition_model.pkl")

model = load_model()

# ── Helper: build input dataframe matching training columns ───────────────────
def build_input(data: dict, training_columns: list) -> pd.DataFrame:
    """One-hot-encode the raw inputs and align to training columns."""
    df = pd.DataFrame([data])

    # Label-encode Attrition placeholder (not used for prediction, just alignment)
    cat_cols = df.select_dtypes(include="object").columns.tolist()
    df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

    # Add any missing columns (from training) filled with 0
    for col in training_columns:
        if col not in df.columns:
            df[col] = 0

    # Keep only training columns in the correct order
    df = df[training_columns]
    return df

# ── Sidebar: training columns ─────────────────────────────────────────────────
# These are the columns produced after one-hot-encoding the IBM HR dataset
TRAINING_COLUMNS = [
    'Age', 'DailyRate', 'DistanceFromHome', 'Education', 'EmployeeCount',
    'EmployeeNumber', 'EnvironmentSatisfaction', 'HourlyRate', 'JobInvolvement',
    'JobLevel', 'JobSatisfaction', 'MonthlyIncome', 'MonthlyRate',
    'NumCompaniesWorked', 'Over18', 'OverTime', 'PercentSalaryHike',
    'PerformanceRating', 'RelationshipSatisfaction', 'StandardHours',
    'StockOptionLevel', 'TotalWorkingYears', 'TrainingTimesLastYear',
    'WorkLifeBalance', 'YearsAtCompany', 'YearsInCurrentRole',
    'YearsSinceLastPromotion', 'YearsWithCurrManager',
    'BusinessTravel_Travel_Frequently', 'BusinessTravel_Travel_Rarely',
    'Department_Research & Development', 'Department_Sales',
    'EducationField_Life Sciences', 'EducationField_Marketing',
    'EducationField_Medical', 'EducationField_Other',
    'EducationField_Technical Degree',
    'Gender_Male',
    'JobRole_Human Resources', 'JobRole_Laboratory Technician',
    'JobRole_Manager', 'JobRole_Manufacturing Director',
    'JobRole_Research Director', 'JobRole_Research Scientist',
    'JobRole_Sales Executive', 'JobRole_Sales Representative',
    'MaritalStatus_Married', 'MaritalStatus_Single',
]

# ── UI ────────────────────────────────────────────────────────────────────────
st.title("👥 HR Employee Attrition Predictor")
st.markdown("Fill in the employee details below to predict whether they are likely to leave the company.")

st.markdown("---")

col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("👤 Personal Info")
    age = st.slider("Age", 18, 60, 30)
    gender = st.selectbox("Gender", ["Female", "Male"])
    marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    education = st.selectbox("Education Level", [1, 2, 3, 4, 5],
                             format_func=lambda x: {1:"Below College",2:"College",3:"Bachelor",4:"Master",5:"Doctor"}[x])
    education_field = st.selectbox("Education Field",
        ["Life Sciences", "Medical", "Marketing", "Technical Degree", "Human Resources", "Other"])
    distance = st.slider("Distance From Home (km)", 1, 30, 5)

with col2:
    st.subheader("💼 Job Info")
    department = st.selectbox("Department", ["Sales", "Research & Development", "Human Resources"])
    job_role = st.selectbox("Job Role", [
        "Sales Executive", "Research Scientist", "Laboratory Technician",
        "Manufacturing Director", "Healthcare Representative", "Manager",
        "Sales Representative", "Research Director", "Human Resources"
    ])
    job_level = st.slider("Job Level", 1, 5, 2)
    job_involvement = st.slider("Job Involvement", 1, 4, 3)
    job_satisfaction = st.slider("Job Satisfaction", 1, 4, 3)
    business_travel = st.selectbox("Business Travel", ["Non-Travel", "Travel_Rarely", "Travel_Frequently"])
    overtime = st.selectbox("OverTime", ["No", "Yes"])

with col3:
    st.subheader("💰 Compensation & Experience")
    monthly_income = st.number_input("Monthly Income ($)", 1000, 20000, 5000, step=500)
    percent_hike = st.slider("Percent Salary Hike", 11, 25, 15)
    stock_option = st.slider("Stock Option Level", 0, 3, 1)
    total_working_years = st.slider("Total Working Years", 0, 40, 5)
    years_at_company = st.slider("Years at Company", 0, 40, 3)
    years_in_role = st.slider("Years in Current Role", 0, 18, 2)
    years_since_promotion = st.slider("Years Since Last Promotion", 0, 15, 1)
    years_with_manager = st.slider("Years With Current Manager", 0, 17, 2)

st.markdown("---")

col4, col5 = st.columns(2)

with col4:
    st.subheader("😊 Satisfaction Scores")
    env_satisfaction = st.slider("Environment Satisfaction", 1, 4, 3)
    relationship_satisfaction = st.slider("Relationship Satisfaction", 1, 4, 3)
    work_life_balance = st.slider("Work Life Balance", 1, 4, 3)
    performance_rating = st.slider("Performance Rating", 1, 4, 3)

with col5:
    st.subheader("📊 Other Details")
    num_companies = st.slider("Num Companies Worked", 0, 9, 2)
    training_times = st.slider("Training Times Last Year", 0, 6, 3)
    daily_rate = st.number_input("Daily Rate", 100, 1500, 800)
    hourly_rate = st.number_input("Hourly Rate", 30, 100, 65)
    monthly_rate = st.number_input("Monthly Rate", 2000, 27000, 14000)

st.markdown("---")

# ── Prediction ────────────────────────────────────────────────────────────────
if st.button("🔍 Predict Attrition", use_container_width=True, type="primary"):
    raw = {
        "Age": age,
        "BusinessTravel": business_travel,
        "DailyRate": daily_rate,
        "Department": department,
        "DistanceFromHome": distance,
        "Education": education,
        "EducationField": education_field,
        "EmployeeCount": 1,
        "EmployeeNumber": 1,
        "EnvironmentSatisfaction": env_satisfaction,
        "Gender": gender,
        "HourlyRate": hourly_rate,
        "JobInvolvement": job_involvement,
        "JobLevel": job_level,
        "JobRole": job_role,
        "JobSatisfaction": job_satisfaction,
        "MaritalStatus": marital_status,
        "MonthlyIncome": monthly_income,
        "MonthlyRate": monthly_rate,
        "NumCompaniesWorked": num_companies,
        "Over18": 1,
        "OverTime": 1 if overtime == "Yes" else 0,
        "PercentSalaryHike": percent_hike,
        "PerformanceRating": performance_rating,
        "RelationshipSatisfaction": relationship_satisfaction,
        "StandardHours": 80,
        "StockOptionLevel": stock_option,
        "TotalWorkingYears": total_working_years,
        "TrainingTimesLastYear": training_times,
        "WorkLifeBalance": work_life_balance,
        "YearsAtCompany": years_at_company,
        "YearsInCurrentRole": years_in_role,
        "YearsSinceLastPromotion": years_since_promotion,
        "YearsWithCurrManager": years_with_manager,
    }

    try:
        input_df = build_input(raw, TRAINING_COLUMNS)
        prediction = model.predict(input_df)[0]
        probability = model.predict_proba(input_df)[0]

        st.markdown("## 🎯 Prediction Result")
        res_col1, res_col2 = st.columns(2)

        with res_col1:
            if prediction == 1:
                st.error("⚠️ **HIGH ATTRITION RISK** — This employee is likely to leave.")
            else:
                st.success("✅ **LOW ATTRITION RISK** — This employee is likely to stay.")

        with res_col2:
            stay_pct   = round(probability[0] * 100, 1)
            leave_pct  = round(probability[1] * 100, 1)
            st.metric("Probability of Staying",  f"{stay_pct}%")
            st.metric("Probability of Leaving",  f"{leave_pct}%")

    except Exception as e:
        st.error(f"Prediction error: {e}")

# ── Footer ────────────────────────────────────────────────────────────────────
st.markdown("---")
st.caption("ML Project — HR Attrition Prediction | Built with Streamlit")

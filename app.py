import streamlit as st
import pandas as pd
import pickle

# Load model
model = pickle.load(open("artifacts/loan_rf_model.pkl", "rb"))
model_columns = pickle.load(open("artifacts/model_columns.pkl", "rb"))

show_debug = st.sidebar.checkbox("Show debug info", False)

st.title("Loan Prediction App")

st.write("Enter customer details below:")

# ============================================================
# BASIC INFO
# ============================================================

age = st.number_input("Age", 18, 100, 30)
gender = st.selectbox("Gender", ["Male", "Female"])
marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
education = st.selectbox("Education Level", ["High School", "Graduate", "Post Graduate", "Professional"])
employment = st.selectbox("Employment Type", ["Salaried", "Self Employed", "Unemployed", "Business"])
city_tier = st.selectbox("City Tier", [1, 2, 3])

# ============================================================
# FINANCIAL INFO
# ============================================================

monthly_income = st.number_input("Monthly Income", 0)
monthly_expenses = st.number_input("Monthly Expenses", 0)
savings_balance = st.number_input("Savings Balance", 0)
existing_loan = st.number_input("Existing Loan Amount", 0)

credit_util = st.number_input("Credit Card Utilization", 0.0, 1.0)
debt_income = st.number_input("Debt to Income Ratio", 0.0, 1.0)

# ============================================================
# CREDIT INFO
# ============================================================

open_accounts = st.number_input("Number of Open Accounts", 0)
credit_cards = st.number_input("Number of Credit Cards", 0)
loan_amount = st.number_input("Loan Amount Requested", 0)
loan_tenure = st.number_input("Loan Tenure (Months)", 0)

interest_rate = st.number_input("Interest Rate", 0.0)
emi = st.number_input("EMI", 0)
emi_income_ratio = st.number_input("EMI to Income Ratio", 0.0)

credit_score = st.number_input("Credit Score", 300, 900, 650)
prev_defaults = st.number_input("Previous Defaults", 0)
delay_days = st.number_input("Payment Delay Days", 0)
credit_history = st.number_input("Credit History Years", 0)

inquiries = st.number_input("Recent Credit Inquiries", 0)
login_freq = st.number_input("App Login Frequency", 0)
doc_score = st.number_input("Document Verification Score", 0)

address_stability = st.number_input("Address Stability Years", 0)
job_stability = st.number_input("Job Stability Years", 0)

loan_purpose = st.selectbox(
    "Loan Purpose",
    ["Business", "Home Renovation", "Debt Consolidation", "Vehicle", "Education", "Wedding", "Travel", "Medical"]
)
online_application = st.selectbox("Online Application", ["Yes", "No"])
loan_default = st.selectbox("Has Defaulted Before", ["No", "Yes"])

# ============================================================
# OTHER PRODUCTS (BOOLEAN FEATURES)
# ============================================================

credit_card = st.selectbox("Has Credit Card", [0, 1])
insurance = st.selectbox("Has Insurance", [0, 1])
mutual_fund = st.selectbox("Has Mutual Fund", [0, 1])
fixed_deposit = st.selectbox("Has Fixed Deposit", [0, 1])
gold_loan = st.selectbox("Has Gold Loan", [0, 1])
vehicle_loan = st.selectbox("Has Vehicle Loan", [0, 1])
home_loan = st.selectbox("Has Home Loan", [0, 1])
bnpl = st.selectbox("Has BNPL", [0, 1])
overdraft = st.selectbox("Has Overdraft", [0, 1])

# ============================================================
# ENCODING SIMPLE CATEGORICALS
# ============================================================

# ============================================================
# FINAL INPUT VECTOR
# ============================================================

input_dict = {col: 0 for col in model_columns}
input_dict.update({
    "Age": age,
    "Monthly_Income": monthly_income,
    "Monthly_Expenses": monthly_expenses,
    "Savings_Balance": savings_balance,
    "Existing_Loan_Amount": existing_loan,
    "Credit_Card_Utilization": credit_util,
    "Debt_to_Income_Ratio": debt_income,
    "Number_of_Open_Accounts": open_accounts,
    "Number_of_Credit_Cards": credit_cards,
    "Loan_Amount_Requested": loan_amount,
    "Loan_Tenure_Months": loan_tenure,
    "Interest_Rate": interest_rate,
    "EMI": emi,
    "EMI_to_Income_Ratio": emi_income_ratio,
    "Credit_Score": credit_score,
    "Previous_Defaults": prev_defaults,
    "Payment_Delay_Days": delay_days,
    "Credit_History_Years": credit_history,
    "Recent_Credit_Inquiries": inquiries,
    "App_Login_Frequency": login_freq,
    "Document_Verification_Score": doc_score,
    "Address_Stability_Years": address_stability,
    "Job_Stability_Years": job_stability,
    "Has_Credit_Card": credit_card,
    "Has_Insurance": insurance,
    "Has_Mutual_Fund": mutual_fund,
    "Has_Fixed_Deposit": fixed_deposit,
    "Has_Gold_Loan": gold_loan,
    "Has_Vehicle_Loan": vehicle_loan,
    "Has_Home_Loan": home_loan,
    "Has_BNPL": bnpl,
    "Has_Overdraft": overdraft,
})

if gender == "Male":
    input_dict["Gender_Male"] = 1

if marital_status == "Married":
    input_dict["Marital_Status_Married"] = 1
elif marital_status == "Single":
    input_dict["Marital_Status_Single"] = 1

if education == "High School":
    input_dict["Education_Level_High School"] = 1
elif education == "Post Graduate":
    input_dict["Education_Level_Post Graduate"] = 1
elif education == "Professional":
    input_dict["Education_Level_Professional"] = 1

if employment == "Salaried":
    input_dict["Employment_Type_Salaried"] = 1
elif employment == "Self Employed":
    input_dict["Employment_Type_Self-employed"] = 1
elif employment == "Unemployed":
    input_dict["Employment_Type_Unemployed"] = 1

if city_tier == 2:
    input_dict["City_Tier_Tier 2"] = 1
elif city_tier == 3:
    input_dict["City_Tier_Tier 3"] = 1

loan_purpose_key = f"Loan_Purpose_{loan_purpose}"
if loan_purpose_key in input_dict:
    input_dict[loan_purpose_key] = 1

if online_application == "Yes":
    input_dict["Online_Application_Yes"] = 1

if loan_default == "Yes":
    input_dict["Loan_Default_Yes"] = 1

input_df = pd.DataFrame([input_dict], columns=model_columns)

# ============================================================
# PREDICTION
# ============================================================

if show_debug:
    st.sidebar.write("Model Expected Features:", model.n_features_in_)
    st.sidebar.write("Input Shape:", input_df.shape)
    st.sidebar.write("Number of Features Sent:", input_df.shape[1])

if st.button("Predict Loan Eligibility"):
    try:
        prediction = model.predict(input_df)

        if prediction[0] == 1:
            st.success("Result: Eligible for Personal Loan")
        else:
            st.error("Result: Not Eligible for Personal Loan")

    except Exception as e:
        st.error(f"Error: {e}")
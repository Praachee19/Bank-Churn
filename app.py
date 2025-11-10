import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# -------------------------------------------------------------------
# Load model and column structure
# -------------------------------------------------------------------
model = joblib.load("model_bank_churners_rfm.pkl")
model_columns = joblib.load("model_columns.pkl")

st.set_page_config(page_title="Customer Churn & RFM Dashboard", layout="wide")
st.title("🏦 Customer Churn & RFM Analytics Dashboard")

# -------------------------------------------------------------------
# Tabs
# -------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "🔮 Churn Prediction",
    "📊 RFM Control Panel",
    "📈 RFM Segmentation Dashboard"
])

# =========================================================
# TAB 1: CHURN PREDICTION
# =========================================================
with tab1:
    st.header("Customer Churn Prediction")
    st.write("Adjust the customer details below to estimate churn probability.")

    # Numeric inputs
    col1, col2, col3 = st.columns(3)
    with col1:
        customer_age = st.slider("Customer Age", 18, 90, 40)
        dependent_count = st.slider("Dependent Count", 0, 5, 1)
        months_on_book = st.slider("Months on Book (Tenure)", 6, 80, 36)
        total_relationship_count = st.slider("Total Relationship Count", 1, 6, 3)
        months_inactive = st.slider("Months Inactive (12 mo)", 0, 6, 2)
        contacts_12_mon = st.slider("Contacts Count (12 mo)", 0, 6, 2)

    with col2:
        credit_limit = st.slider("Credit Limit", 1000, 35000, 10000)
        revolving_bal = st.slider("Total Revolving Balance", 0, 3000, 500)
        avg_open_to_buy = st.slider("Avg Open To Buy", 0, 35000, 8000)
        amt_change_q4_q1 = st.slider("Total Amt Change (Q4–Q1)", 0.0, 5.0, 1.5)
        trans_amt = st.slider("Total Transaction Amount", 0, 20000, 4000)
        trans_ct = st.slider("Total Transaction Count", 0, 150, 40)

    with col3:
        ct_change_q4_q1 = st.slider("Total Count Change (Q4–Q1)", 0.0, 5.0, 1.5)
        util_ratio = st.slider("Avg Utilization Ratio", 0.0, 1.0, 0.3)
        recency = st.slider("Recency (Months Inactive)", 0, 12, 3)
        rfm_score = st.slider("RFM Score", 0, 10, 5)
        frequency = st.slider("Transaction Frequency", 0, 200, 50)
        monetary = st.slider("Monetary Value", 0, 50000, 10000)

    # Categorical inputs
    st.subheader("Demographic & RFM Attributes")
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        gender = st.selectbox("Gender", ["M", "F"])
    with c2:
        education = st.selectbox("Education Level",
                                 ["Uneducated", "High School", "College", "Graduate",
                                  "Doctorate", "Post-Graduate"])
    with c3:
        marital_status = st.selectbox("Marital Status", ["Single", "Married", "Divorced"])
    with c4:
        income_category = st.selectbox("Income Category",
                                       ["Less than $40K", "$40K - $60K", "$60K - $80K",
                                        "$80K - $120K", "$120K +"])

    c5, c6 = st.columns(2)
    with c5:
        card_category = st.selectbox("Card Category", ["Blue", "Silver", "Gold", "Platinum"])
    with c6:
        customer_value = st.selectbox("Customer Value",
                                      ["Bronze", "Silver", "Gold", "Platinum", "Diamond", "VIP"])

    # Build input DataFrame
    input_data = pd.DataFrame({
        "Customer_Age": [customer_age],
        "Dependent_count": [dependent_count],
        "Gender": [gender],
        "Education_Level": [education],
        "Marital_Status": [marital_status],
        "Income_Category": [income_category],
        "Card_Category": [card_category],
        "Months_on_book": [months_on_book],
        "Total_Relationship_Count": [total_relationship_count],
        "Months_Inactive_12_mon": [months_inactive],
        "Contacts_Count_12_mon": [contacts_12_mon],
        "Credit_Limit": [credit_limit],
        "Total_Revolving_Bal": [revolving_bal],
        "Avg_Open_To_Buy": [avg_open_to_buy],
        "Total_Amt_Chng_Q4_Q1": [amt_change_q4_q1],
        "Total_Trans_Amt": [trans_amt],
        "Total_Trans_Ct": [trans_ct],
        "Total_Ct_Chng_Q4_Q1": [ct_change_q4_q1],
        "Avg_Utilization_Ratio": [util_ratio],
        "Recency": [recency],
        "RFM_Score": [rfm_score],
        "Customer_Value": [customer_value],
        "Frequency": [frequency],
        "Monetary": [monetary],
    })

    st.write("### Input Summary")
    st.dataframe(input_data)

    # Prediction with aligned features
    if st.button("🔮 Predict Churn"):
        encoded = pd.get_dummies(input_data)
        encoded = encoded.reindex(columns=model_columns, fill_value=0)

        pred_prob = model.predict_proba(encoded)[:, 1][0]
        st.subheader(f"Predicted Churn Probability: **{pred_prob:.2%}**")
        if pred_prob > 0.5:
            st.error("⚠️ High churn risk detected.")
        else:
            st.success("✅ Low churn risk detected.")

# =========================================================
# TAB 2: RFM CONTROL PANEL
# =========================================================
with tab2:
    st.header("RFM Control Panel")

    uploaded_file = st.file_uploader("Upload your RFM dataset (CSV)", type=["csv"])
    if uploaded_file:
        data = pd.read_csv(uploaded_file)
        st.dataframe(data.head())

        st.sidebar.header("Adjust Filters")

        numeric_cols = [
            'Customer_Age', 'Dependent_count', 'Months_on_book', 'Total_Relationship_Count',
            'Months_Inactive_12_mon', 'Contacts_Count_12_mon', 'Credit_Limit',
            'Total_Revolving_Bal', 'Avg_Open_To_Buy', 'Total_Amt_Chng_Q4_Q1',
            'Total_Trans_Amt', 'Total_Trans_Ct', 'Total_Ct_Chng_Q4_Q1',
            'Avg_Utilization_Ratio', 'Recency', 'RFM_Score', 'Frequency', 'Monetary'
        ]

        filters = {}
        for col in numeric_cols:
            if col in data.columns:
                min_val, max_val, med_val = float(data[col].min()), float(data[col].max()), float(data[col].median())
                filters[col] = st.sidebar.slider(col, min_val, max_val, med_val)

        cat_cols = ['Gender', 'Education_Level', 'Marital_Status',
                    'Income_Category', 'Card_Category', 'Customer_Value']
        cat_filters = {}
        for col in cat_cols:
            if col in data.columns:
                cat_filters[col] = st.sidebar.multiselect(col, sorted(data[col].dropna().unique()),
                                                          default=sorted(data[col].dropna().unique()))

        filtered = data.copy()
        for col, val in filters.items():
            filtered = filtered[filtered[col] <= val]
        for col, vals in cat_filters.items():
            filtered = filtered[filtered[col].isin(vals)]

        st.subheader("Filtered Data")
        st.dataframe(filtered.head(20))

        st.subheader("Distribution of Customer Value")
        if 'Customer_Value' in filtered.columns:
            fig = px.histogram(filtered, x='Customer_Value', color='Gender', barmode='group')
            st.plotly_chart(fig, use_container_width=True)

# =========================================================
# TAB 3: RFM SEGMENTATION DASHBOARD
# =========================================================
with tab3:
    st.header("RFM Segmentation Dashboard")

    uploaded_file2 = st.file_uploader("Upload RFM Segmentation Data (CSV)", type=["csv"], key="seg_upload")
    if uploaded_file2:
        seg_data = pd.read_csv(uploaded_file2)
        st.dataframe(seg_data.head())

        col1, col2 = st.columns(2)
        with col1:
            if {'RFM_Score', 'Monetary', 'Customer_Value', 'Frequency'}.issubset(seg_data.columns):
                fig1 = px.scatter(seg_data, x='RFM_Score', y='Monetary',
                                  color='Customer_Value', size='Frequency',
                                  title='RFM Score vs Monetary by Customer Value')
                st.plotly_chart(fig1, use_container_width=True)

        with col2:
            if {'Recency', 'Frequency', 'Customer_Value', 'Monetary'}.issubset(seg_data.columns):
                fig2 = px.scatter(seg_data, x='Recency', y='Frequency',
                                  color='Customer_Value', size='Monetary',
                                  title='Recency vs Frequency by Customer Value')
                st.plotly_chart(fig2, use_container_width=True)

        st.subheader("Customer Value Distribution")
        if 'Customer_Value' in seg_data.columns:
            fig3 = px.pie(seg_data, names='Customer_Value', title='Customer Value Breakdown')
            st.plotly_chart(fig3, use_container_width=True)

st.markdown("---")
st.caption("Developed by Praachee Bhargava | AI-Driven Data Analytics")

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# -------------------------------------------------------------------
# Page setup
# -------------------------------------------------------------------
st.set_page_config(page_title="Customer Churn & RFM Dashboard", layout="wide")

st.title("Customer Churn & RFM Analytics Dashboard")
st.caption("One shared synthetic customer dataset powers churn prediction, RFM control and RFM segmentation.")

# -------------------------------------------------------------------
# Load model and column structure safely
# -------------------------------------------------------------------
try:
    model = joblib.load("model_bank_churners_rfm.pkl")
    model_columns = joblib.load("model_columns.pkl")
    model_ready = True
except Exception as e:
    model = None
    model_columns = None
    model_ready = False
    model_error = str(e)

# -------------------------------------------------------------------
# Shared Synthetic Customer Data
# Same data is used for:
# 1. Churn Prediction
# 2. RFM Control Panel
# 3. RFM Segmentation Dashboard
# -------------------------------------------------------------------
@st.cache_data
def generate_synthetic_customer_data(rows=1500):
    np.random.seed(42)

    gender = np.random.choice(["M", "F"], rows, p=[0.52, 0.48])

    education = np.random.choice(
        ["Uneducated", "High School", "College", "Graduate", "Doctorate", "Post-Graduate"],
        rows,
        p=[0.08, 0.24, 0.22, 0.34, 0.04, 0.08]
    )

    marital_status = np.random.choice(
        ["Single", "Married", "Divorced"],
        rows,
        p=[0.32, 0.56, 0.12]
    )

    income_category = np.random.choice(
        ["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +"],
        rows,
        p=[0.28, 0.24, 0.20, 0.18, 0.10]
    )

    card_category = np.random.choice(
        ["Blue", "Silver", "Gold", "Platinum"],
        rows,
        p=[0.70, 0.18, 0.09, 0.03]
    )

    customer_age = np.clip(np.random.normal(46, 11, rows).astype(int), 18, 90)

    dependent_count = np.random.choice(
        [0, 1, 2, 3, 4, 5],
        rows,
        p=[0.18, 0.25, 0.27, 0.18, 0.08, 0.04]
    )

    months_on_book = np.clip(np.random.normal(36, 10, rows).astype(int), 6, 80)

    total_relationship_count = np.random.choice(
        [1, 2, 3, 4, 5, 6],
        rows,
        p=[0.12, 0.18, 0.25, 0.22, 0.15, 0.08]
    )

    months_inactive = np.random.choice(
        [0, 1, 2, 3, 4, 5, 6],
        rows,
        p=[0.08, 0.16, 0.25, 0.22, 0.15, 0.09, 0.05]
    )

    contacts_12_mon = np.random.choice(
        [0, 1, 2, 3, 4, 5, 6],
        rows,
        p=[0.10, 0.18, 0.28, 0.22, 0.12, 0.07, 0.03]
    )

    credit_limit = np.clip(
        np.random.lognormal(mean=9.1, sigma=0.55, size=rows),
        1000,
        35000
    ).round(0)

    total_revolving_bal = np.clip(
        np.random.normal(1100, 700, rows),
        0,
        3000
    ).round(0)

    avg_open_to_buy = np.clip(credit_limit - total_revolving_bal, 0, 35000).round(0)

    total_amt_change = np.clip(
        np.random.normal(0.75, 0.25, rows),
        0.1,
        5.0
    ).round(2)

    total_ct_change = np.clip(
        np.random.normal(0.70, 0.22, rows),
        0.1,
        5.0
    ).round(2)

    avg_utilization_ratio = np.clip(
        total_revolving_bal / np.where(credit_limit == 0, 1, credit_limit),
        0,
        1
    ).round(2)

    # RFM fields
    recency = months_inactive

    frequency = np.random.poisson(lam=58, size=rows)
    frequency = np.clip(frequency, 1, 200)

    monetary = frequency * np.random.normal(95, 35, rows)
    monetary = np.clip(monetary, 500, 50000).round(0)

    total_trans_amt = monetary
    total_trans_ct = frequency

    df = pd.DataFrame({
        "Customer_ID": [f"CUST-{100000 + i}" for i in range(rows)],
        "Customer_Age": customer_age,
        "Dependent_count": dependent_count,
        "Gender": gender,
        "Education_Level": education,
        "Marital_Status": marital_status,
        "Income_Category": income_category,
        "Card_Category": card_category,
        "Months_on_book": months_on_book,
        "Total_Relationship_Count": total_relationship_count,
        "Months_Inactive_12_mon": months_inactive,
        "Contacts_Count_12_mon": contacts_12_mon,
        "Credit_Limit": credit_limit,
        "Total_Revolving_Bal": total_revolving_bal,
        "Avg_Open_To_Buy": avg_open_to_buy,
        "Total_Amt_Chng_Q4_Q1": total_amt_change,
        "Total_Trans_Amt": total_trans_amt,
        "Total_Trans_Ct": total_trans_ct,
        "Total_Ct_Chng_Q4_Q1": total_ct_change,
        "Avg_Utilization_Ratio": avg_utilization_ratio,
        "Recency": recency,
        "Frequency": frequency,
        "Monetary": monetary
    })

    # RFM scoring
    df["R_Score"] = 6 - pd.qcut(
        df["Recency"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    df["F_Score"] = pd.qcut(
        df["Frequency"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    df["M_Score"] = pd.qcut(
        df["Monetary"].rank(method="first"),
        5,
        labels=[1, 2, 3, 4, 5]
    ).astype(int)

    df["RFM_Raw_Score"] = df["R_Score"] + df["F_Score"] + df["M_Score"]

    # Scale RFM score to 1 to 10 because your churn screen uses 0 to 10
    df["RFM_Score"] = np.round(
        1 + ((df["RFM_Raw_Score"] - 3) / 12) * 9
    ).astype(int)

    def assign_customer_value(score):
        if score >= 9:
            return "VIP"
        elif score >= 8:
            return "Diamond"
        elif score >= 7:
            return "Platinum"
        elif score >= 5:
            return "Gold"
        elif score >= 3:
            return "Silver"
        else:
            return "Bronze"

    df["Customer_Value"] = df["RFM_Score"].apply(assign_customer_value)

    df["Churn_Risk_Level"] = np.where(
        (df["Recency"] >= 4) & (df["Frequency"] < 45) & (df["RFM_Score"] <= 5),
        "High Risk",
        np.where(
            (df["Recency"] >= 3) | (df["RFM_Score"] <= 6),
            "Medium Risk",
            "Low Risk"
        )
    )

    return df


# This is the single shared dataset used across the app
customer_data = generate_synthetic_customer_data()

# -------------------------------------------------------------------
# Helper function
# -------------------------------------------------------------------
def safe_index(options, value):
    if value in options:
        return options.index(value)
    return 0


# -------------------------------------------------------------------
# Tabs
# -------------------------------------------------------------------
tab1, tab2, tab3 = st.tabs([
    "Churn Prediction",
    "RFM Control Panel",
    "RFM Segmentation Dashboard"
])

# =========================================================
# TAB 1: CHURN PREDICTION
# =========================================================
with tab1:
    st.header("Customer Churn Prediction")
    st.write("Select a synthetic customer or adjust the values manually.")

    if not model_ready:
        st.warning("Model files were not found. Add model_bank_churners_rfm.pkl and model_columns.pkl to enable model prediction.")
        st.caption(f"Model loading issue: {model_error}")

    selected_customer_id = st.selectbox(
        "Select Demo Customer",
        customer_data["Customer_ID"].tolist()
    )

    selected_customer = customer_data[
        customer_data["Customer_ID"] == selected_customer_id
    ].iloc[0]

    col1, col2, col3 = st.columns(3)

    with col1:
        customer_age = st.slider("Customer Age", 18, 90, int(selected_customer["Customer_Age"]))
        dependent_count = st.slider("Dependent Count", 0, 5, int(selected_customer["Dependent_count"]))
        months_on_book = st.slider("Months on Book Tenure", 6, 80, int(selected_customer["Months_on_book"]))
        total_relationship_count = st.slider("Total Relationship Count", 1, 6, int(selected_customer["Total_Relationship_Count"]))
        months_inactive = st.slider("Months Inactive 12 mo", 0, 6, int(selected_customer["Months_Inactive_12_mon"]))
        contacts_12_mon = st.slider("Contacts Count 12 mo", 0, 6, int(selected_customer["Contacts_Count_12_mon"]))

    with col2:
        credit_limit = st.slider("Credit Limit", 1000, 35000, int(selected_customer["Credit_Limit"]))
        revolving_bal = st.slider("Total Revolving Balance", 0, 3000, int(selected_customer["Total_Revolving_Bal"]))
        avg_open_to_buy = st.slider("Avg Open To Buy", 0, 35000, int(selected_customer["Avg_Open_To_Buy"]))
        amt_change_q4_q1 = st.slider("Total Amt Change Q4-Q1", 0.0, 5.0, float(selected_customer["Total_Amt_Chng_Q4_Q1"]))
        trans_amt = st.slider("Total Transaction Amount", 0, 50000, int(selected_customer["Total_Trans_Amt"]))
        trans_ct = st.slider("Total Transaction Count", 0, 200, int(selected_customer["Total_Trans_Ct"]))

    with col3:
        ct_change_q4_q1 = st.slider("Total Count Change Q4-Q1", 0.0, 5.0, float(selected_customer["Total_Ct_Chng_Q4_Q1"]))
        util_ratio = st.slider("Avg Utilization Ratio", 0.0, 1.0, float(selected_customer["Avg_Utilization_Ratio"]))
        recency = st.slider("Recency Months Inactive", 0, 12, int(selected_customer["Recency"]))
        rfm_score = st.slider("RFM Score", 0, 10, int(selected_customer["RFM_Score"]))
        frequency = st.slider("Transaction Frequency", 0, 200, int(selected_customer["Frequency"]))
        monetary = st.slider("Monetary Value", 0, 50000, int(selected_customer["Monetary"]))

    st.subheader("Demographic and RFM Attributes")

    c1, c2, c3, c4 = st.columns(4)

    gender_options = ["M", "F"]
    education_options = ["Uneducated", "High School", "College", "Graduate", "Doctorate", "Post-Graduate"]
    marital_options = ["Single", "Married", "Divorced"]
    income_options = ["Less than $40K", "$40K - $60K", "$60K - $80K", "$80K - $120K", "$120K +"]
    card_options = ["Blue", "Silver", "Gold", "Platinum"]
    value_options = ["Bronze", "Silver", "Gold", "Platinum", "Diamond", "VIP"]

    with c1:
        gender = st.selectbox(
            "Gender",
            gender_options,
            index=safe_index(gender_options, selected_customer["Gender"])
        )

    with c2:
        education = st.selectbox(
            "Education Level",
            education_options,
            index=safe_index(education_options, selected_customer["Education_Level"])
        )

    with c3:
        marital_status = st.selectbox(
            "Marital Status",
            marital_options,
            index=safe_index(marital_options, selected_customer["Marital_Status"])
        )

    with c4:
        income_category = st.selectbox(
            "Income Category",
            income_options,
            index=safe_index(income_options, selected_customer["Income_Category"])
        )

    c5, c6 = st.columns(2)

    with c5:
        card_category = st.selectbox(
            "Card Category",
            card_options,
            index=safe_index(card_options, selected_customer["Card_Category"])
        )

    with c6:
        customer_value = st.selectbox(
            "Customer Value",
            value_options,
            index=safe_index(value_options, selected_customer["Customer_Value"])
        )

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
    st.dataframe(input_data, use_container_width=True)

    if st.button("Predict Churn"):
        if not model_ready:
            st.error("Prediction cannot run because the model files are missing.")
        else:
            encoded = pd.get_dummies(input_data)
            encoded = encoded.reindex(columns=model_columns, fill_value=0)

            pred_prob = model.predict_proba(encoded)[:, 1][0]

            st.subheader(f"Predicted Churn Probability: {pred_prob:.2%}")

            if pred_prob > 0.5:
                st.error("High churn risk detected.")
            else:
                st.success("Low churn risk detected.")

# =========================================================
# TAB 2: RFM CONTROL PANEL
# =========================================================
with tab2:
    st.header("RFM Control Panel")
    st.info("Using the same synthetic customer data used in churn prediction.")

    uploaded_file = st.file_uploader(
        "Upload your RFM dataset CSV. Leave blank to use the same synthetic churn data.",
        type=["csv"],
        key="control_upload"
    )

    if uploaded_file:
        data = pd.read_csv(uploaded_file)
        st.success("Uploaded RFM data is being used.")
    else:
        data = customer_data.copy()

    st.subheader("Data Preview")
    st.dataframe(data.head(20), use_container_width=True)

    st.sidebar.header("RFM Control Filters")

    numeric_cols = [
        "Customer_Age", "Dependent_count", "Months_on_book", "Total_Relationship_Count",
        "Months_Inactive_12_mon", "Contacts_Count_12_mon", "Credit_Limit",
        "Total_Revolving_Bal", "Avg_Open_To_Buy", "Total_Amt_Chng_Q4_Q1",
        "Total_Trans_Amt", "Total_Trans_Ct", "Total_Ct_Chng_Q4_Q1",
        "Avg_Utilization_Ratio", "Recency", "RFM_Score", "Frequency", "Monetary"
    ]

    cat_cols = [
        "Gender", "Education_Level", "Marital_Status",
        "Income_Category", "Card_Category", "Customer_Value", "Churn_Risk_Level"
    ]

    filtered = data.copy()

    for col in numeric_cols:
        if col in filtered.columns:
            min_val = float(filtered[col].min())
            max_val = float(filtered[col].max())

            if min_val < max_val:
                selected_range = st.sidebar.slider(
                    col,
                    min_value=min_val,
                    max_value=max_val,
                    value=(min_val, max_val),
                    key=f"control_{col}"
                )

                filtered = filtered[
                    (filtered[col] >= selected_range[0]) &
                    (filtered[col] <= selected_range[1])
                ]

    for col in cat_cols:
        if col in filtered.columns:
            options = sorted(filtered[col].dropna().unique())

            selected_values = st.sidebar.multiselect(
                col,
                options,
                default=options,
                key=f"control_cat_{col}"
            )

            filtered = filtered[filtered[col].isin(selected_values)]

    st.subheader("Filtered Data")
    st.dataframe(filtered.head(50), use_container_width=True)

    total_customers = filtered.shape[0]
    avg_recency = filtered["Recency"].mean() if "Recency" in filtered.columns else 0
    avg_frequency = filtered["Frequency"].mean() if "Frequency" in filtered.columns else 0
    total_monetary = filtered["Monetary"].sum() if "Monetary" in filtered.columns else 0

    k1, k2, k3, k4 = st.columns(4)

    k1.metric("Customers", f"{total_customers:,}")
    k2.metric("Avg Recency", f"{avg_recency:.1f}")
    k3.metric("Avg Frequency", f"{avg_frequency:.1f}")
    k4.metric("Total Monetary Value", f"${total_monetary:,.0f}")

    col1, col2 = st.columns(2)

    with col1:
        if "Customer_Value" in filtered.columns:
            fig = px.histogram(
                filtered,
                x="Customer_Value",
                color="Gender" if "Gender" in filtered.columns else None,
                barmode="group",
                title="Customer Value Distribution"
            )
            st.plotly_chart(fig, use_container_width=True)

    with col2:
        if "Churn_Risk_Level" in filtered.columns:
            fig = px.histogram(
                filtered,
                x="Churn_Risk_Level",
                color="Customer_Value" if "Customer_Value" in filtered.columns else None,
                barmode="group",
                title="Churn Risk by Customer Value"
            )
            st.plotly_chart(fig, use_container_width=True)

# =========================================================
# TAB 3: RFM SEGMENTATION DASHBOARD
# =========================================================
with tab3:
    st.header("RFM Segmentation Dashboard")
    st.info("Using the same synthetic customer data used in churn prediction.")

    uploaded_file2 = st.file_uploader(
        "Upload RFM Segmentation Data CSV. Leave blank to use the same synthetic churn data.",
        type=["csv"],
        key="seg_upload"
    )

    if uploaded_file2:
        seg_data = pd.read_csv(uploaded_file2)
        st.success("Uploaded segmentation data is being used.")
    else:
        seg_data = customer_data.copy()

    st.subheader("Segmentation Data Preview")
    st.dataframe(seg_data.head(20), use_container_width=True)

    if "Customer_Value" in seg_data.columns:
        segment_options = sorted(seg_data["Customer_Value"].dropna().unique())
        selected_segments = st.multiselect(
            "Select Customer Segments",
            segment_options,
            default=segment_options
        )
        seg_data = seg_data[seg_data["Customer_Value"].isin(selected_segments)]

    col1, col2 = st.columns(2)

    with col1:
        if {"RFM_Score", "Monetary", "Customer_Value", "Frequency"}.issubset(seg_data.columns):
            fig1 = px.scatter(
                seg_data,
                x="RFM_Score",
                y="Monetary",
                color="Customer_Value",
                size="Frequency",
                hover_data=["Customer_ID", "Recency", "Frequency", "Monetary"],
                title="RFM Score vs Monetary by Customer Value"
            )
            st.plotly_chart(fig1, use_container_width=True)

    with col2:
        if {"Recency", "Frequency", "Customer_Value", "Monetary"}.issubset(seg_data.columns):
            fig2 = px.scatter(
                seg_data,
                x="Recency",
                y="Frequency",
                color="Customer_Value",
                size="Monetary",
                hover_data=["Customer_ID", "RFM_Score", "Monetary"],
                title="Recency vs Frequency by Customer Value"
            )
            st.plotly_chart(fig2, use_container_width=True)

    col3, col4 = st.columns(2)

    with col3:
        if "Customer_Value" in seg_data.columns:
            fig3 = px.pie(
                seg_data,
                names="Customer_Value",
                title="Customer Value Breakdown"
            )
            st.plotly_chart(fig3, use_container_width=True)

    with col4:
        if {"Customer_Value", "Monetary"}.issubset(seg_data.columns):
            avg_monetary = seg_data.groupby("Customer_Value", as_index=False)["Monetary"].mean()

            fig4 = px.bar(
                avg_monetary,
                x="Customer_Value",
                y="Monetary",
                title="Average Monetary Value by Segment"
            )
            st.plotly_chart(fig4, use_container_width=True)

    st.subheader("Segment Summary")

    if {"Customer_Value", "Recency", "Frequency", "Monetary", "RFM_Score"}.issubset(seg_data.columns):
        segment_summary = seg_data.groupby("Customer_Value").agg(
            Customers=("Customer_ID", "count"),
            Avg_Recency=("Recency", "mean"),
            Avg_Frequency=("Frequency", "mean"),
            Avg_Monetary=("Monetary", "mean"),
            Avg_RFM_Score=("RFM_Score", "mean")
        ).reset_index()

        st.dataframe(segment_summary, use_container_width=True)

st.markdown("---")
st.caption("Developed by Praachee Bhargava | AI-Driven Data Analytics")

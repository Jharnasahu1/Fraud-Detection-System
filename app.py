import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

@st.cache_resource
def load_model():
    model = joblib.load("fraud_model.pkl")
    scaler = joblib.load("scaler.pkl")
    encoders = joblib.load("encoders.pkl")
    return model, scaler, encoders

model, scaler, encoders = load_model()

st.title("💳 Fraud Detection System with Filters & Advanced Analytics")
uploaded_file = st.file_uploader("📁 Upload CSV File", type=["csv"])

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("📌 Uploaded Data Preview")
    st.dataframe(df.head())

    # ----------------------------------------------------------
    #               🔹 SIDEBAR FILTERS SECTION
    # ----------------------------------------------------------
    st.sidebar.header("🔍 Filters")

    # Filter 1: Transaction Type
    if "type" in df.columns:
        type_options = df["type"].unique().tolist()
        selected_types = st.sidebar.multiselect("Transaction Type", type_options, default=type_options)
    else:
        selected_types = None

    # Filter 2: Amount Range
    if "amount" in df.columns:
        min_amt, max_amt = df["amount"].min(), df["amount"].max()
        amt_range = st.sidebar.slider("Amount Range", float(min_amt), float(max_amt), (float(min_amt), float(max_amt)))
    else:
        amt_range = None

    # Filter 3: Search Sender or Receiver
    sender_search = st.sidebar.text_input("Search Sender Name (nameOrig)")
    receiver_search = st.sidebar.text_input("Search Receiver Name (nameDest)")

    # ----------------------------------------------------------
    #                   🔹 PRE-PREDICTION VISUALS
    # ----------------------------------------------------------
    st.subheader("📊 Pre-Prediction Analytics")

    if "type" in df.columns:
        fig = px.histogram(df, x="type", title="Transaction Type Distribution")
        st.plotly_chart(fig, use_container_width=True)

    if "amount" in df.columns:
        fig = px.histogram(df, x="amount", nbins=40, title="Transaction Amount Distribution")
        st.plotly_chart(fig, use_container_width=True)

    # ----------------------------------------------------------
    #                🔹 PREDICTION PROCESSING
    # ----------------------------------------------------------
    cat_cols = ["type", "nameOrig", "nameDest"]

    for col in cat_cols:
        if col in df.columns:
            df[col] = encoders[col].transform(df[col])
        else:
            st.error(f"Missing column: {col}")
            st.stop()

    if "isFraud" in df.columns:
        df_predict = df.drop("isFraud", axis=1)
    else:
        df_predict = df.copy()

    df_scaled = scaler.transform(df_predict)
    df["Fraud_Prediction"] = model.predict(df_scaled)
    df["Fraud_Probability"] = model.predict_proba(df_scaled)[:, 1]

    st.subheader("🟩 Prediction Results")
    st.dataframe(df.head())

    # ----------------------------------------------------------
    #                   🔹 APPLY FILTERS
    # ----------------------------------------------------------
    filtered_df = df.copy()

    # Filter 1: Type
    if selected_types:
        filtered_df = filtered_df[filtered_df["type"].isin(encoders["type"].transform(selected_types))]

    # Filter 2: Amount
    if amt_range:
        filtered_df = filtered_df[(filtered_df["amount"] >= amt_range[0]) & (filtered_df["amount"] <= amt_range[1])]

    # Filter 3: Search
    if sender_search:
        filtered_df = filtered_df[filtered_df["nameOrig"].astype(str).str.contains(sender_search, case=False)]

    if receiver_search:
        filtered_df = filtered_df[filtered_df["nameDest"].astype(str).str.contains(receiver_search, case=False)]

    st.subheader("🔎 Filtered Results")
    st.dataframe(filtered_df)

    # ----------------------------------------------------------
    #             🔹 POST-PREDICTION VISUALIZATIONS
    # ----------------------------------------------------------
    st.subheader("📊 Fraud Analytics After Prediction")

    # Fraud Count
    fraud_count = filtered_df["Fraud_Prediction"].value_counts().reset_index()
    fraud_count.columns = ["Class", "Count"]
    fraud_count["Class"] = fraud_count["Class"].map({0: "Non-Fraud", 1: "Fraud"})

    fig = px.bar(
        fraud_count,
        x="Class",
        y="Count",
        color="Class",
        title="Fraud vs Non-Fraud Count",
        text="Count"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Fraud Probability Histogram
    fig = px.histogram(
        filtered_df,
        x="Fraud_Probability",
        nbins=40,
        title="Fraud Probability Distribution"
    )
    st.plotly_chart(fig, use_container_width=True)

    # Feature Importance
    try:
        importance = model.feature_importances_
        feat_df = pd.DataFrame({
            "Feature": df_predict.columns,
            "Importance": importance
        }).sort_values(by="Importance", ascending=False).head(10)

        fig = px.bar(
            feat_df,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Top 10 Important Features"
        )
        st.plotly_chart(fig, use_container_width=True)

    except:
        st.info("Feature importance not supported for this model.")

    # Download
    csv = filtered_df.to_csv(index=False).encode("utf-8")
    st.download_button("⬇ Download Filtered Results", csv, "filtered_results.csv", "text/csv")

    st.success("✔ Dashboard Ready with Filters!")






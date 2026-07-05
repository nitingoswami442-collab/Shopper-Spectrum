import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Shopper Spectrum",
    page_icon="🛒",
    layout="wide"
)

# ---------------- LOAD DATA ---------------- #

df = pd.read_csv("cleaned_online_retail.csv")

df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])

df["TotalAmount"] = df["Quantity"] * df["UnitPrice"]

similarity_df = joblib.load("similarity_model.pkl")
kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

# ---------------- SIDEBAR ---------------- #

st.sidebar.title("🛒 Shopper Spectrum")

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📊 Dashboard",
        "🛍 Product Recommendation",
        "👤 Customer Segmentation"
    ]
)

# ---------------- HOME PAGE ---------------- #

if page == "🏠 Home":

    st.title("🛒 Shopper Spectrum")

    st.subheader(
        "Customer Segmentation & Product Recommendation System"
    )

    st.markdown("---")

    st.write("""
This project analyses customer purchase behaviour using
Machine Learning.

### Features

✅ Customer Segmentation using RFM Analysis

✅ K-Means Clustering

✅ Product Recommendation System

✅ Interactive Dashboard

✅ Data Visualisation

### Technologies Used

- Python
- Pandas
- Scikit-Learn
- Streamlit
- Plotly
- Machine Learning
""")

    st.markdown("---")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Customers",
        df["CustomerID"].nunique()
    )

    col2.metric(
        "Products",
        df["Description"].nunique()
    )

    col3.metric(
        "Transactions",
        df["InvoiceNo"].nunique()
    )

    revenue = df["TotalAmount"].sum()

    col4.metric(
        "Revenue",
        f"£{revenue:,.0f}"
    )

    # ---------------- DASHBOARD ---------------- #

elif page == "📊 Dashboard":

    st.title("📊 Interactive Dashboard")

    st.markdown("### Business Insights")

    # KPI Cards
    col1, col2, col3, col4 = st.columns(4)

    total_customers = df["CustomerID"].nunique()
    total_products = df["Description"].nunique()
    total_transactions = df["InvoiceNo"].nunique()
    total_revenue = df["TotalAmount"].sum()

    col1.metric("Customers", f"{total_customers:,}")
    col2.metric("Products", f"{total_products:,}")
    col3.metric("Transactions", f"{total_transactions:,}")
    col4.metric("Revenue", f"£{total_revenue:,.2f}")

    st.markdown("---")

    # ---------------- Top Products ---------------- #

    st.subheader("🏆 Top 10 Products by Sales")

    top_products = (
        df.groupby("Description")["Quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig = px.bar(
        top_products,
        x="Quantity",
        y="Description",
        orientation="h",
        title="Top 10 Selling Products"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ---------------- Country Revenue ---------------- #

    st.subheader("🌍 Top 10 Countries by Revenue")

    country_sales = (
        df.groupby("Country")["TotalAmount"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig = px.bar(
        country_sales,
        x="Country",
        y="TotalAmount",
        color="TotalAmount",
        title="Revenue by Country"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ---------------- Monthly Sales ---------------- #

    st.subheader("📈 Monthly Sales Trend")

    df["Month"] = df["InvoiceDate"].dt.to_period("M").astype(str)

    monthly_sales = (
        df.groupby("Month")["TotalAmount"]
        .sum()
        .reset_index()
    )

    fig = px.line(
        monthly_sales,
        x="Month",
        y="TotalAmount",
        markers=True,
        title="Monthly Revenue Trend"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ---------------- Customer Distribution ---------------- #

    st.subheader("🌎 Customer Distribution")

    customer_country = (
        df.groupby("Country")["CustomerID"]
        .nunique()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    fig = px.pie(
        customer_country,
        values="CustomerID",
        names="Country",
        title="Customers by Country"
    )

    st.plotly_chart(fig, use_container_width=True)

    # ---------------- PRODUCT RECOMMENDATION ---------------- #

elif page == "🛍 Product Recommendation":

    st.title("🛍 Product Recommendation System")

    st.write(
        "Select a product below to get the Top 5 similar product recommendations."
    )

    # Product List
    product_list = sorted(similarity_df.index.tolist())

    selected_product = st.selectbox(
        "Select Product",
        product_list
    )

    # Recommendation Function
    def recommend_products(product_name, top_n=5):

        recommendations = (
            similarity_df[product_name]
            .sort_values(ascending=False)
            .iloc[1:top_n+1]
        )

        return recommendations

    if st.button("🎁 Get Recommendations"):

        recommendations = recommend_products(selected_product)

        st.success(f"Top 5 recommendations for **{selected_product}**")

        for i, product in enumerate(recommendations.index, start=1):

            st.markdown(
                f"""
                **{i}. {product}**
                """
            )

    st.markdown("---")

    st.info(
        "Recommendations are generated using Item-Based Collaborative Filtering and Cosine Similarity."
    )

    # ---------------- CUSTOMER SEGMENTATION ---------------- #

elif page == "👤 Customer Segmentation":

    st.title("👤 Customer Segmentation")

    st.write(
        "Enter Recency, Frequency and Monetary values to predict the customer segment."
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        recency = st.number_input(
            "Recency (Days)",
            min_value=0,
            value=30
        )

    with col2:
        frequency = st.number_input(
            "Frequency",
            min_value=1,
            value=5
        )

    with col3:
        monetary = st.number_input(
            "Monetary (£)",
            min_value=0.0,
            value=100.0
        )

    if st.button("🔍 Predict Customer Segment"):

        data = np.array([[recency, frequency, monetary]])

        scaled_data = scaler.transform(data)

        cluster = kmeans.predict(scaled_data)[0]

        # IMPORTANT:
        # Change these labels according to your cluster profile if needed.
        segment_names = {
            0: "⭐ High-Value Customer",
            1: "🟢 Regular Customer",
            2: "🟡 Occasional Customer",
            3: "🔴 At-Risk Customer"
        }

        prediction = segment_names.get(cluster, "Unknown")

        st.success(f"Predicted Segment: {prediction}")

        if cluster == 0:
            st.info(
                "These customers purchase frequently, spend more money and are highly valuable."
            )

        elif cluster == 1:
            st.info(
                "These customers purchase regularly and contribute consistently."
            )

        elif cluster == 2:
            st.warning(
                "These customers purchase occasionally and may need promotional offers."
            )

        elif cluster == 3:
            st.error(
                "These customers have not purchased recently and are at risk of churning."
            )

    st.markdown("---")

    st.caption(
        "Prediction is based on the K-Means model trained using RFM Analysis."
    )
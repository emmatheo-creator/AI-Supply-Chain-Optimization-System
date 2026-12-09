# ============================================================
# AI-Based Supply Chain Demand Forecasting, Inventory and Transportation Cost Optimization System
# Academic Research Dashboard
# ============================================================

# 1. IMPORT LIBRARIES

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
from pathlib import Path

from statsmodels.tsa.arima.model import ARIMA
from sklearn.metrics import mean_absolute_error, mean_squared_error


# ============================================================
# 2. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="AI Supply Chain Research Dashboard",
    page_icon="📦",
    layout="wide"
)

st.markdown("""
<style>
[data-testid="stMetricValue"] {
    font-size: 1.7rem !important;
    white-space: nowrap !important;
    overflow: visible !important;
    text-overflow: clip !important;
}

.stApp {
    background-color: #E8F3E9;
}

[data-testid="stSidebar"] {
    background-color: #DCEBDD;
}

[data-testid="stMetric"] {
    background-color: #FFFFFF;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 2px 8px rgba(0,0,0,0.06);
}

/* Main title */
h1 {
    color: #102A43;
    font-weight: 800;
    letter-spacing: -1px;
}

/* Section headings */
h2, h3 {
    color: #173B57;
    font-weight: 700;
}

/* KPI cards */
[data-testid="stMetric"] {
    background: #FFFFFF;
    border: 1px solid #E1E8F0;
    padding: 20px;
    border-radius: 12px;
    box-shadow: 0 3px 10px rgba(16, 42, 67, 0.06);
}

/* KPI labels */
[data-testid="stMetricLabel"] {
    color: #627D98;
    font-weight: 600;
}

/* KPI values */
[data-testid="stMetricValue"] {
    color: #087E8B;
    font-weight: 750;
}

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #EAF0F6;
}

/* Sidebar heading */
[data-testid="stSidebar"] h2 {
    color: #102A43;
}

/* Dataframes */
[data-testid="stDataFrame"] {
    border: 1px solid #E1E8F0;
    border-radius: 10px;
}

/* Dividers */
hr {
    border-color: #D9E2EC;
}

/* Captions */
.stCaption {
    color: #627D98;
}
/* Sidebar background like Customer Churn */
[data-testid="stSidebar"] {
    background-color: #F8F9FA !important;
    border-right: 1px solid #E1E8F0;
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3 {
    color: #263238 !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: #263238 !important;
}
</style>
""", unsafe_allow_html=True)


st.title(
    "AI-Based Supply Chain Demand Forecasting, "
    "Inventory and Transportation Cost Optimization System"
)

st.caption(
    "Academic Research Dashboard | Demand Forecasting | "
    "Inventory Optimization | Transportation | Cost Optimization"
)


# ============================================================
# 3. LOAD DATASET
# ============================================================

@st.cache_data
def load_data():

    file_path = Path("data/processed/supply_chain_cleaned.csv")

    data = pd.read_csv(file_path)

    data["order date (DateOrders)"] = pd.to_datetime(
        data["order date (DateOrders)"],
        errors="coerce"
    )

    data["shipping date (DateOrders)"] = pd.to_datetime(
        data["shipping date (DateOrders)"],
        errors="coerce"
    )

    return data


try:

    df = load_data()

except FileNotFoundError:

    st.error(
        "Dataset not found. Check your project folder structure."
    )

    st.stop()


# =====================================================
# 4. SIDEBAR
# =====================================================

st.sidebar.title("📦 Supply Chain Analytics")

st.sidebar.write(
    "AI-Based Supply Chain Demand Forecasting, "
    "Inventory and Transportation Cost Optimization"
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Dashboard Sections",
    [
        "Supply Chain Overview",
        "Demand Forecasting",
        "Inventory Optimization",
        "Transportation Performance Analysis",
        "Cost Optimization",
        "Research Findings & Conclusion"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Data Source: DataCo Smart Supply Chain Dataset"
)

st.sidebar.divider()

st.sidebar.header("Research Filters")

markets = ["All"] + sorted(
    df["Market"].dropna().unique().tolist()
)

selected_market = st.sidebar.selectbox(
    "Select Market",
    markets
)

shipping_modes = ["All"] + sorted(
    df["Shipping Mode"].dropna().unique().tolist()
)

selected_shipping = st.sidebar.selectbox(
    "Select Shipping Mode",
    shipping_modes
)

filtered_df = df.copy()

if selected_market != "All":
    filtered_df = filtered_df[
        filtered_df["Market"] == selected_market
    ]

if selected_shipping != "All":
    filtered_df = filtered_df[
        filtered_df["Shipping Mode"] == selected_shipping
    ]


# ============================================================
# 5. KEY PERFORMANCE INDICATORS
# ============================================================

total_records = len(filtered_df)

total_sales = filtered_df["Sales"].sum()

total_profit = filtered_df["Order Profit Per Order"].sum()

profit_margin = (
    total_profit / total_sales * 100
    if total_sales != 0 else 0
)

st.header("Research Performance Overview")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Order Records", f"{total_records:,}")

col2.metric("Total Sales", f"{total_sales:,.2f}")

col3.metric("Total Profit", f"{total_profit:,.2f}")

col4.metric("Profit Margin", f"{profit_margin:.2f}%")

st.divider()


# ============================================================
# 6. SUPPLY CHAIN DEMAND ANALYSIS
# ============================================================

st.header("1. Supply Chain Demand Analysis")

monthly_demand = (
    filtered_df
    .dropna(subset=["order date (DateOrders)"])
    .set_index("order date (DateOrders)")
    .resample("MS")["Order Item Quantity"]
    .sum()
    .reset_index()
)

monthly_demand.columns = ["Month", "Demand"]

fig_monthly = px.line(
    monthly_demand,
    x="Month",
    y="Demand",
    markers=True,
    title="Monthly Product Demand"
)

fig_monthly.update_layout(
    template="plotly_white",
    paper_bgcolor="white",
    plot_bgcolor="white",
    font=dict(
        family="Arial",
        size=13,
        color="#334155"
    ),
    title=dict(
        text="Monthly Product Demand",
        font=dict(size=20, color="#0F172A")
    ),
    margin=dict(l=30, r=30, t=60, b=40),
    hovermode="x unified"
)

fig_monthly.update_traces(
    line=dict(color="#087E8B", width=3),
    marker=dict(size=7)
)

st.plotly_chart(
    fig_monthly,
    use_container_width=True,
    key="monthly_demand_chart"
)

top_products = (
    filtered_df.groupby("Product Name")["Order Item Quantity"]
    .sum()
    .nlargest(10)
    .reset_index()
)

fig_products = px.bar(
    top_products.sort_values("Order Item Quantity"),
    x="Order Item Quantity",
    y="Product Name",
    orientation="h",
    text="Order Item Quantity",
    title="Top 10 Products by Demand",
    color_discrete_sequence=["#148A83"]
)

fig_products.update_traces(
    texttemplate="%{text:,.0f}",
    textposition="outside",
    cliponaxis=False
)

fig_products.update_layout(
    height=550,
    plot_bgcolor="white",
    paper_bgcolor="white",
    font=dict(family="Arial", size=13, color="#334155"),
    title=dict(font=dict(size=20, color="#1E293B")),
    xaxis_title="Order Item Quantity",
    yaxis_title="",
    xaxis=dict(showgrid=True, gridcolor="#E5E7EB"),
    yaxis=dict(automargin=True, categoryorder="total ascending"),
    margin=dict(l=20, r=80, t=70, b=50)
)

st.plotly_chart(
    fig_products,
    use_container_width=True,
    key="top_products_chart"
)


# ============================================================
# 7. DEMAND FORECASTING
# ARIMA (1,1,1)
# Stable period: January 2015 - September 2017
# ============================================================

st.header("2. Demand Forecasting")

st.write(
    "The ARIMA model uses stable historical demand data "
    "from January 2015 to September 2017. The first 27 months "
    "are used for training and the last 6 months for testing."
)

try:

    # Use the stable demand period
    stable_demand = monthly_demand[
        monthly_demand["Month"] <= pd.Timestamp("2017-09-01")
    ].copy()

    demand_series = (
        stable_demand
        .set_index("Month")["Demand"]
        .asfreq("MS")
        .fillna(0)
    )

    if len(demand_series) >= 12:

        # Split data into training and testing
        train = demand_series.iloc[:-6]

        test = demand_series.iloc[-6:]

        # Train ARIMA model
        test_model = ARIMA(
            train,
            order=(1, 1, 1)
        )

        test_fit = test_model.fit()

        # Predict testing period
        predictions = test_fit.forecast(steps=6)

        # Evaluate model
        mae = mean_absolute_error(
            test,
            predictions
        )

        rmse = np.sqrt(
            mean_squared_error(test, predictions)
        )

        col1, col2 = st.columns(2)

        col1.metric(
            "ARIMA MAE",
            f"{mae:,.2f}"
        )

        col2.metric(
            "ARIMA RMSE",
            f"{rmse:,.2f}"
        )

        # Actual vs predicted comparison
        comparison = pd.DataFrame({
            "Month": test.index,
            "Actual Demand": test.values,
            "Predicted Demand": predictions.values
        })

        fig_evaluation = px.line(
            comparison,
            x="Month",
            y=["Actual Demand", "Predicted Demand"],
            markers=True,
            title="Actual vs Predicted Demand - Test Period"
        )

        st.plotly_chart(
            fig_evaluation,
            use_container_width=True,
            key="forecast_evaluation_chart"
        )

        st.subheader("Forecast Model Evaluation Results")

        st.dataframe(
            comparison.round(2),
            use_container_width=True
        )

        # Train final model using all stable observations
        final_model = ARIMA(
            demand_series,
            order=(1, 1, 1)
        )

        final_fit = final_model.fit()

        # Forecast next six months
        future_forecast = final_fit.forecast(
            steps=6
        )

        forecast_df = pd.DataFrame({
            "Month": pd.date_range(
                start=(
                    demand_series.index[-1]
                    + pd.offsets.MonthBegin(1)
                ),
                periods=6,
                freq="MS"
            ),
            "Forecast Demand": future_forecast.values
        })

        fig_forecast = px.line(
            forecast_df,
            x="Month",
            y="Forecast Demand",
            markers=True,
            title="Six-Month Future Demand Forecast"
        )

        st.plotly_chart(
            fig_forecast,
            use_container_width=True,
            key="future_forecast_chart"
        )

        st.subheader("Future Demand Forecast Results")

        st.dataframe(
            forecast_df.round(2),
            use_container_width=True
        )

        st.warning(
            "The model uses historical data only up to September 2017. "
            "A major change in quantity recording was observed after "
            "this period. Therefore, future forecasts should be "
            "interpreted cautiously and are not verified actual demand."
        )

    else:

        st.warning(
            "Not enough monthly observations for forecasting."
        )

except Exception as error:

    st.error(
        f"Forecasting could not be completed: {error}"
    )


# ============================================================
# 8. INVENTORY OPTIMIZATION
# ============================================================

st.header("3. Inventory Optimization")

product_inventory = (
    filtered_df.groupby("Product Name")
    .agg(
        Total_Demand=("Order Item Quantity", "sum"),
        Average_Shipping_Days=("Days for shipping (real)", "mean")
    )
    .reset_index()
)

# Calculate the total date range
date_range = (
    filtered_df["order date (DateOrders)"].max()
    - filtered_df["order date (DateOrders)"].min()
).days + 1

date_range = max(date_range, 1)

# Calculate daily demand
product_inventory["Daily_Demand"] = (
    product_inventory["Total_Demand"] / date_range
)

# Safety stock uses an assumed 20% buffer
product_inventory["Safety_Stock"] = (
    product_inventory["Daily_Demand"]
    * product_inventory["Average_Shipping_Days"]
    * 0.20
)

# Calculate reorder point
product_inventory["Reorder_Point"] = (
    product_inventory["Daily_Demand"]
    * product_inventory["Average_Shipping_Days"]
    + product_inventory["Safety_Stock"]
)

# Select top 10 products
inventory_top = product_inventory.nlargest(
    10,
    "Reorder_Point"
)

fig_inventory = px.bar(
    inventory_top.sort_values("Reorder_Point"),
    x="Reorder_Point",
    y="Product Name",
    orientation="h",
    title="Top 10 Products by Estimated Reorder Point",
    color_discrete_sequence=["#148A83"]
)

st.plotly_chart(
    fig_inventory,
    use_container_width=True,
    key="inventory_reorder_chart"
)

st.subheader("Inventory Reorder Point Analysis")

st.dataframe(
    inventory_top.round(2),
    use_container_width=True
)

# Classify inventory priority
product_inventory["Priority"] = np.select(
    [
        product_inventory["Reorder_Point"] >= 200,
        product_inventory["Reorder_Point"] >= 100
    ],
    [
        "High",
        "Medium"
    ],
    default="Low"
)

priority_counts = (
    product_inventory["Priority"]
    .value_counts()
    .reindex(["Low", "High", "Medium"], fill_value=0)
    .reset_index()
)


priority_counts.columns = ["Priority", "Products"]

fig_priority = px.pie(
    priority_counts,
    names="Priority",
    values="Products",
    title="Inventory Priority Distribution",
    hole=0.4,
    color="Priority",
    color_discrete_map={
        "Low": "#138A83",
        "High": "#8CC9C3",
        "Medium": "#F2B84B"
    }
)

st.plotly_chart(
    fig_priority,
    use_container_width=True,
    key="inventory_priority_chart"
)

st.caption(
    "Research limitation: actual on-hand inventory and supplier "
    "lead times are unavailable. Customer shipping duration is used "
    "only as a proxy, while the 20% safety stock buffer and priority "
    "thresholds are assumptions."
)


# ============================================================
# 9. TRANSPORTATION PERFORMANCE ANALYSIS
# ============================================================

st.header("4. Transportation Performance Analysis")

transport_analysis = (
    filtered_df.groupby("Shipping Mode")
    .agg(
        Total_Records=("Order Id", "count"),
        Average_Actual_Days=("Days for shipping (real)", "mean"),
        Average_Scheduled_Days=(
            "Days for shipment (scheduled)", "mean"
        ),
        Late_Records=("Late_delivery_risk", "sum")
    )
    .reset_index()
)

transport_analysis["Late_Delivery_Rate"] = (
    transport_analysis["Late_Records"]
    / transport_analysis["Total_Records"] * 100
)

transport_analysis = transport_analysis.round(2)

fig_transport = px.bar(
    transport_analysis,
    x="Shipping Mode",
    y="Late_Delivery_Rate",
    title="Late Delivery Rate by Shipping Mode",
    labels={
        "Late_Delivery_Rate": "Late Delivery Rate (%)"
    },
    color_discrete_sequence=["#148A83"]
)

st.plotly_chart(
    fig_transport,
    use_container_width=True,
    key="late_delivery_chart"
)

st.subheader("Shipping Performance Results")

st.dataframe(
    transport_analysis,
    use_container_width=True
)


# ============================================================
# 10. AIR VS OCEAN FREIGHT SCENARIO
# Hypothetical assumptions, not actual dataset costs
# ============================================================

st.header("5. Air vs Ocean Freight Scenario")

st.write(
    "This section compares two hypothetical transportation "
    "scenarios. The freight rates and delivery times are assumptions, "
    "not actual measurements from the DataCo dataset."
)

transport_scenarios = pd.DataFrame({
    "Transport Mode": [
        "Air Freight",
        "Ocean Freight"
    ],
    "Cost per Tonne": [
        5000,
        800
    ],
    "Delivery Days": [
        3,
        25
    ]
})

shipment_tonnes = st.number_input(
    "Shipment quantity (tonnes)",
    min_value=1,
    value=10,
    step=1
)

transport_scenarios["Total Cost"] = (
    transport_scenarios["Cost per Tonne"]
    * shipment_tonnes
)

# Compare transportation costs
fig_freight = px.bar(
    transport_scenarios,
    x="Transport Mode",
    y="Total Cost",
    title="Air vs Ocean Freight - Total Cost Comparison",
    color_discrete_sequence=["#148A83"]
)

st.plotly_chart(
    fig_freight,
    use_container_width=True,
    key="freight_cost_chart"
)

# Compare delivery times
fig_delivery = px.bar(
    transport_scenarios,
    x="Transport Mode",
    y="Delivery Days",
    title="Air vs Ocean Freight - Delivery Time Comparison",
    color_discrete_sequence=["#148A83"]
)

st.plotly_chart(
    fig_delivery,
    use_container_width=True,
    key="freight_delivery_chart"
)

air_cost = transport_scenarios.loc[
    transport_scenarios["Transport Mode"] == "Air Freight",
    "Total Cost"
].iloc[0]

ocean_cost = transport_scenarios.loc[
    transport_scenarios["Transport Mode"] == "Ocean Freight",
    "Total Cost"
].iloc[0]

cost_saving = air_cost - ocean_cost

saving_percentage = (
    cost_saving / air_cost * 100
    if air_cost != 0 else 0
)

col1, col2, col3 = st.columns(3)

col1.metric(
    "Air Freight Cost",
    f"{air_cost:,.2f}"
)

col2.metric(
    "Ocean Freight Cost",
    f"{ocean_cost:,.2f}"
)

col3.metric(
    "Potential Cost Saving",
    f"{cost_saving:,.2f}"
)

st.caption(
    f"Potential saving compared with air freight: "
    f"{saving_percentage:.2f}%. This is a hypothetical scenario "
    "and excludes other costs, capacity constraints and "
    "service-level penalties."
)


# ============================================================
# 11. OVERALL SUPPLY CHAIN COST ANALYSIS
# ============================================================

st.header("6. Overall Supply Chain Cost Optimization")

cost_analysis = pd.DataFrame({
    "Metric": [
        "Total Sales",
        "Total Profit",
        "Total Product Quantity",
        "Average Sales",
        "Average Profit per Record"
    ],
    "Value": [
        filtered_df["Sales"].sum(),
        filtered_df["Order Profit Per Order"].sum(),
        filtered_df["Order Item Quantity"].sum(),
        filtered_df["Sales"].mean(),
        filtered_df["Order Profit Per Order"].mean()
    ]
})

st.dataframe(
    cost_analysis.round(2),
    use_container_width=True
)

# Calculate profit by market
market_profit = (
    filtered_df.groupby("Market")
    .agg(
        Total_Sales=("Sales", "sum"),
        Total_Profit=("Order Profit Per Order", "sum")
    )
    .reset_index()
    .sort_values("Total_Profit", ascending=False)
)

market_profit["Profit_Margin"] = (
    market_profit["Total_Profit"]
    / market_profit["Total_Sales"].replace(0, np.nan)
    * 100
)

fig_market = px.bar(
    market_profit,
    x="Market",
    y="Total_Profit",
    title="Total Profit by Market",
    color_discrete_sequence=["#148A83"]
)

st.plotly_chart(
    fig_market,
    use_container_width=True,
    key="market_profit_chart"
)

st.subheader("Market Profitability Analysis")

st.dataframe(
    market_profit.round(2),
    use_container_width=True
)


# ============================================================
# 12. LOSS-MAKING PRODUCTS
# ============================================================

st.header("7. Identify Loss-Making Products")

product_profit = (
    filtered_df.groupby("Product Name")
    .agg(
        Total_Sales=("Sales", "sum"),
        Total_Profit=("Order Profit Per Order", "sum"),
        Total_Quantity=("Order Item Quantity", "sum")
    )
    .reset_index()
)

product_profit["Profit_Margin"] = (
    product_profit["Total_Profit"]
    / product_profit["Total_Sales"].replace(0, np.nan)
) * 100

loss_products = (
    product_profit[
        product_profit["Total_Profit"] < 0
    ]
    .sort_values("Total_Profit")
)

if not loss_products.empty:

    fig_loss = px.bar(
        loss_products.head(10),
        x="Product Name",
        y="Total_Profit",
        title="Products with Negative Total Profit",
        color_discrete_sequence=["#148A83"]
    )

    st.plotly_chart(
        fig_loss,
        use_container_width=True,
        key="loss_products_chart"
    )

    st.dataframe(
        loss_products.head(10).round(2),
        use_container_width=True
    )

else:

    st.info(
        "No loss-making products found in this selection."
    )


# ============================================================
# 13. RESEARCH FINDINGS AND RECOMMENDATIONS
# ============================================================

st.header("8. Research Findings and Recommendations")

st.markdown("""
### Research Findings

- The dataset contains 180,519 order records.
- Total sales were 36.78 million.
- Total profit was 3.97 million.
- Some products had higher demand than others.
- First Class and Second Class shipping had high late delivery rates.
- The ARIMA model performed better than the other tested forecasting methods, with an MAE of 559.14 and RMSE of 673.94.
- The inventory results provide estimated reorder points to help identify products that may need attention.

### Recommendations

1. The company should monitor products with high demand to avoid running out of stock.
2. The company should review First Class and Second Class shipping because they have high late delivery rates.
3. Demand forecasting should be improved by using more recent and reliable data.
4. The company should review products that are making losses and find ways to reduce their costs.
5. Inventory levels should be checked regularly to avoid having too much or too little stock.
6. The company should compare transportation costs before choosing a shipping method.

### Conclusion

This project helped me understand how data analysis can be used to improve supply chain operations. I used demand analysis, forecasting, inventory analysis and transportation analysis to identify areas that need improvement.

The results show that better planning and regular monitoring can help the company manage its inventory, reduce delivery delays and control costs.

However, some results are estimates because the dataset does not contain actual supplier data and transportation costs.
""")

st.divider()

st.caption(
    "Academic Research Project | DataCo Supply Chain Dataset | "
    "Python | Streamlit | Plotly | ARIMA"
)

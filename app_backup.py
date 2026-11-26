import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import date, timedelta

# =========================================================
# 1. PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="E-Commerce Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =========================================================
# 2. CUSTOM UI DESIGN
# =========================================================

st.markdown("""
<style>
    .stApp {
        background: #0B1020;
        color: #E2E8F0;
    }

    [data-testid="stSidebar"] {
        background: #111827;
        border-right: 1px solid #263449;
    }

    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1500px;
    }

    .main-title {
        font-size: 35px;
        font-weight: 800;
        color: #F8FAFC;
        letter-spacing: -1px;
    }

    .subtitle {
        color: #94A3B8;
        font-size: 15px;
        margin-top: 5px;
        margin-bottom: 28px;
    }

    .section-label {
        color: #38BDF8;
        font-size: 12px;
        font-weight: 700;
        letter-spacing: 2px;
        margin-bottom: 5px;
    }

    .metric-card {
        background: linear-gradient(145deg, #172554, #1E293B);
        border: 1px solid #334155;
        border-radius: 14px;
        padding: 19px;
        min-height: 125px;
    }

    .metric-label {
        color: #94A3B8;
        font-size: 13px;
        margin-bottom: 12px;
    }

    .metric-value {
        color: #7DD3FC;
        font-size: 25px;
        font-weight: 750;
        white-space: nowrap;
    }

    .metric-description {
        color: #64748B;
        font-size: 11px;
        margin-top: 8px;
    }

    .info-panel {
        background: #172033;
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 18px;
        margin-bottom: 12px;
    }

    .small-note {
        color: #94A3B8;
        font-size: 13px;
    }

    div[data-testid="stDataFrame"] {
        border: 1px solid #334155;
        border-radius: 10px;
    }

    div.stButton > button {
        background: #0284C7;
        color: white;
        border: none;
        border-radius: 8px;
        font-weight: 600;
        min-height: 42px;
    }

    div.stButton > button:hover {
        background: #0369A1;
        color: white;
        border: none;
    }

    hr {
        border-color: #263449;
    }
</style>
""", unsafe_allow_html=True)


# =========================================================
# 3. LOAD DATA AND MODELS
# =========================================================

@st.cache_data
def load_data():

    sales = pd.read_csv("datasets/cleaned_sales.csv")
    features = pd.read_csv("datasets/daily_sales_features.csv")
    predictions = pd.read_csv("reports/improved_predictions.csv")
    comparison = pd.read_csv("reports/feature_importance.csv")

    sales["Order_Date"] = pd.to_datetime(sales["Order_Date"])
    features["Order_Date"] = pd.to_datetime(features["Order_Date"])

    return sales, features, predictions, comparison


@st.cache_resource
def load_models():

    classifier = joblib.load("models/sales_classifier.pkl")
    regressor = joblib.load("models/sales_regressor.pkl")

    return classifier, regressor


try:
    df, feature_df, predictions_df, importance_df = load_data()
    classifier, regressor = load_models()

except Exception as error:

    st.error("Unable to load project files.")
    st.exception(error)
    st.stop()


# =========================================================
# 4. HELPER FUNCTIONS
# =========================================================

def format_currency(value):

    if value >= 10000000:
        return f"₹{value / 10000000:.2f} Cr"

    elif value >= 100000:
        return f"₹{value / 100000:.2f} L"

    return f"₹{value:,.0f}"


def metric_card(label, value, description):

    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-description">{description}</div>
    </div>
    """, unsafe_allow_html=True)


def chart_layout(fig, height=380):

    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#CBD5E1"),
        margin=dict(l=15, r=15, t=35, b=15),
        legend=dict(
            bgcolor="rgba(0,0,0,0)"
        ),
        xaxis=dict(
            showgrid=False,
            zeroline=False
        ),
        yaxis=dict(
            gridcolor="#263449",
            zeroline=False
        )
    )

    return fig


# =========================================================
# 5. SIDEBAR NAVIGATION
# =========================================================

st.sidebar.markdown(
    "<h2 style='color:#F8FAFC;'>🛒 E-COMMERCE AI</h2>",
    unsafe_allow_html=True
)

st.sidebar.caption("SALES INTELLIGENCE PLATFORM")

st.sidebar.divider()

page = st.sidebar.radio(
    "NAVIGATION",
    [
        "Overview",
        "Data Explorer",
        "Prediction Studio",
        "Model Evaluation"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("### PROJECT INFORMATION")
st.sidebar.caption("Machine Learning")
st.sidebar.caption("Python • Pandas • Scikit-learn")
st.sidebar.caption("Streamlit • Plotly")

st.sidebar.divider()

st.sidebar.caption("Dataset records: 1,500")
st.sidebar.caption("Historical period: 2024–2026")
st.sidebar.caption("Version 2.0")


# =========================================================
# 6. OVERVIEW PAGE
# =========================================================

if page == "Overview":

    st.markdown(
        '<div class="section-label">BUSINESS ANALYTICS</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="main-title">E-Commerce Intelligence</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        '<div class="subtitle">Monitor revenue, explore business trends and understand sales performance.</div>',
        unsafe_allow_html=True
    )

    total_revenue = df["Sales"].sum()
    total_orders = len(df)
    average_order = df["Sales"].mean()
    unique_products = df["Product_ID"].nunique()

    # KPI cards

    k1, k2, k3, k4 = st.columns(4)

    with k1:
        metric_card(
            "TOTAL REVENUE",
            format_currency(total_revenue),
            "Recorded sales value"
        )

    with k2:
        metric_card(
            "TOTAL ORDERS",
            f"{total_orders:,}",
            "Total transaction records"
        )

    with k3:
        metric_card(
            "AVERAGE ORDER VALUE",
            format_currency(average_order),
            "Average sales per order"
        )

    with k4:
        metric_card(
            "UNIQUE PRODUCTS",
            f"{unique_products:,}",
            "Distinct product IDs"
        )

    st.write("")
    st.divider()

    # Category and regional analysis

    left, right = st.columns(2)

    with left:

        st.subheader("Revenue by Category")

        category_data = (
            df.groupby("Product_Category", as_index=False)["Sales"]
            .sum()
            .sort_values("Sales", ascending=True)
        )

        fig = px.bar(
            category_data,
            x="Sales",
            y="Product_Category",
            orientation="h",
            text_auto=".2s",
            color="Sales",
            color_continuous_scale=["#164E63", "#38BDF8"]
        )

        fig.update_layout(coloraxis_showscale=False)

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    with right:

        st.subheader("Regional Revenue")

        region_data = (
            df.groupby("Region", as_index=False)["Sales"]
            .sum()
            .sort_values("Sales", ascending=False)
        )

        fig = px.pie(
            region_data,
            names="Region",
            values="Sales",
            hole=0.58,
            color_discrete_sequence=[
                "#38BDF8",
                "#818CF8",
                "#22C55E",
                "#F59E0B",
                "#E879F9"
            ]
        )

        fig.update_traces(
            textposition="inside",
            textinfo="percent+label"
        )

        st.plotly_chart(
            chart_layout(fig),
            use_container_width=True
        )

    st.divider()

    # Monthly sales trend

    st.subheader("Monthly Revenue Trend")

    monthly = (
        df.set_index("Order_Date")
        .resample("ME")["Sales"]
        .sum()
        .reset_index()
    )

    fig = px.area(
        monthly,
        x="Order_Date",
        y="Sales",
        color_discrete_sequence=["#38BDF8"]
    )

    fig.update_traces(
        fill="tozeroy",
        line=dict(width=2)
    )

    st.plotly_chart(
        chart_layout(fig, 420),
        use_container_width=True
    )

    # Payment distribution

    left, right = st.columns(2)

    with left:

        st.subheader("Payment Mode Distribution")

        payment = (
            df["Payment_Mode"]
            .value_counts()
            .reset_index()
        )

        payment.columns = ["Payment Mode", "Transactions"]

        fig = px.bar(
            payment,
            x="Payment Mode",
            y="Transactions",
            color="Transactions",
            color_continuous_scale=["#164E63", "#38BDF8"]
        )

        fig.update_layout(coloraxis_showscale=False)

        st.plotly_chart(
            chart_layout(fig, 320),
            use_container_width=True
        )

    with right:

        st.subheader("Recent Transactions")

        recent = (
            df.sort_values("Order_Date", ascending=False)
            [["Order_ID", "Order_Date", "Product_Name", "Sales"]]
            .head(8)
        )

        st.dataframe(
            recent,
            use_container_width=True,
            hide_index=True
        )


# =========================================================
# 7. DATA EXPLORER
# =========================================================

elif page == "Data Explorer":

    st.markdown(
        '<div class="section-label">DATA MANAGEMENT</div>',
        unsafe_allow_html=True
    )

    st.title("Data Explorer")

    st.caption(
        "Filter, inspect and download the historical transaction dataset."
    )

    # Filters

    st.subheader("Apply Filters")

    c1, c2 = st.columns(2)

    with c1:

        categories = st.multiselect(
            "Product Categories",
            sorted(df["Product_Category"].unique()),
            default=sorted(df["Product_Category"].unique())
        )

    with c2:

        regions = st.multiselect(
            "Regions",
            sorted(df["Region"].unique()),
            default=sorted(df["Region"].unique())
        )

    c3, c4 = st.columns(2)

    with c3:

        payment_modes = st.multiselect(
            "Payment Methods",
            sorted(df["Payment_Mode"].unique()),
            default=sorted(df["Payment_Mode"].unique())
        )

    with c4:

        date_range = st.date_input(
            "Order Date Range",
            value=(
                df["Order_Date"].min().date(),
                df["Order_Date"].max().date()
            )
        )

    # Apply filters

    filtered_df = df[
        df["Product_Category"].isin(categories)
        & df["Region"].isin(regions)
        & df["Payment_Mode"].isin(payment_modes)
    ].copy()

    if len(date_range) == 2:

        start_date, end_date = date_range

        filtered_df = filtered_df[
            filtered_df["Order_Date"].dt.date.between(
                start_date,
                end_date
            )
        ]

    # Results

    st.divider()

    a, b, c = st.columns(3)

    a.metric("Matching Transactions", f"{len(filtered_df):,}")

    b.metric(
        "Filtered Revenue",
        format_currency(filtered_df["Sales"].sum())
    )

    c.metric(
        "Average Sales",
        format_currency(
            filtered_df["Sales"].mean()
            if len(filtered_df) else 0
        )
    )

    st.subheader("Transaction Records")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )

    csv = filtered_df.to_csv(index=False).encode("utf-8")

    st.download_button(
        "⬇ Download Filtered Dataset",
        data=csv,
        file_name="filtered_ecommerce_sales.csv",
        mime="text/csv"
    )


# =========================================================
# 8. PREDICTION STUDIO
# =========================================================

elif page == "Prediction Studio":

    st.markdown(
        '<div class="section-label">MACHINE LEARNING</div>',
        unsafe_allow_html=True
    )

    st.title("Sales Prediction Studio")
    st.caption(
        "Generate an experimental next-day sales forecast using the trained "
        "two-stage machine learning model."
    )

    st.info(
        "This model supports next-day forecasting only. Historical inputs "
        "are taken from the prepared daily dataset, where dates without "
        "recorded transactions were treated as zero sales."
    )

    # The prepared feature dataset contains a continuous daily calendar.
    history = (
        feature_df.set_index("Order_Date")["Total_Sales"]
        .sort_index()
    )

    latest_date = feature_df["Order_Date"].max().normalize()
    forecast_timestamp = latest_date + pd.Timedelta(days=1)
    forecast_date = forecast_timestamp.date()

    st.subheader("Forecast Configuration")

    date_col, status_col = st.columns([1, 2])

    with date_col:
        st.date_input(
            "Forecast Date",
            value=forecast_date,
            min_value=forecast_date,
            max_value=forecast_date,
            disabled=True
        )

    with status_col:
        st.markdown(
            f"""
            <div class="info-panel">
                <strong>Latest available date:</strong> {latest_date.date()}<br>
                <strong>Forecast date:</strong> {forecast_date}<br>
                <span class="small-note">Only the next calendar day is enabled
                to avoid unsupported multi-day forecasts.</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    # Verify that all 14 preceding calendar dates exist.
    required_history_dates = pd.date_range(
        end=latest_date,
        periods=14,
        freq="D"
    )

    available_history = history.reindex(required_history_dates)
    history_is_complete = (
        len(available_history) == 14
        and available_history.notna().all()
    )

    if not history_is_complete:
        st.error(
            "The prepared dataset does not contain all 14 consecutive "
            "historical dates required for forecasting. Please rerun "
            "feature_engineering.py and check daily_sales_features.csv."
        )
        st.stop()

    # The last value in this series is the latest completed day.
    previous_values = available_history.to_numpy(dtype=float)

    previous_day = float(previous_values[-1])
    previous_week = float(previous_values[-7])
    previous_fortnight = float(previous_values[0])
    rolling_7 = float(np.mean(previous_values[-7:]))
    rolling_14 = float(np.mean(previous_values))

    st.subheader("Historical Sales Features")
    st.caption(
        "Values are prefilled from the 14 consecutive calendar days before "
        "the forecast date. You may adjust them if you have verified updated "
        "sales information."
    )

    c1, c2, c3 = st.columns(3)

    with c1:
        lag_1 = st.number_input(
            "Sales: Previous Day",
            min_value=0.0,
            value=previous_day,
            step=500.0,
            key="forecast_lag_1"
        )

    with c2:
        lag_7 = st.number_input(
            "Sales: 7 Days Ago",
            min_value=0.0,
            value=previous_week,
            step=500.0,
            key="forecast_lag_7"
        )

    with c3:
        lag_14 = st.number_input(
            "Sales: 14 Days Ago",
            min_value=0.0,
            value=previous_fortnight,
            step=500.0,
            key="forecast_lag_14"
        )

    c4, c5 = st.columns(2)

    with c4:
        rolling_7_input = st.number_input(
            "7-Day Rolling Average",
            min_value=0.0,
            value=rolling_7,
            step=500.0,
            key="forecast_rolling_7"
        )

    with c5:
        rolling_14_input = st.number_input(
            "14-Day Rolling Average",
            min_value=0.0,
            value=rolling_14,
            step=500.0,
            key="forecast_rolling_14"
        )

    st.divider()

    if st.button(
        "Generate Next-Day Forecast",
        use_container_width=True,
        type="primary"
    ):

        feature_columns = [
            "Day",
            "Month",
            "Year",
            "Day_of_Week",
            "Quarter",
            "Is_Weekend",
            "Sales_Lag_1",
            "Sales_Lag_7",
            "Sales_Lag_14",
            "Sales_Rolling_Mean_7",
            "Sales_Rolling_Mean_14"
        ]

        model_input = pd.DataFrame([{
            "Day": forecast_timestamp.day,
            "Month": forecast_timestamp.month,
            "Year": forecast_timestamp.year,
            "Day_of_Week": forecast_timestamp.day_of_week,
            "Quarter": forecast_timestamp.quarter,
            "Is_Weekend": int(forecast_timestamp.day_of_week >= 5),
            "Sales_Lag_1": lag_1,
            "Sales_Lag_7": lag_7,
            "Sales_Lag_14": lag_14,
            "Sales_Rolling_Mean_7": rolling_7_input,
            "Sales_Rolling_Mean_14": rolling_14_input
        }], columns=feature_columns)

        # Validate every model input before inference.
        numeric_values = model_input.to_numpy(dtype=float)

        if not np.isfinite(numeric_values).all():
            st.error("Forecast inputs must contain valid finite numbers.")

        else:
            try:
                # Stage 1: classify the day as zero-sales or positive-sales.
                predicted_class = int(classifier.predict(model_input)[0])

                if predicted_class == 0:
                    predicted_sales = 0.0
                elif predicted_class == 1:
                    # Stage 2: estimate sales on positive-sales days.
                    log_prediction = float(regressor.predict(model_input)[0])

                    if not np.isfinite(log_prediction):
                        raise ValueError(
                            "The regression model returned a non-finite value."
                        )

                    predicted_sales = max(0.0, float(np.expm1(log_prediction)))
                else:
                    raise ValueError(
                        f"Unexpected classifier output: {predicted_class}"
                    )

                result = {
                    "Forecast Date": str(forecast_date),
                    "Predicted Sales (INR)": round(predicted_sales, 2),
                    "Classifier Output": (
                        "Positive sales" if predicted_class == 1
                        else "Zero sales"
                    ),
                    "Sales - Previous Day": round(lag_1, 2),
                    "Sales - 7 Days Ago": round(lag_7, 2),
                    "Sales - 14 Days Ago": round(lag_14, 2),
                    "7-Day Rolling Average": round(rolling_7_input, 2),
                    "14-Day Rolling Average": round(rolling_14_input, 2)
                }

                if "forecast_history" not in st.session_state:
                    st.session_state["forecast_history"] = []

                # Keep only the latest result for this forecast date.
                st.session_state["forecast_history"] = [
                    item for item in st.session_state["forecast_history"]
                    if item["Forecast Date"] != str(forecast_date)
                ]
                st.session_state["forecast_history"].append(result)
                st.session_state["forecast_result"] = result

            except Exception as error:
                st.error("Forecast generation failed.")
                st.exception(error)

    # Display the most recently generated forecast.
    if "forecast_result" in st.session_state:
        result = st.session_state["forecast_result"]

        st.divider()
        st.subheader("Forecast Result")

        result_col1, result_col2 = st.columns(2)

        with result_col1:
            metric_card(
                "PREDICTED DAILY SALES",
                format_currency(result["Predicted Sales (INR)"]),
                f"Forecast date: {result['Forecast Date']}"
            )

        with result_col2:
            metric_card(
                "CLASSIFICATION RESULT",
                result["Classifier Output"],
                "Output from Stage 1 classifier"
            )

        st.caption(
            "This is an experimental model forecast, not a guaranteed sales "
            "outcome. The model's test-set evaluation indicates limited "
            "predictive reliability."
        )

    # Session-only prediction history.
    if st.session_state.get("forecast_history"):
        st.divider()
        st.subheader("Prediction History")
        forecast_history_df = pd.DataFrame(
            st.session_state["forecast_history"]
        )

        st.dataframe(
            forecast_history_df,
            use_container_width=True,
            hide_index=True
        )

        history_csv = forecast_history_df.to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download Prediction History",
            data=history_csv,
            file_name="sales_prediction_history.csv",
            mime="text/csv"
        )

# =========================================================
# 9. MODEL EVALUATION
# =========================================================

elif page == "Model Evaluation":

    st.markdown(
        '<div class="section-label">MODEL DIAGNOSTICS</div>',
        unsafe_allow_html=True
    )

    st.title("Model Evaluation")

    st.caption(
        "Compare forecasting performance and inspect prediction errors."
    )

    # Metrics

    c1, c2, c3 = st.columns(3)

    with c1:
        metric_card(
            "MEAN ABSOLUTE ERROR",
            "₹18,537.81",
            "Lower is better"
        )

    with c2:
        metric_card(
            "ROOT MEAN SQUARED ERROR",
            "₹45,847.72",
            "Lower is better"
        )

    with c3:
        metric_card(
            "R² SCORE",
            "-0.1061",
            "Negative indicates weak performance"
        )

    st.divider()

    # Baseline comparison

    st.subheader("Baseline Model Comparison")

    comparison = pd.DataFrame({
        "Model": [
            "Two-Stage Model",
            "Previous-Day Baseline",
            "Training Mean Baseline",
            "Training Median Baseline"
        ],
        "MAE": [
            18537.81,
            30388.75,
            22773.93,
            16853.17
        ],
        "RMSE": [
            45847.72,
            64377.96,
            43594.17,
            45896.06
        ],
        "R2": [
            -0.1061,
            -1.1808,
            -0.0000,
            -0.1084
        ]
    })

    st.dataframe(
        comparison,
        use_container_width=True,
        hide_index=True
    )

    left, right = st.columns(2)

    with left:

        st.subheader("MAE Comparison")

        fig = px.bar(
            comparison.sort_values("MAE"),
            x="MAE",
            y="Model",
            orientation="h",
            text_auto=".2s",
            color="MAE",
            color_continuous_scale=["#0E7490", "#38BDF8"]
        )

        fig.update_layout(coloraxis_showscale=False)

        st.plotly_chart(
            chart_layout(fig, 350),
            use_container_width=True
        )

    with right:

        st.subheader("RMSE Comparison")

        fig = px.bar(
            comparison.sort_values("RMSE"),
            x="RMSE",
            y="Model",
            orientation="h",
            text_auto=".2s",
            color="RMSE",
            color_continuous_scale=["#164E63", "#818CF8"]
        )

        fig.update_layout(coloraxis_showscale=False)

        st.plotly_chart(
            chart_layout(fig, 350),
            use_container_width=True
        )

    st.divider()

    # Actual vs predicted diagnostics

    st.subheader("Actual vs Predicted Sales")

    required_columns = {
        "Actual_Sales",
        "Predicted_Sales"
    }

    if required_columns.issubset(predictions_df.columns):

        fig = go.Figure()

        fig.add_trace(go.Scatter(
            y=predictions_df["Actual_Sales"],
            mode="lines",
            name="Actual Sales",
            line=dict(color="#38BDF8", width=2)
        ))

        fig.add_trace(go.Scatter(
            y=predictions_df["Predicted_Sales"],
            mode="lines",
            name="Predicted Sales",
            line=dict(color="#F59E0B", width=2)
        ))

        fig.update_layout(
            xaxis_title="Test Observation",
            yaxis_title="Daily Sales (₹)"
        )

        st.plotly_chart(
            chart_layout(fig, 420),
            use_container_width=True
        )

    else:

        st.warning(
            "The prediction CSV does not contain the expected "
            "Actual_Sales and Predicted_Sales columns. "
            "Check its column names before displaying this chart."
        )

    # Feature importance

    st.divider()

    st.subheader("Feature Importance")

    if {"Feature", "Importance"}.issubset(importance_df.columns):

        importance_sorted = importance_df.sort_values(
            "Importance",
            ascending=True
        )

        fig = px.bar(
            importance_sorted,
            x="Importance",
            y="Feature",
            orientation="h",
            text_auto=".3f",
            color="Importance",
            color_continuous_scale=["#164E63", "#38BDF8"]
        )

        fig.update_layout(coloraxis_showscale=False)

        st.plotly_chart(
            chart_layout(fig, 430),
            use_container_width=True
        )

    else:

        st.info(
            "Feature importance columns could not be identified."
        )

    # Model limitations

    st.divider()

    st.subheader("Model Limitations")

    st.warning(
        """
        - The two-stage model has a negative R² score.
        - The training median baseline achieves a lower MAE.
        - The classifier has limited ability to identify zero-sales days.
        - Large sales spikes are difficult for the model to predict.
        - Missing calendar dates were treated as zero recorded sales,
          which is an unverified modelling assumption.
        """
    )


# =========================================================
# 10. FOOTER
# =========================================================

st.sidebar.markdown("---")

st.sidebar.caption(
    "E-Commerce Sales Prediction"
)

st.sidebar.caption(
    "Academic Machine Learning Project | 2026"
)
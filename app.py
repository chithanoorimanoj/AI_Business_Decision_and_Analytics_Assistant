import os
import streamlit as st
import pandas as pd
import plotly.express as px

from analytics import (
    load_dataset,
    clean_data,
    build_business_summary,
    forecast_sales
)

from llm import (
    generate_business_insights,
    answer_business_question
)

from database import (
    initialize_database,
    save_analysis,
    get_analysis_history
)


# ----------------------------------
# 1. PAGE CONFIGURATION
# ----------------------------------

st.set_page_config(
    page_title="AI Business Analytics",
    page_icon="📊",
    layout="wide"
)

initialize_database()

st.title("📊 AI Business Decision & Analytics Assistant")

st.caption(
    "Analyze business data, discover insights, "
    "and make data-driven decisions using AI."
)


# ----------------------------------
# 2. API CONFIGURATION
# ----------------------------------

def get_config(key, default=None):

    try:
        value = st.secrets.get(key)
        if value:
            return value
    except Exception:
        pass

    return os.getenv(key, default)


api_key = get_config("GOOGLE_API_KEY")
model_name = get_config(
    "GEMINI_MODEL",
    "gemini-3.8-flash"
)

if api_key:
    os.environ["GOOGLE_API_KEY"] = api_key
    os.environ["GEMINI_MODEL"] = model_name


# ----------------------------------
# 3. FILE UPLOAD
# ----------------------------------

st.sidebar.header("Upload Business Dataset")

uploaded_file = st.sidebar.file_uploader(
    "Upload CSV or Excel file",
    type=["csv", "xlsx", "xls"]
)

if uploaded_file is None:

    st.info(
        "Upload a CSV or Excel dataset to begin analysis."
    )

    st.stop()


# ----------------------------------
# 4. LOAD AND CLEAN DATA
# ----------------------------------

try:

    df = load_dataset(uploaded_file)
    df = clean_data(df)

    if df.empty:
        st.error("The uploaded dataset is empty.")
        st.stop()

except Exception as e:

    st.error(f"Dataset loading error: {e}")
    st.stop()


st.success("Dataset uploaded successfully!")

with st.expander("Preview uploaded dataset"):

    st.dataframe(df.head(20), use_container_width=True)


# ----------------------------------
# 5. COLUMN SELECTION
# ----------------------------------

st.sidebar.header("Configure Dataset Columns")

numeric_columns = list(
    df.select_dtypes(include="number").columns
)

all_columns = list(df.columns)

date_col = st.sidebar.selectbox(
    "Date column",
    ["None"] + all_columns
)

sales_col = st.sidebar.selectbox(
    "Sales column",
    ["None"] + numeric_columns
)

profit_col = st.sidebar.selectbox(
    "Profit column",
    ["None"] + numeric_columns
)

category_col = st.sidebar.selectbox(
    "Category column",
    ["None"] + all_columns
)

region_col = st.sidebar.selectbox(
    "Region column",
    ["None"] + all_columns
)

# Convert selections to None where appropriate

date_col = None if date_col == "None" else date_col
sales_col = None if sales_col == "None" else sales_col
profit_col = None if profit_col == "None" else profit_col

category_col = (
    None if category_col == "None"
    else category_col
)

region_col = (
    None if region_col == "None"
    else region_col
)


# ----------------------------------
# 6. BUSINESS ANALYTICS
# ----------------------------------

summary = build_business_summary(
    df,
    date_col=date_col,
    sales_col=sales_col,
    profit_col=profit_col,
    category_col=category_col,
    region_col=region_col
)


# ----------------------------------
# 7. APPLICATION TABS
# ----------------------------------

overview, insights, assistant, forecast, history = st.tabs([
    "📊 Overview",
    "🤖 AI Insights",
    "💬 Ask AI",
    "📈 Forecasting",
    "🗂️ History"
])


# ==================================
# TAB 1: BUSINESS OVERVIEW
# ==================================

with overview:

    st.subheader("Business Performance Overview")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{len(df):,}")

    col2.metric("Total Columns", len(df.columns))

    col3.metric(
        "Missing Values",
        summary["missing_values"]
    )

    col4.metric(
        "Duplicate Rows",
        summary["duplicate_rows"]
    )

    if summary.get("sales"):

        st.subheader("Sales KPIs")

        k1, k2, k3 = st.columns(3)

        k1.metric(
            "Total Sales",
            f"{summary['sales']['total']:,.2f}"
        )

        k2.metric(
            "Average Sales",
            f"{summary['sales']['average']:,.2f}"
        )

        k3.metric(
            "Maximum Sales",
            f"{summary['sales']['maximum']:,.2f}"
        )

    if summary.get("profit"):

        st.subheader("Profit KPIs")

        st.metric(
            "Total Profit",
            f"{summary['profit']['total']:,.2f}"
        )

    if sales_col and category_col:

        st.subheader("Category Performance")

        chart_data = df.copy()

        chart_data[sales_col] = pd.to_numeric(
            chart_data[sales_col],
            errors="coerce"
        )

        category_data = (
            chart_data
            .groupby(category_col)[sales_col]
            .sum()
            .reset_index()
        )

        fig = px.bar(
            category_data,
            x=category_col,
            y=sales_col,
            title="Sales by Category",
            text_auto=".2s"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    if sales_col and region_col:

        st.subheader("Regional Sales Analysis")

        region_data = df.copy()

        region_data[sales_col] = pd.to_numeric(
            region_data[sales_col],
            errors="coerce"
        )

        region_sales = (
            region_data
            .groupby(region_col)[sales_col]
            .sum()
            .reset_index()
        )

        fig = px.pie(
            region_sales,
            names=region_col,
            values=sales_col,
            title="Sales Distribution by Region"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Statistical Summary")

    st.dataframe(
        df.describe(include="all").transpose(),
        use_container_width=True
    )


# ==================================
# TAB 2: AI BUSINESS INSIGHTS
# ==================================

with insights:

    st.subheader("AI-Generated Business Report")

    st.write(
        "Generate business insights using "
        "LangChain and Google Gemini."
    )

    if st.button("Generate AI Insights"):

        if not api_key:

            st.error("Please configure your Gemini API key.")

        else:

            try:

                with st.spinner(
                    "Gemini is analyzing your business data..."
                ):

                    result = generate_business_insights(
                        summary
                    )

                    st.session_state["insights"] = result

                    save_analysis(
                        uploaded_file.name,
                        summary,
                        result
                    )

            except Exception as e:

                st.error(f"Gemini API error: {e}")

    if st.session_state.get("insights"):

        st.markdown(
            st.session_state["insights"]
        )


# ==================================
# TAB 3: ASK AI
# ==================================

with assistant:

    st.subheader("Ask Questions About Your Business")

    question = st.text_input(
        "Enter your business question",
        placeholder="Which category generates the most sales?"
    )

    if st.button("Ask Gemini"):

        if not api_key:

            st.error("Please configure your Gemini API key.")

        elif not question.strip():

            st.warning("Please enter a question.")

        else:

            try:

                with st.spinner("Generating answer..."):

                    response = answer_business_question(
                        summary,
                        question
                    )

                    st.session_state["answer"] = response

            except Exception as e:

                st.error(f"Error: {e}")

    if st.session_state.get("answer"):

        st.markdown(
            st.session_state["answer"]
        )


# ==================================
# TAB 4: SALES FORECASTING
# ==================================

with forecast:

    st.subheader("Monthly Sales Forecasting")

    if date_col and sales_col:

        periods = st.slider(
            "Months to forecast",
            min_value=1,
            max_value=6,
            value=3
        )

        if st.button("Generate Sales Forecast"):

            try:

                forecast_df = forecast_sales(
                    df,
                    date_col,
                    sales_col,
                    periods
                )

                st.dataframe(
                    forecast_df,
                    use_container_width=True
                )

                fig = px.line(
                    forecast_df,
                    x="Month",
                    y="Sales",
                    color="Type",
                    markers=True,
                    title="Actual vs Forecasted Sales"
                )

                st.plotly_chart(
                    fig,
                    use_container_width=True
                )

            except Exception as e:

                st.error(str(e))

    else:

        st.info(
            "Select a valid date column and sales column "
            "in the sidebar to use forecasting."
        )


# ==================================
# TAB 5: ANALYSIS HISTORY
# ==================================

with history:

    st.subheader("Previous Business Analyses")

    records = get_analysis_history()

    if records:

        history_df = pd.DataFrame(
            records,
            columns=[
                "ID",
                "Filename",
                "Created At",
                "AI Insights"
            ]
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

    else:

        st.info("No previous analysis available.")

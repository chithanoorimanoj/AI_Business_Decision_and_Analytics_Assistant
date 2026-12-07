import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
import sys
from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

def load_dataset(uploaded_file):
    filename = uploaded_file.name.lower()

    if filename.endswith(".csv"):
        return pd.read_csv(uploaded_file)

    elif filename.endswith((".xlsx", ".xls")):
        return pd.read_excel(uploaded_file)

    else:
        raise ValueError("Upload a CSV or Excel file.")


def clean_data(df):
    df = df.copy()

    # Clean column names
    df.columns = df.columns.astype(str).str.strip()

    # Remove empty rows and duplicate records
    df = df.dropna(how="all")
    df = df.drop_duplicates()

    return df


def build_business_summary(
    df,
    date_col=None,
    sales_col=None,
    profit_col=None,
    category_col=None,
    region_col=None
):
    summary = {
        "total_rows": int(len(df)),
        "total_columns": int(len(df.columns)),
        "columns": list(df.columns),
        "missing_values": int(df.isnull().sum().sum()),
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_summary": {}
    }

    numeric_df = df.select_dtypes(include="number")

    if not numeric_df.empty:
        summary["numeric_summary"] = (
            numeric_df.describe()
            .round(2)
            .to_dict()
        )

    if sales_col and sales_col in df.columns:
        sales = pd.to_numeric(
            df[sales_col], errors="coerce"
        ).dropna()

        if not sales.empty:
            summary["sales"] = {
                "total": round(float(sales.sum()), 2),
                "average": round(float(sales.mean()), 2),
                "maximum": round(float(sales.max()), 2),
                "minimum": round(float(sales.min()), 2)
            }

    if profit_col and profit_col in df.columns:
        profit = pd.to_numeric(
            df[profit_col], errors="coerce"
        ).dropna()

        if not profit.empty:
            summary["profit"] = {
                "total": round(float(profit.sum()), 2),
                "average": round(float(profit.mean()), 2)
            }

    if category_col and sales_col:
        category_data = df.copy()
        category_data[sales_col] = pd.to_numeric(
            category_data[sales_col], errors="coerce"
        )

        top_categories = (
            category_data
            .groupby(category_col)[sales_col]
            .sum()
            .sort_values(ascending=False)
            .head(5)
        )

        summary["top_categories"] = (
            top_categories.round(2).to_dict()
        )

    if region_col and sales_col:
        region_data = df.copy()
        region_data[sales_col] = pd.to_numeric(
            region_data[sales_col], errors="coerce"
        )

        region_sales = (
            region_data
            .groupby(region_col)[sales_col]
            .sum()
            .sort_values(ascending=False)
            .head(10)
        )

        summary["region_sales"] = (
            region_sales.round(2).to_dict()
        )

    if date_col and date_col in df.columns:
        dates = pd.to_datetime(
            df[date_col], errors="coerce"
        )

        valid_dates = dates.dropna()

        if not valid_dates.empty:
            summary["date_range"] = {
                "start": str(valid_dates.min().date()),
                "end": str(valid_dates.max().date())
            }

    return summary


def forecast_sales(df, date_col, sales_col, periods=3):

    data = df[[date_col, sales_col]].copy()

    data[date_col] = pd.to_datetime(
        data[date_col], errors="coerce"
    )

    data[sales_col] = pd.to_numeric(
        data[sales_col], errors="coerce"
    )

    data = data.dropna()

    monthly = (
        data.set_index(date_col)[sales_col]
        .resample("MS")
        .sum()
        .dropna()
    )

    if len(monthly) < 3:
        raise ValueError(
            "At least 3 monthly periods are required."
        )

    X = np.arange(len(monthly)).reshape(-1, 1)
    y = monthly.values

    model = LinearRegression()
    model.fit(X, y)

    future_X = np.arange(
        len(monthly),
        len(monthly) + periods
    ).reshape(-1, 1)

    predictions = model.predict(future_X)

    future_dates = pd.date_range(
        start=monthly.index[-1] + pd.offsets.MonthBegin(1),
        periods=periods,
        freq="MS"
    )

    historical = pd.DataFrame({
        "Month": monthly.index,
        "Sales": monthly.values,
        "Type": "Actual"
    })

    future = pd.DataFrame({
        "Month": future_dates,
        "Sales": predictions,
        "Type": "Forecast"
    })

    return pd.concat(
        [historical, future],
        ignore_index=True
    )

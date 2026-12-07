import pandas as pd

from analytics import (
    clean_data,
    build_business_summary,
    forecast_sales
)


def test_clean_data():

    df = pd.DataFrame({
        "Sales": [100, 200, 200],
        "Profit": [20, 40, 40]
    })

    result = clean_data(df)

    assert len(result) == 2


def test_business_summary():

    df = pd.DataFrame({
        "Sales": [100, 200, 300],
        "Profit": [20, 40, 60],
        "Category": ["A", "B", "A"]
    })

    result = build_business_summary(
        df,
        sales_col="Sales",
        profit_col="Profit",
        category_col="Category"
    )

    assert result["sales"]["total"] == 600
    assert result["profit"]["total"] == 120
    assert result["top_categories"]["A"] == 400


def test_forecasting():

    df = pd.DataFrame({
        "Date": pd.date_range(
            "2026-01-01",
            periods=6,
            freq="MS"
        ),
        "Sales": [100, 120, 130, 150, 170, 190]
    })

    result = forecast_sales(
        df,
        "Date",
        "Sales",
        periods=3
    )

    assert len(result) == 9
    assert "Forecast" in result["Type"].values

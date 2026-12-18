# Sales Forecasting & Inventory Optimizer

A Python data/business-analysis portfolio project that turns two years of e-commerce order data into KPI insights, customer cohorts, demand forecasts, anomaly alerts and SKU-level replenishment decisions.

> **Synthetic-data disclosure:** All orders, customers, products, stock levels and injected demand shocks are synthetic and generated deterministically by `src/main.py` (seed 42). The project demonstrates analytical method and business decision-making; it does not describe a real company or market.

## Verified results from the included run

| Measure | Result |
|---|---:|
| Synthetic orders analysed | 52,134 |
| Customers | 12,232 |
| Period | Jan 2024–Dec 2025 |
| Net revenue | ₹14,34,88,373 |
| Gross margin | 35.9% |
| Net average order value | ₹2,752 |
| Return rate | 4.1% |
| Repeat-customer rate | 75.6% |
| Largest category | Electronics — 43.3% of net revenue |
| Largest channel | Online Store — 53.2% of net revenue |
| Best backtest model | Trend + Fourier Ridge |
| Backtest WAPE | 13.7% |
| Backtest MAE | 8.6 units per SKU-week |
| Backtest bias | −1.6% |
| Next-8-week forecast | 6,423 units |
| Anomaly detection | 16 alerts; recovered 4 of 6 injected shocks (66.7% recall, 25.0% precision) |
| Inventory action | 1 high-stockout-risk SKU; 2 SKUs to order now; ₹8,88,071 recommended replenishment value |

Machine-readable values are in `outputs/metrics.json`; the narrative version is `outputs/business_report.md`.

## Business questions answered

1. Which categories, channels, regions and customer segments drive revenue and margin?
2. How do monthly cohorts retain and generate repeat revenue?
3. Which customers are Champions, At Risk, Recent/Promising, Regular or Hibernating under RFM?
4. How accurately can weekly SKU demand be forecast over a 4-week horizon?
5. Which days look like genuine demand spikes/drops rather than normal variation?
6. Which SKUs should be reordered now, in what quantity, and what stockout risk do they carry?

## Method

- **Synthetic data generation:** 12 SKUs across Electronics, Home & Kitchen, Fitness and Beauty; customer segments, regions, channels, discounts, returns, growth, weekly/annual seasonality and six labelled injected shocks.
- **KPI analysis:** net revenue, gross profit/margin, AOV, units, returns, repeat rate, MoM/YoY growth and revenue share by category/channel/region/segment.
- **Cohort analysis:** first-order month cohorts, active-customer retention by month number and revenue per cohort customer.
- **RFM segmentation:** recency, frequency and monetary quintile scores with business-action segments.
- **Forecasting:** weekly net units by SKU. Four models are compared — Seasonal Naive (52w), Moving Average (4w), Holt Linear Trend and Trend + Fourier Ridge.
- **Backtesting:** rolling-origin evaluation over 13 origins and a 4-week horizon (624 SKU-week observations per model). Models are ranked primarily by WAPE, with MAE, RMSE, sMAPE and bias also reported. The incomplete final calendar week is excluded.
- **Forecast output:** best model per SKU, 8-week forecast and approximate 80% interval based on backtest RMSE.
- **Anomaly detection:** daily order count versus the prior 28-day rolling median; an alert requires both |robust z| ≥ 2.5 (median/MAD based) and at least 35% deviation. Precision/recall are scored against the six injected synthetic shocks.
- **Inventory optimisation:** ABC class by revenue, demand during lead time, 95%-service-level safety stock from forecast error, reorder point, target stock for lead time + 1-week review, pack-size rounding, EOQ reference, weeks of cover and stockout-risk/action flags.

## How to run

```bash
cd 03-sales-forecasting-inventory-optimizer
python -m pip install -r requirements.txt
python src/main.py
```

The script regenerates the synthetic data, every CSV, the Excel workbook, all charts, `metrics.json` and `business_report.md`. A full run takes roughly 10 seconds on a typical laptop.

## Project structure

```text
03-sales-forecasting-inventory-optimizer/
├── README.md
├── requirements.txt
├── src/
│   └── main.py
├── data/
│   ├── synthetic_orders.csv
│   └── synthetic_injected_anomalies.csv
└── outputs/
    ├── business_report.md
    ├── metrics.json
    ├── sales_forecasting_inventory_workbook.xlsx
    ├── *.csv                 # KPI, cohort, RFM, forecast, anomaly, inventory tables
    └── charts/
        ├── 01_monthly_revenue_orders.png
        ├── 02_category_revenue_margin.png
        ├── 03_demand_forecast.png
        ├── 04_anomaly_detection.png
        ├── 05_inventory_cover_risk.png
        └── 06_cohort_retention_heatmap.png
```

Key Excel-ready outputs: `kpi_summary.csv`, `monthly_kpis.csv`, `category_kpis.csv`, `channel_kpis.csv`, `cohort_retention_pivot.csv`, `rfm_segment_summary.csv`, `forecast_backtest_by_model.csv`, `sku_demand_forecast_8w.csv`, `daily_anomaly_detection.csv` and `inventory_reorder_plan.csv`. The workbook combines the main tables into formatted, frozen-header sheets for Excel review.

## Business recommendations produced

- Order the “Order now” SKUs first, prioritising ABC-A/high-risk items; review cover weekly against the rolling 8-week forecast.
- Keep the backtested model only while monthly rolling-origin WAPE and bias remain stable; do not switch models on a single week.
- Investigate anomaly days before training on them: spikes may be campaigns/festive demand, drops may be outages, stockouts or tracking failures.
- Use RFM Champions for referral/early-access activity and At Risk customers for win-back tests; check cohort retention before raising acquisition spend.
- Judge channels on margin after discount and returns, not revenue alone.
- Apply tighter review/service levels to A-class SKUs and simpler, less frequent replenishment to C-class SKUs.

## Interview talking points

- **Why WAPE?** It weights errors by actual volume, so high-volume SKUs matter more than tiny SKUs; MAPE can explode on low-volume weeks. I still report MAE for operational interpretation and bias to detect systematic over/under-forecasting.
- **Why rolling-origin backtesting?** A single train/test split can flatter a model. Thirteen origins with a 4-week horizon imitate how the forecast would actually be used each week and reduce leakage because every forecast uses only prior data.
- **Why Fourier terms?** Sine/cosine pairs capture smooth annual seasonality with few parameters, which is safer than 52 weekly dummy variables on two years of data. Ridge regularisation limits overfitting.
- **Why detect anomalies on orders, not revenue?** Revenue also moves with basket mix and discounting; order count is a cleaner demand signal. Revenue is kept alongside for impact sizing.
- **How does forecast error become inventory?** Safety stock uses backtest RMSE scaled by lead time at a 95% service level, so less predictable SKUs automatically carry more buffer. Reorder point = lead-time demand + safety stock.
- **What are the limitations?** Synthetic data cannot prove real-world accuracy. Production use needs real promotions/prices, stockout-censored demand, supplier lead-time variability, warehouse capacity and profit after fulfilment/marketing costs. Anomaly precision is intentionally modest because alerts are investigation triggers, not automatic conclusions.
- **What would you improve next?** Add promotion/price/holiday regressors, hierarchical reconciliation (SKU → category → total), probabilistic forecasts, lead-time distributions and a Power BI/Tableau dashboard over the CSV/workbook outputs.

## Naukri project copy (ready to paste)

**Project title:** Sales Forecasting & Inventory Optimizer — Python, Forecasting, Cohort & RFM Analysis

**Description:** Built an end-to-end Python analytics project on clearly labelled synthetic e-commerce data (52,134 orders, 12,232 customers, 12 SKUs). Performed KPI, category/channel/segment, cohort-retention and RFM analysis; backtested four weekly SKU demand-forecasting models using rolling-origin validation (best model: Trend + Fourier Ridge, 13.7% WAPE); detected demand anomalies with rolling median/MAD; and generated safety-stock, reorder-point and pack-rounded replenishment recommendations with Excel-ready CSVs, an Excel workbook, charts and business recommendations.

**Skills:** Python, Pandas, NumPy, Data Analysis, Business Analysis, Demand Forecasting, Time Series Analysis, Cohort Analysis, RFM Segmentation, Anomaly Detection, Inventory Optimisation, Excel, Matplotlib, KPI Reporting

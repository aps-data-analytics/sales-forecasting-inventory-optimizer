"""Sales Forecasting & Inventory Optimizer.

All data in this project is SYNTHETIC and generated deterministically in this
file. It is designed for portfolio demonstration, not as evidence about any
real company or market.

Run from the project root:
    python src/main.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
OUT_DIR = ROOT / "outputs"
CHART_DIR = OUT_DIR / "charts"
for d in (DATA_DIR, OUT_DIR, CHART_DIR):
    d.mkdir(parents=True, exist_ok=True)

RNG = np.random.default_rng(42)
START, END = pd.Timestamp("2024-01-01"), pd.Timestamp("2025-12-31")

PRODUCTS = [
    # sku, product, category, price_inr, cost_ratio, base_weight, annual_trend, seasonal_amp, phase, lead_days, pack
    ("EL-101", "Wireless Earbuds", "Electronics", 2999, .58, 1.25, .22, .28, 10.8, 12, 20),
    ("EL-102", "Smart Watch", "Electronics", 4999, .62, .82, .18, .32, 10.9, 14, 10),
    ("EL-103", "Bluetooth Speaker", "Electronics", 3499, .60, .72, .10, .24, 11.1, 10, 10),
    ("HM-201", "Air Fryer", "Home & Kitchen", 6499, .66, .62, .14, .20, 10.7, 16, 5),
    ("HM-202", "Electric Kettle", "Home & Kitchen", 1499, .55, .95, .06, .16, 0.4, 8, 20),
    ("HM-203", "Non-stick Cookware Set", "Home & Kitchen", 3999, .63, .58, .08, .22, 10.6, 15, 5),
    ("FT-301", "Yoga Mat", "Fitness", 999, .48, 1.05, .16, .30, 0.2, 7, 25),
    ("FT-302", "Resistance Bands", "Fitness", 699, .42, 1.15, .20, .26, 0.3, 6, 25),
    ("FT-303", "Smart Water Bottle", "Fitness", 1299, .52, .66, .12, .34, 3.2, 9, 20),
    ("BT-401", "Vitamin C Serum", "Beauty", 899, .38, 1.10, .24, .18, 2.5, 7, 25),
    ("BT-402", "Hair Dryer", "Beauty", 2199, .57, .70, .07, .20, 10.5, 11, 10),
    ("BT-403", "Electric Toothbrush", "Beauty", 1799, .54, .78, .15, .15, 1.0, 9, 20),
]
CHANNELS = ["Online Store", "Marketplace", "Retail Partner"]
REGIONS = ["North", "South", "East", "West", "Central"]
# Deliberately injected synthetic shocks, retained only to score anomaly detection.
SHOCKS = {
    "2024-03-15": (0.42, "Synthetic fulfilment outage"),
    "2024-11-01": (2.35, "Synthetic festive flash sale"),
    "2025-02-14": (1.85, "Synthetic campaign spike"),
    "2025-06-20": (0.48, "Synthetic website outage"),
    "2025-10-18": (2.55, "Synthetic festive flash sale"),
    "2025-12-05": (0.55, "Synthetic logistics disruption"),
}


def generate_orders() -> tuple[pd.DataFrame, pd.DataFrame]:
    dates = pd.date_range(START, END, freq="D")
    n_customers = 16000
    join_offsets = RNG.integers(-180, len(dates), n_customers)
    customer_join = START + pd.to_timedelta(join_offsets, unit="D")
    segment_names = RNG.choice(["Value", "Regular", "Premium"], n_customers, p=[.42, .43, .15])
    propensity = np.where(segment_names == "Premium", 2.4,
                          np.where(segment_names == "Regular", 1.25, .72)) * RNG.lognormal(0, .45, n_customers)
    customer_region = RNG.choice(REGIONS, n_customers, p=[.27, .29, .14, .20, .10])

    weights_base = np.array([p[5] for p in PRODUCTS], dtype=float)
    rows: list[dict] = []
    order_id = 100001
    for day_idx, date in enumerate(dates):
        dow_factor = [0.92, .90, .95, 1.0, 1.08, 1.28, 1.22][date.dayofweek]
        annual = 1 + .18 * np.sin(2 * np.pi * (date.dayofyear - 285) / 365.25)
        growth = 1 + .00045 * day_idx
        shock = SHOCKS.get(str(date.date()), (1.0, ""))[0]
        n_orders = RNG.poisson(58 * dow_factor * annual * growth * shock)

        sku_w = weights_base.copy()
        for i, p in enumerate(PRODUCTS):
            sku_w[i] *= (1 + p[6]) ** (day_idx / 365.25)
            sku_w[i] *= 1 + p[7] * np.sin(2 * np.pi * date.dayofyear / 365.25 - p[8])
            if shock > 1 and p[2] in {"Electronics", "Beauty"}:
                sku_w[i] *= 1.35
        sku_w = np.clip(sku_w, .01, None)
        sku_w /= sku_w.sum()

        eligible = np.flatnonzero(customer_join <= date)
        cust_p = propensity[eligible] / propensity[eligible].sum()
        customers = RNG.choice(eligible, size=n_orders, replace=True, p=cust_p)
        skus = RNG.choice(len(PRODUCTS), size=n_orders, p=sku_w)
        for cust, sku_idx in zip(customers, skus):
            p = PRODUCTS[int(sku_idx)]
            channel = RNG.choice(CHANNELS, p=[.52, .33, .15])
            qty = int(RNG.choice([1, 2, 3, 4], p=[.76, .17, .05, .02]))
            base_discount = {"Online Store": .08, "Marketplace": .13, "Retail Partner": .04}[channel]
            discount = float(np.clip(RNG.normal(base_discount + (.16 if shock > 1 else 0), .035), 0, .42))
            price = p[3] * float(RNG.normal(1, .015))
            gross = price * qty
            net_before_return = gross * (1 - discount)
            returned = bool(RNG.random() < (.055 if channel == "Marketplace" else .035))
            net_revenue = 0.0 if returned else net_before_return
            cogs = 0.0 if returned else price * p[4] * qty
            rows.append({
                "order_id": order_id, "order_date": date, "customer_id": f"C{cust+1:05d}",
                "customer_segment": segment_names[cust], "region": customer_region[cust],
                "channel": channel, "sku": p[0], "product": p[1], "category": p[2],
                "quantity": qty, "unit_price_inr": round(price, 2),
                "discount_pct": round(discount, 4), "gross_revenue_inr": round(gross, 2),
                "net_revenue_inr": round(net_revenue, 2), "cogs_inr": round(cogs, 2),
                "gross_profit_inr": round(net_revenue - cogs, 2), "returned": returned,
                "data_type": "SYNTHETIC",
            })
            order_id += 1
    orders = pd.DataFrame(rows).sort_values(["order_date", "order_id"]).reset_index(drop=True)
    truth = pd.DataFrame([
        {"date": pd.Timestamp(d), "shock_multiplier": v[0], "injected_event": v[1], "data_type": "SYNTHETIC"}
        for d, v in SHOCKS.items()
    ])
    return orders, truth


def save_csv(df: pd.DataFrame, name: str) -> None:
    df.to_csv(OUT_DIR / name, index=False)


def kpi_tables(orders: pd.DataFrame):
    valid = orders[~orders.returned].copy()
    kpis = pd.DataFrame([{
        "data_type": "SYNTHETIC", "period_start": orders.order_date.min().date(),
        "period_end": orders.order_date.max().date(), "orders": len(orders),
        "customers": orders.customer_id.nunique(), "units_sold_net": int(valid.quantity.sum()),
        "gross_revenue_inr": orders.gross_revenue_inr.sum(),
        "net_revenue_inr": orders.net_revenue_inr.sum(),
        "gross_profit_inr": orders.gross_profit_inr.sum(),
        "gross_margin_pct": orders.gross_profit_inr.sum() / orders.net_revenue_inr.sum(),
        "aov_net_inr": orders.net_revenue_inr.sum() / len(orders),
        "return_rate_pct": orders.returned.mean(),
        "repeat_customer_rate_pct": (orders.groupby("customer_id").size() > 1).mean(),
        "avg_discount_pct": orders.discount_pct.mean(),
    }])
    orders["month"] = orders.order_date.dt.to_period("M").dt.to_timestamp()
    monthly = orders.groupby("month").agg(
        orders=("order_id", "count"), customers=("customer_id", "nunique"),
        units=("quantity", lambda s: s[~orders.loc[s.index, "returned"]].sum()),
        net_revenue_inr=("net_revenue_inr", "sum"), gross_profit_inr=("gross_profit_inr", "sum"),
        returns=("returned", "sum")).reset_index()
    monthly["aov_net_inr"] = monthly.net_revenue_inr / monthly.orders
    monthly["gross_margin_pct"] = monthly.gross_profit_inr / monthly.net_revenue_inr
    monthly["return_rate_pct"] = monthly.returns / monthly.orders
    monthly["revenue_mom_pct"] = monthly.net_revenue_inr.pct_change()
    monthly["revenue_yoy_pct"] = monthly.net_revenue_inr.pct_change(12)

    def grouped(col):
        g = orders.groupby(col).agg(
            orders=("order_id", "count"), customers=("customer_id", "nunique"),
            net_revenue_inr=("net_revenue_inr", "sum"), gross_profit_inr=("gross_profit_inr", "sum"),
            avg_discount_pct=("discount_pct", "mean"), return_rate_pct=("returned", "mean")).reset_index()
        g["revenue_share_pct"] = g.net_revenue_inr / g.net_revenue_inr.sum()
        g["gross_margin_pct"] = g.gross_profit_inr / g.net_revenue_inr
        g["aov_net_inr"] = g.net_revenue_inr / g.orders
        return g.sort_values("net_revenue_inr", ascending=False)
    return kpis, monthly, grouped("category"), grouped("channel"), grouped("region"), grouped("customer_segment")


def cohort_and_rfm(orders: pd.DataFrame):
    df = orders.copy()
    df["order_month"] = df.order_date.dt.to_period("M")
    first = df.groupby("customer_id").order_month.min().rename("cohort_month")
    df = df.join(first, on="customer_id")
    df["month_number"] = (df.order_month - df.cohort_month).apply(lambda x: x.n)
    cohort_size = first.value_counts().rename("cohort_customers")
    cohort = df.groupby(["cohort_month", "month_number"]).agg(
        active_customers=("customer_id", "nunique"), orders=("order_id", "count"),
        net_revenue_inr=("net_revenue_inr", "sum")).reset_index()
    cohort = cohort.join(cohort_size, on="cohort_month")
    cohort["retention_pct"] = cohort.active_customers / cohort.cohort_customers
    cohort["revenue_per_cohort_customer_inr"] = cohort.net_revenue_inr / cohort.cohort_customers
    cohort["cohort_month"] = cohort.cohort_month.dt.to_timestamp().dt.date
    pivot = cohort.pivot(index="cohort_month", columns="month_number", values="retention_pct").reset_index()

    snapshot = orders.order_date.max() + pd.Timedelta(days=1)
    rfm = orders.groupby("customer_id").agg(
        last_order=("order_date", "max"), frequency=("order_id", "count"),
        monetary_inr=("net_revenue_inr", "sum"), segment=("customer_segment", "first"),
        region=("region", "first")).reset_index()
    rfm["recency_days"] = (snapshot - rfm.last_order).dt.days
    for col, ascending in [("recency_days", False), ("frequency", True), ("monetary_inr", True)]:
        ranks = rfm[col].rank(method="first", ascending=ascending)
        rfm[col.split("_")[0][0].upper() + "_score"] = pd.qcut(ranks, 5, labels=[1, 2, 3, 4, 5]).astype(int)
    rfm["rfm_score"] = rfm.R_score + rfm.F_score + rfm.M_score
    rfm["rfm_segment"] = np.select(
        [(rfm.R_score >= 4) & (rfm.F_score >= 4), (rfm.R_score <= 2) & (rfm.F_score >= 3),
         rfm.R_score >= 4, rfm.R_score <= 2],
        ["Champions", "At Risk", "Recent / Promising", "Hibernating"], default="Regular")
    summary = rfm.groupby("rfm_segment").agg(customers=("customer_id", "count"),
        revenue_inr=("monetary_inr", "sum"), avg_orders=("frequency", "mean"),
        avg_recency_days=("recency_days", "mean")).reset_index()
    summary["customer_share_pct"] = summary.customers / summary.customers.sum()
    summary["revenue_share_pct"] = summary.revenue_inr / summary.revenue_inr.sum()
    return cohort, pivot, rfm.drop(columns="last_order"), summary.sort_values("revenue_inr", ascending=False)


# ---------- forecasting ----------
def forecast_seasonal_naive(y: np.ndarray, horizon: int) -> np.ndarray:
    if len(y) >= 52:
        return np.array([y[-52 + (h % 52)] for h in range(horizon)], dtype=float)
    return np.repeat(y[-1], horizon)


def forecast_moving_average(y: np.ndarray, horizon: int, window: int = 4) -> np.ndarray:
    return np.repeat(np.mean(y[-window:]), horizon)


def forecast_holt(y: np.ndarray, horizon: int, alpha=.35, beta=.08) -> np.ndarray:
    level, trend = y[0], y[1] - y[0]
    for value in y[1:]:
        prev = level
        level = alpha * value + (1 - alpha) * (level + trend)
        trend = beta * (level - prev) + (1 - beta) * trend
    return np.maximum(level + trend * np.arange(1, horizon + 1), 0)


def _fourier_features(t: np.ndarray) -> np.ndarray:
    cols = [np.ones_like(t, dtype=float), t / 52]
    for k in (1, 2):
        cols += [np.sin(2 * np.pi * k * t / 52.1775), np.cos(2 * np.pi * k * t / 52.1775)]
    return np.column_stack(cols)


def forecast_trend_fourier(y: np.ndarray, horizon: int, ridge=2.0) -> np.ndarray:
    t = np.arange(len(y), dtype=float)
    x = _fourier_features(t)
    penalty = np.eye(x.shape[1]) * ridge
    penalty[0, 0] = 0
    coef = np.linalg.solve(x.T @ x + penalty, x.T @ y)
    future = _fourier_features(np.arange(len(y), len(y) + horizon, dtype=float))
    return np.maximum(future @ coef, 0)


MODELS = {
    "Seasonal Naive (52w)": forecast_seasonal_naive,
    "Moving Average (4w)": forecast_moving_average,
    "Holt Linear Trend": forecast_holt,
    "Trend + Fourier Ridge": forecast_trend_fourier,
}


def backtest_series(y: np.ndarray, horizon=4, origins=13) -> pd.DataFrame:
    rows = []
    # Origins end 16..4 weeks before the final observation (step 1 = 13 origins).
    for origin in range(len(y) - horizon - origins + 1, len(y) - horizon + 1):
        train, actual = y[:origin], y[origin:origin + horizon]
        for name, fn in MODELS.items():
            pred = np.maximum(fn(train, horizon), 0)
            for h in range(horizon):
                rows.append({"origin_index": origin, "horizon_week": h + 1, "model": name,
                             "actual_units": actual[h], "forecast_units": pred[h],
                             "error": pred[h] - actual[h], "abs_error": abs(pred[h] - actual[h])})
    return pd.DataFrame(rows)


def summarise_backtest(bt: pd.DataFrame, group_cols: list[str]) -> pd.DataFrame:
    records = []
    for keys, g in bt.groupby(group_cols):
        if not isinstance(keys, tuple):
            keys = (keys,)
        records.append(dict(zip(group_cols, keys), **{
            "observations": len(g), "mae_units": g.abs_error.mean(),
            "rmse_units": np.sqrt(np.mean(g.error ** 2)),
            "wape_pct": g.abs_error.sum() / g.actual_units.sum(),
            "bias_pct": g.error.sum() / g.actual_units.sum(),
            "smape_pct": np.mean(2 * g.abs_error / (g.actual_units + g.forecast_units).replace(0, np.nan)),
        }))
    out = pd.DataFrame(records)
    return out.sort_values(group_cols[:-1] + ["wape_pct"] if len(group_cols) > 1 else ["wape_pct"])


def forecasting(orders: pd.DataFrame):
    valid = orders[~orders.returned].copy()
    valid["week"] = valid.order_date.dt.to_period("W-SUN").dt.start_time
    # Exclude the incomplete final calendar week so it cannot bias training/backtests.
    weeks = pd.date_range(valid.week.min(), END - pd.Timedelta(days=6), freq="W-MON")
    # Period start_time for W-SUN is Monday; align explicitly.
    weekly_sku = (valid.groupby(["week", "sku", "product", "category"]).quantity.sum()
                  .rename("units").reset_index())
    frames, all_bt, forecasts = [], [], []
    for (sku, product, category), g in weekly_sku.groupby(["sku", "product", "category"]):
        s = g.set_index("week").units.reindex(weeks, fill_value=0).astype(float)
        bt = backtest_series(s.to_numpy())
        bt.insert(0, "sku", sku); bt.insert(1, "category", category)
        all_bt.append(bt)
        scores = summarise_backtest(bt, ["model"])
        best = scores.iloc[0].model
        pred = np.maximum(MODELS[best](s.to_numpy(), 8), 0)
        future_weeks = pd.date_range(weeks[-1] + pd.Timedelta(weeks=1), periods=8, freq="W-MON")
        residual_std = float(np.sqrt(np.mean(bt.loc[bt.model == best, "error"] ** 2)))
        for i, (wk, val) in enumerate(zip(future_weeks, pred), 1):
            forecasts.append({"week_start": wk.date(), "horizon_week": i, "sku": sku,
                              "product": product, "category": category, "model": best,
                              "forecast_units": val,
                              "forecast_std_units": residual_std * np.sqrt(i),
                              "lower_80_units": max(val - 1.282 * residual_std * np.sqrt(i), 0),
                              "upper_80_units": val + 1.282 * residual_std * np.sqrt(i),
                              "backtest_rmse_units": residual_std})
        frames.append(pd.DataFrame({"week_start": weeks.date, "sku": sku, "category": category,
                                    "actual_units": s.to_numpy()}))
    bt_all = pd.concat(all_bt, ignore_index=True)
    by_model = summarise_backtest(bt_all, ["model"])
    by_category_model = summarise_backtest(bt_all, ["category", "model"])
    forecast = pd.DataFrame(forecasts)
    category_forecast = forecast.groupby(["week_start", "horizon_week", "category"], as_index=False).agg(
        forecast_units=("forecast_units", "sum"),
        forecast_std_units=("forecast_std_units", lambda s: float(np.sqrt(np.sum(np.square(s))))))
    category_forecast["lower_80_units"] = np.maximum(
        category_forecast.forecast_units - 1.282 * category_forecast.forecast_std_units, 0)
    category_forecast["upper_80_units"] = (
        category_forecast.forecast_units + 1.282 * category_forecast.forecast_std_units)
    return pd.concat(frames), bt_all, by_model, by_category_model, forecast, category_forecast


def anomaly_detection(orders: pd.DataFrame, truth: pd.DataFrame):
    daily = orders.groupby("order_date").agg(orders=("order_id", "count"),
        net_revenue_inr=("net_revenue_inr", "sum"), units=("quantity", "sum")).reset_index()
    # Order count is less noisy than revenue (which also moves with basket mix),
    # so it is the detection signal; revenue is retained for business context.
    x = daily.orders.astype(float)
    daily["orders_rolling_median_28d"] = x.shift(1).rolling(28).median()
    prior_residual = x.shift(1) - daily.orders_rolling_median_28d.shift(1)
    mad = prior_residual.abs().rolling(28).median()
    daily["robust_z"] = 0.6745 * (x - daily.orders_rolling_median_28d) / mad.replace(0, np.nan)
    daily["deviation_from_median_pct"] = x / daily.orders_rolling_median_28d - 1
    daily["is_anomaly"] = (daily.robust_z.abs() >= 2.5) & (daily.deviation_from_median_pct.abs() >= .35)
    daily["anomaly_type"] = np.where(daily.robust_z > 0, "Spike", "Drop")
    daily.loc[~daily.is_anomaly, "anomaly_type"] = ""
    merged = daily.merge(truth, left_on="order_date", right_on="date", how="left").drop(columns="date")
    merged["injected_event"] = merged.injected_event.fillna("")
    tp = int((merged.is_anomaly & (merged.injected_event != "")).sum())
    fp = int((merged.is_anomaly & (merged.injected_event == "")).sum())
    fn = int((~merged.is_anomaly & (merged.injected_event != "")).sum())
    metrics = {"injected_events": int((merged.injected_event != "").sum()), "detected_anomalies": int(merged.is_anomaly.sum()),
               "true_positives": tp, "false_positives": fp, "false_negatives": fn,
               "precision": tp / (tp + fp) if tp + fp else 0, "recall": tp / (tp + fn) if tp + fn else 0}
    return merged, metrics


def inventory_plan(orders: pd.DataFrame, forecast: pd.DataFrame):
    product_info = {p[0]: p for p in PRODUCTS}
    revenue = orders.groupby("sku").net_revenue_inr.sum().sort_values(ascending=False)
    cum_share = revenue.cumsum() / revenue.sum()
    rows = []
    # Deterministic synthetic stock snapshot: 0.6-5.2 weeks of forecast cover.
    cover_rng = np.random.default_rng(7)
    for sku, g in forecast.groupby("sku"):
        p = product_info[sku]
        weekly = g.sort_values("horizon_week").forecast_units.to_numpy()
        avg_weekly = weekly.mean()
        lead_weeks = p[9] / 7
        review_weeks = 1.0
        demand_lead = avg_weekly * lead_weeks
        # Safety stock from backtest RMSE scaled to lead time, 95% service level.
        safety = 1.645 * float(g.backtest_rmse_units.iloc[0]) * np.sqrt(lead_weeks)
        reorder_point = demand_lead + safety
        target = avg_weekly * (lead_weeks + review_weeks) + safety
        weeks_cover = float(cover_rng.uniform(.6, 5.2))
        on_hand = int(round(avg_weekly * weeks_cover))
        on_order = int(round(avg_weekly * cover_rng.choice([0, 0, .5, 1.0])))
        raw_order = max(target - on_hand - on_order, 0)
        order_qty = int(math.ceil(raw_order / p[10]) * p[10]) if raw_order > 0 else 0
        annual_demand = avg_weekly * 52
        unit_cost = p[3] * p[4]
        eoq = math.sqrt(2 * annual_demand * 2500 / (unit_cost * .22))
        abc = "A" if cum_share[sku] <= .70 else ("B" if cum_share[sku] <= .90 else "C")
        risk = "High" if weeks_cover < lead_weeks else ("Medium" if weeks_cover < lead_weeks + 1 else "Low")
        rows.append({
            "sku": sku, "product": p[1], "category": p[2], "abc_class": abc,
            "avg_forecast_units_per_week": avg_weekly, "lead_time_days": p[9],
            "on_hand_units_synthetic": on_hand, "on_order_units_synthetic": on_order,
            "weeks_of_cover": on_hand / avg_weekly if avg_weekly else np.nan,
            "demand_during_lead_units": demand_lead, "safety_stock_units_95pct": safety,
            "reorder_point_units": reorder_point, "target_stock_units": target,
            "recommended_order_units": order_qty, "pack_size": p[10],
            "eoq_units_reference": eoq, "unit_cost_inr": unit_cost,
            "recommended_order_value_inr": order_qty * unit_cost, "stockout_risk": risk,
            "action": "Order now" if order_qty > 0 and on_hand <= reorder_point else
                      ("Plan order" if order_qty > 0 else "No order needed"),
        })
    return pd.DataFrame(rows).sort_values(["stockout_risk", "recommended_order_value_inr"],
                                          key=lambda s: s.map({"High": 0, "Medium": 1, "Low": 2}) if s.name == "stockout_risk" else -s)


def charts(monthly, category, weekly_actual, category_forecast, daily, inventory, cohort_pivot):
    plt.rcParams.update({"figure.figsize": (10, 5.2), "axes.grid": True, "grid.alpha": .25})
    fig, ax = plt.subplots()
    ax.plot(monthly.month, monthly.net_revenue_inr / 1e5, marker="o", label="Net revenue (₹ lakh)")
    ax2 = ax.twinx(); ax2.bar(monthly.month, monthly.orders, width=22, alpha=.18, label="Orders")
    ax.set_title("Monthly net revenue and orders (SYNTHETIC data)"); ax.set_ylabel("₹ lakh"); ax2.set_ylabel("Orders")
    fig.tight_layout(); fig.savefig(CHART_DIR / "01_monthly_revenue_orders.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots()
    c = category.sort_values("net_revenue_inr")
    ax.barh(c.category, c.net_revenue_inr / 1e5)
    for i, (_, r) in enumerate(c.iterrows()):
        ax.text(r.net_revenue_inr / 1e5 + .15, i, f"margin {r.gross_margin_pct:.0%}", va="center")
    ax.set_xlabel("Net revenue (₹ lakh)"); ax.set_title("Category revenue and gross margin (SYNTHETIC)")
    fig.tight_layout(); fig.savefig(CHART_DIR / "02_category_revenue_margin.png", dpi=160); plt.close(fig)

    total_actual = weekly_actual.groupby("week_start").actual_units.sum().tail(30)
    total_fc = category_forecast.groupby("week_start").agg(
        forecast_units=("forecast_units", "sum"),
        forecast_std_units=("forecast_std_units", lambda s: float(np.sqrt(np.sum(np.square(s))))))
    total_fc["lower"] = total_fc.forecast_units - 1.282 * total_fc.forecast_std_units
    total_fc["upper"] = total_fc.forecast_units + 1.282 * total_fc.forecast_std_units
    fig, ax = plt.subplots()
    ax.plot(pd.to_datetime(total_actual.index), total_actual.values, label="Actual units")
    ax.plot(pd.to_datetime(total_fc.index), total_fc.forecast_units, marker="o", label="8-week forecast")
    ax.fill_between(pd.to_datetime(total_fc.index), total_fc.lower, total_fc.upper, alpha=.2, label="Approx. 80% interval")
    ax.set_title("Weekly unit demand: recent actuals and forecast (SYNTHETIC)"); ax.legend()
    fig.tight_layout(); fig.savefig(CHART_DIR / "03_demand_forecast.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.plot(daily.order_date, daily.net_revenue_inr / 1e5, lw=.9, label="Daily net revenue")
    anom = daily[daily.is_anomaly]
    ax.scatter(anom.order_date, anom.net_revenue_inr / 1e5, color="red", s=28, label="Detected anomaly")
    ax.set_ylabel("₹ lakh"); ax.set_title("Daily revenue anomaly detection (SYNTHETIC)"); ax.legend()
    fig.tight_layout(); fig.savefig(CHART_DIR / "04_anomaly_detection.png", dpi=160); plt.close(fig)

    inv = inventory.sort_values("weeks_of_cover")
    colors = inv.stockout_risk.map({"High": "#c0392b", "Medium": "#e67e22", "Low": "#27ae60"})
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(inv["sku"] + " " + inv["product"], inv.weeks_of_cover, color=colors)
    ax.axvline(1, color="black", ls="--", lw=1)
    ax.set_xlabel("Weeks of cover at forecast demand")
    ax.set_title("Inventory cover and stockout risk (SYNTHETIC stock snapshot)")
    fig.tight_layout(); fig.savefig(CHART_DIR / "05_inventory_cover_risk.png", dpi=160); plt.close(fig)

    heat = cohort_pivot.set_index("cohort_month").iloc[:, :12]
    fig, ax = plt.subplots(figsize=(11, 7))
    im = ax.imshow(heat.to_numpy(dtype=float), aspect="auto", cmap="YlGnBu", vmin=0, vmax=.45)
    ax.set_xticks(range(len(heat.columns)), heat.columns)
    ax.set_yticks(range(len(heat.index)), heat.index)
    ax.set_xlabel("Months since first order"); ax.set_ylabel("Cohort month")
    ax.set_title("Cohort repeat-purchase retention (SYNTHETIC)")
    fig.colorbar(im, ax=ax, label="Active customers / cohort")
    fig.tight_layout(); fig.savefig(CHART_DIR / "06_cohort_retention_heatmap.png", dpi=160); plt.close(fig)


def main():
    orders, truth = generate_orders()
    orders.to_csv(DATA_DIR / "synthetic_orders.csv", index=False)
    truth.to_csv(DATA_DIR / "synthetic_injected_anomalies.csv", index=False)

    kpis, monthly, category, channel, region, segment = kpi_tables(orders)
    cohort, cohort_pivot, rfm, rfm_summary = cohort_and_rfm(orders)
    weekly_actual, bt_detail, bt_model, bt_category, forecast, category_forecast = forecasting(orders)
    daily, anomaly_metrics = anomaly_detection(orders, truth)
    inventory = inventory_plan(orders, forecast)
    charts(monthly, category, weekly_actual, category_forecast, daily, inventory, cohort_pivot)

    outputs = {
        "kpi_summary.csv": kpis, "monthly_kpis.csv": monthly, "category_kpis.csv": category,
        "channel_kpis.csv": channel, "region_kpis.csv": region, "customer_segment_kpis.csv": segment,
        "cohort_retention_long.csv": cohort, "cohort_retention_pivot.csv": cohort_pivot,
        "customer_rfm.csv": rfm, "rfm_segment_summary.csv": rfm_summary,
        "weekly_actual_units_by_sku.csv": weekly_actual, "forecast_backtest_detail.csv": bt_detail,
        "forecast_backtest_by_model.csv": bt_model, "forecast_backtest_by_category_model.csv": bt_category,
        "sku_demand_forecast_8w.csv": forecast, "category_demand_forecast_8w.csv": category_forecast,
        "daily_anomaly_detection.csv": daily, "inventory_reorder_plan.csv": inventory,
    }
    for name, df in outputs.items():
        save_csv(df, name)

    with pd.ExcelWriter(OUT_DIR / "sales_forecasting_inventory_workbook.xlsx", engine="openpyxl") as xl:
        for sheet, df in [("KPI Summary", kpis), ("Monthly KPIs", monthly), ("Category", category),
                          ("Channel", channel), ("Region", region), ("Cohort Retention", cohort_pivot),
                          ("RFM Summary", rfm_summary), ("Backtest Models", bt_model),
                          ("SKU Forecast 8w", forecast), ("Inventory Plan", inventory),
                          ("Anomalies", daily[daily.is_anomaly])]:
            df.to_excel(xl, sheet_name=sheet, index=False)
            ws = xl.sheets[sheet]
            ws.freeze_panes = "A2"
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width = min(max(len(str(col[0].value)) + 2, 13), 34)

    best_model = bt_model.iloc[0]
    k = kpis.iloc[0]
    top_category, top_channel = category.iloc[0], channel.iloc[0]
    high_risk = inventory[inventory.stockout_risk == "High"]
    order_now = inventory[inventory.action == "Order now"]
    metrics = {
        "data_type": "SYNTHETIC", "orders": int(k.orders), "customers": int(k.customers),
        "net_revenue_inr": float(k.net_revenue_inr), "gross_margin_pct": float(k.gross_margin_pct),
        "aov_net_inr": float(k.aov_net_inr), "return_rate_pct": float(k.return_rate_pct),
        "repeat_customer_rate_pct": float(k.repeat_customer_rate_pct),
        "best_backtest_model": str(best_model.model), "best_model_wape_pct": float(best_model.wape_pct),
        "best_model_mae_units_per_sku_week": float(best_model.mae_units),
        "best_model_bias_pct": float(best_model.bias_pct),
        "forecast_8w_units": float(forecast.forecast_units.sum()),
        "anomaly_detection": anomaly_metrics,
        "high_stockout_risk_skus": int(len(high_risk)), "order_now_skus": int(len(order_now)),
        "recommended_order_value_inr": float(inventory.recommended_order_value_inr.sum()),
        "top_category": str(top_category.category), "top_category_revenue_share_pct": float(top_category.revenue_share_pct),
        "top_channel": str(top_channel.channel), "top_channel_revenue_share_pct": float(top_channel.revenue_share_pct),
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    report = f"""# Business Report — Sales Forecasting & Inventory Optimizer

> **Data disclaimer:** Every order, customer, stock level and shock in this project is synthetic and generated by `src/main.py`. Results demonstrate method only; they are not market or company evidence.

## Executive summary
- Analysed **{metrics['orders']:,} synthetic orders** from **{metrics['customers']:,} customers** (Jan 2024–Dec 2025).
- Net revenue was **₹{metrics['net_revenue_inr']:,.0f}**, gross margin **{metrics['gross_margin_pct']:.1%}**, net AOV **₹{metrics['aov_net_inr']:,.0f}**, return rate **{metrics['return_rate_pct']:.1%}**, and repeat-customer rate **{metrics['repeat_customer_rate_pct']:.1%}**.
- **{metrics['top_category']}** was the largest category ({metrics['top_category_revenue_share_pct']:.1%} of net revenue); **{metrics['top_channel']}** was the largest channel ({metrics['top_channel_revenue_share_pct']:.1%}).
- In rolling-origin backtesting, **{metrics['best_backtest_model']}** performed best overall with **{metrics['best_model_wape_pct']:.1%} WAPE**, MAE of **{metrics['best_model_mae_units_per_sku_week']:.1f} units per SKU-week**, and bias of **{metrics['best_model_bias_pct']:+.1%}**.
- The next-8-week SKU forecast totals **{metrics['forecast_8w_units']:,.0f} units**.
- Anomaly detection found **{anomaly_metrics['detected_anomalies']}** unusual days and recovered **{anomaly_metrics['true_positives']} of {anomaly_metrics['injected_events']}** injected synthetic shocks (precision {anomaly_metrics['precision']:.1%}, recall {anomaly_metrics['recall']:.1%}).
- **{metrics['high_stockout_risk_skus']} SKUs** are at high stockout risk in the synthetic stock snapshot; **{metrics['order_now_skus']} SKUs** need ordering now. Total recommended replenishment value is **₹{metrics['recommended_order_value_inr']:,.0f}** at synthetic unit cost.

## Business recommendations
1. **Protect availability first:** order the “Order now” SKUs in `inventory_reorder_plan.csv`, prioritising ABC-A and high-risk items; review cover weekly against the 8-week forecast rather than using a fixed monthly buy.
2. **Use the backtested model, but monitor bias:** WAPE is the headline accuracy measure because it weights high-volume SKUs correctly. Re-run the rolling backtest monthly and switch models only when the improvement persists across origins, not on one week.
3. **Treat anomalies as investigation triggers:** spikes may be campaigns or festive demand; drops may be outages, stockouts or tracking failures. Tag the cause before including/excluding the day from future training data.
4. **Grow repeat revenue:** use RFM “Champions” for early access/referrals and “At Risk” for win-back offers; compare cohort retention by acquisition month before increasing acquisition spend.
5. **Manage channel economics, not just revenue:** compare margin, discount and return rate by channel in `channel_kpis.csv`; shift promotion budget only where incremental margin after returns is positive.
6. **Segment inventory policy:** A-class SKUs get tighter review and higher service levels; C-class SKUs can use larger packs/less frequent review to reduce handling cost. EOQ is shown as a reference, while the recommended order also respects lead time, review period, safety stock and pack size.

## Method in brief
KPI and segment analysis → monthly cohort retention and RFM → weekly SKU demand forecasting → 13-origin, 4-week-horizon rolling backtest of four models → robust rolling-median/MAD anomaly detection → safety stock, reorder point, target stock and pack-rounded replenishment recommendations.

## Limitations
Synthetic demand cannot validate real customer behaviour. A production version would need real orders, promotions, price changes, stockouts/censoring, supplier lead-time variability, warehouse constraints and margin after fulfilment/marketing costs.
"""
    (OUT_DIR / "business_report.md").write_text(report, encoding="utf-8")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()

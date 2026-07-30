"""
Generates a synthetic e-commerce customer interaction dataset.

Note: This dataset is synthetically generated to demonstrate the analysis
pipeline (cohort segmentation, EDA, demand forecasting) end-to-end, since
the original company data behind this project is proprietary. The
structure and signal patterns mimic real marketplace interaction data
(search, click, add-to-cart, purchase events).
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

np.random.seed(42)

N_CUSTOMERS = 6000
N_DAYS = 365
START_DATE = datetime(2025, 1, 1)
CATEGORIES = ["Electronics", "Home & Kitchen", "Apparel", "Beauty", "Sports", "Books"]

# Category-specific seasonality: month-of-year multiplier (1.0 = baseline demand)
SEASONALITY = {
    "Electronics":    [1.0, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 0.9, 1.0, 1.2, 1.6, 2.0],
    "Home & Kitchen":  [0.9, 0.9, 1.0, 1.1, 1.1, 1.0, 1.0, 1.0, 1.0, 1.1, 1.3, 1.4],
    "Apparel":         [0.8, 0.8, 1.1, 1.2, 1.1, 1.0, 0.9, 1.1, 1.2, 1.0, 1.1, 1.3],
    "Beauty":          [1.0, 1.3, 1.0, 0.9, 1.1, 0.9, 0.9, 0.9, 0.9, 0.9, 1.1, 1.4],
    "Sports":          [1.3, 1.2, 1.2, 1.1, 1.0, 0.9, 0.9, 0.9, 1.0, 1.0, 0.9, 1.0],
    "Books":           [1.0, 1.0, 1.0, 1.0, 0.9, 1.0, 1.1, 1.2, 1.1, 1.0, 1.0, 1.2],
}
# Weekend multiplier by weekday index (Mon=0 ... Sun=6)
DOW_MULTIPLIER = [0.9, 0.9, 0.95, 1.0, 1.05, 1.3, 1.2]

def generate_customers(n):
    signup_days = np.random.randint(0, N_DAYS, size=n)
    signup_dates = [START_DATE + timedelta(days=int(d)) for d in signup_days]
    segments_true = np.random.choice(
        ["casual", "regular", "power"], size=n, p=[0.55, 0.33, 0.12]
    )
    return pd.DataFrame({
        "customer_id": [f"C{100000+i}" for i in range(n)],
        "signup_date": signup_dates,
        "_true_segment": segments_true,  # hidden ground truth, dropped before export
    })

def generate_events(customers):
    rows = []
    activity_rate = {"casual": 0.02, "regular": 0.08, "power": 0.22}
    conv_rate = {"casual": 0.03, "regular": 0.07, "power": 0.14}

    for _, cust in customers.iterrows():
        days_active = (START_DATE + timedelta(days=N_DAYS) - cust["signup_date"]).days
        n_events = np.random.poisson(activity_rate[cust["_true_segment"]] * days_active)
        n_events = max(n_events, 1)

        event_offsets = np.sort(np.random.randint(0, max(days_active, 1), size=n_events))
        for offset in event_offsets:
            event_date = cust["signup_date"] + timedelta(days=int(offset))
            if event_date > START_DATE + timedelta(days=N_DAYS):
                continue
            category = np.random.choice(CATEGORIES)
            month_idx = event_date.month - 1
            dow_idx = event_date.weekday()
            seasonal_mult = SEASONALITY[category][month_idx] * DOW_MULTIPLIER[dow_idx]

            event_type = np.random.choice(
                ["search", "click", "add_to_cart", "purchase"],
                p=[0.45, 0.32, 0.15, 0.08],
            )
            is_purchase = 1 if event_type == "purchase" else 0
            purchase_threshold = conv_rate[cust["_true_segment"]] * 6 * seasonal_mult
            if is_purchase and np.random.rand() > purchase_threshold:
                event_type = "add_to_cart"
                is_purchase = 0
            elif not is_purchase and np.random.rand() < (purchase_threshold - conv_rate[cust["_true_segment"]] * 6) * 0.5:
                # extra seasonal lift can convert some browsing events too
                event_type = "purchase"
                is_purchase = 1

            order_value = 0.0
            if is_purchase:
                base_price = {"Electronics": 180, "Home & Kitchen": 60, "Apparel": 45,
                              "Beauty": 30, "Sports": 55, "Books": 18}[category]
                order_value = round(np.random.gamma(3, base_price / 3), 2)

            rows.append({
                "customer_id": cust["customer_id"],
                "event_date": event_date.date().isoformat(),
                "category": category,
                "event_type": event_type,
                "order_value": order_value,
            })

    return pd.DataFrame(rows)

if __name__ == "__main__":
    customers = generate_customers(N_CUSTOMERS)
    events = generate_events(customers)

    customers_export = customers.drop(columns=["_true_segment"]).copy()
    customers_export["signup_date"] = customers_export["signup_date"].dt.date.astype(str)

    customers_export.to_csv("data/customers.csv", index=False)
    events.to_csv("data/interactions.csv", index=False)

    print(f"Generated {len(customers_export)} customers and {len(events)} interaction events.")

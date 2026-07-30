# Customer Behavior Analysis & Demand Forecasting

Analyzing e-commerce customer interaction data to identify high-value customer segments
and forecast product demand for smarter inventory planning.

![funnel](images/funnel.png)

## Problem

An e-commerce platform wanted to answer two questions:
1. **Who are our most valuable customers**, and how should we prioritize engagement/retention spend?
2. **How much demand should we expect per product category next week**, to avoid overstock and stockouts?

## Approach

1. **EDA** — mapped the full interaction funnel (search → click → add-to-cart → purchase),
   category-level revenue, and weekly purchase trends.
2. **Cohort Segmentation (RFM)** — scored customers on Recency, Frequency, and Monetary
   value to split them into High-Value, Regular, and At-Risk segments.
3. **Demand Forecasting** — engineered lag and rolling-average features per category and
   trained a Random Forest Regressor to forecast weekly purchase volume.

## Key Results

- **High-value customers are ~28% of purchasers but drive ~64% of revenue** — a clear
  target for retention and loyalty spend rather than broad campaigns.
- **Search-to-purchase conversion sits around 21%**, with clear category-level differences
  in funnel drop-off.
- **Demand forecasting model reaches R² ≈ 0.72** on held-out weeks, with recent trailing
  demand (1-week lag, 4-week rolling average) as the strongest predictors — and seasonality
  features adding the most value during category-specific peak periods.

| Segmentation | Demand Forecast |
|---|---|
| ![segments](images/rfm_segments.png) | ![forecast](images/actual_vs_predicted.png) |

## Tech Stack

`Python` `Pandas` `NumPy` `Scikit-learn` `Matplotlib` `Seaborn` `Jupyter`

## Repo Structure

```
customer-behavior-demand-forecasting/
├── data/                    # Synthetic dataset (see note below)
│   ├── customers.csv
│   └── interactions.csv
├── notebooks/
│   └── customer_behavior_demand_forecasting.ipynb   # Full analysis, run top to bottom
├── src/
│   ├── generate_data.py     # Generates the synthetic dataset
│   └── build_notebook.py    # Programmatically builds the notebook
├── images/                  # Saved chart outputs
├── requirements.txt
└── README.md
```

## How to Run

```bash
git clone https://github.com/YOUR-USERNAME/customer-behavior-demand-forecasting.git
cd customer-behavior-demand-forecasting
pip install -r requirements.txt
python src/generate_data.py               # regenerate the dataset (optional, already included)
jupyter notebook notebooks/customer_behavior_demand_forecasting.ipynb
```

## A Note on the Data

This project uses a **synthetically generated dataset** (`src/generate_data.py`) built to
mirror the structure and statistical patterns of real marketplace interaction logs — since
the original company data behind this analysis is proprietary and can't be shared publicly.
The segmentation methodology, feature engineering, and forecasting approach reflect the
actual techniques used in production work; only the underlying data is simulated.

## Next Steps

- Incorporate promotional calendar and marketing spend as forecasting features
- Add price elasticity modeling to the segmentation
- Automate the pipeline as a scheduled weekly report

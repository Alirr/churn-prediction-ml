"""Generate a synthetic telecom customer-churn dataset.

The data is simulated (no real customers) but built with realistic structure:
month-to-month contracts, fiber internet, short tenure and electronic-check
payments raise churn risk; long contracts, tech support and online security
lower it. Swap `data/churn.csv` for a real dataset (e.g. the IBM Telco churn
dataset on Kaggle) and `train.py` will work with minimal changes.

Usage:
    python src/generate_data.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

TARGET_CHURN_RATE = 0.265
SEED = 42


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate(n: int = 7000, seed: int = SEED) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    contract = rng.choice(["Month-to-month", "One year", "Two year"], n, p=[0.55, 0.21, 0.24])
    internet = rng.choice(["DSL", "Fiber optic", "No"], n, p=[0.34, 0.44, 0.22])

    # Longer contracts -> longer tenures
    tenure = np.where(
        contract == "Month-to-month",
        rng.gamma(2.0, 10.0, n),
        rng.gamma(4.0, 12.0, n),
    )
    tenure = np.clip(np.round(tenure), 1, 72).astype(int)

    def addon(p_yes: float) -> np.ndarray:
        yes_no = rng.choice(["Yes", "No"], n, p=[p_yes, 1 - p_yes])
        return np.where(internet == "No", "No internet service", yes_no)

    tech_support = addon(0.30)
    online_security = addon(0.31)
    streaming = addon(0.45)

    base = np.select([internet == "No", internet == "DSL"], [20.0, 45.0], default=78.0)
    extras = (
        10 * (tech_support == "Yes")
        + 8 * (online_security == "Yes")
        + 12 * (streaming == "Yes")
    )
    monthly = np.round(base + extras + rng.normal(0, 4, n), 2).clip(18, 125)

    payment = rng.choice(
        ["Electronic check", "Mailed check", "Bank transfer", "Credit card"],
        n,
        p=[0.34, 0.23, 0.22, 0.21],
    )
    paperless = rng.choice(["Yes", "No"], n, p=[0.59, 0.41])
    senior = rng.choice([0, 1], n, p=[0.84, 0.16])
    partner = rng.choice(["Yes", "No"], n, p=[0.48, 0.52])
    dependents = rng.choice(["Yes", "No"], n, p=[0.30, 0.70])
    tickets = rng.poisson(np.where(internet == "Fiber optic", 1.4, 0.8))

    total = np.round(monthly * tenure * rng.uniform(0.95, 1.05, n), 2)

    # ---- churn mechanism (logit) -------------------------------------------------
    logit = (
        np.select([contract == "Month-to-month", contract == "One year"], [1.1, -0.3], default=-1.3)
        + np.select([internet == "Fiber optic", internet == "No"], [0.7, -0.6], default=0.0)
        - 0.035 * tenure
        + 0.012 * (monthly - 65)
        - 0.5 * (tech_support == "Yes")
        - 0.4 * (online_security == "Yes")
        + 0.5 * (payment == "Electronic check")
        + 0.25 * (paperless == "Yes")
        + 0.3 * senior
        - 0.3 * (dependents == "Yes")
        + 0.25 * tickets
        + rng.normal(0, 0.6, n)  # unexplained noise so the problem isn't trivially separable
    )

    # Calibrate the intercept so the overall churn rate hits the target
    lo, hi = -6.0, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if _sigmoid(logit + mid).mean() > TARGET_CHURN_RATE:
            hi = mid
        else:
            lo = mid
    churn = rng.random(n) < _sigmoid(logit + (lo + hi) / 2)

    df = pd.DataFrame(
        {
            "customer_id": [f"C{100000 + i}" for i in range(n)],
            "tenure_months": tenure,
            "contract": contract,
            "internet_service": internet,
            "tech_support": tech_support,
            "online_security": online_security,
            "streaming_services": streaming,
            "payment_method": payment,
            "paperless_billing": paperless,
            "senior_citizen": senior,
            "partner": partner,
            "dependents": dependents,
            "support_tickets_90d": tickets,
            "monthly_charges": monthly,
            "total_charges": total,
            "churn": np.where(churn, "Yes", "No"),
        }
    )

    # Realistic mess: a few missing total_charges (new customers / billing glitches)
    missing_idx = rng.choice(n, size=int(0.003 * n), replace=False)
    df.loc[missing_idx, "total_charges"] = np.nan
    return df


if __name__ == "__main__":
    out = Path(__file__).resolve().parents[1] / "data" / "churn.csv"
    out.parent.mkdir(exist_ok=True)
    data = generate()
    data.to_csv(out, index=False)
    print(f"Saved {len(data):,} rows to {out}")
    print(f"Churn rate: {(data['churn'] == 'Yes').mean():.1%}")

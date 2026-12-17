"""Build the JSON behind the live Retail Demand Forecasting dashboard.

A like-for-like walk-forward evaluation on UCI Online Retail II:

  * the repo's cleaning rules (drop cancellations, returns, zero prices, duplicates),
    plus dropping order lines that a cancellation exactly reverses
  * the 20 highest-volume SKUs, as daily series on the shop's trading calendar
    (it never trades on Saturdays; trading days with no sale for a SKU are 0)
  * 12 forecast origins, every 14 trading days through 2011, each forecasting
    the next 14 trading days using only data up to the origin
  * every model sees the same SKUs, origins and horizon:
      - Seasonal naive: same weekday, most recent week
      - Moving average: mean of the last 28 trading days
      - Prophet: per SKU, the repo's settings (configs/default.yaml)
      - XGBoost: one global model, direct multi-horizon, trained only on
        origins before the one being forecast, target scaled by each SKU's
        28-day mean
  * WAPE (sum |error| / sum actual) is the headline metric

Run from the repo root:  python web/build_data.py data/raw/online_retail_II.xlsx
Requires: pandas, openpyxl, numpy, xgboost, prophet
"""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb

logging.getLogger("prophet").setLevel(logging.ERROR)
logging.getLogger("cmdstanpy").setLevel(logging.ERROR)
from prophet import Prophet  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "web" / "data" / "retail.json"
N_SKUS, H, N_ORIGINS, STEP = 20, 14, 12, 14
MODELS = ["Seasonal naive", "Moving average", "Prophet", "XGBoost"]
N_CANCELLED_UNITS = 0


def load(path: str) -> pd.DataFrame:
    sheets = pd.read_excel(path, sheet_name=None, dtype={"Invoice": str, "StockCode": str, "Description": str, "Customer ID": str})
    df = pd.concat(sheets.values(), ignore_index=True)
    df.columns = [c.lower().replace(" ", "_") for c in df.columns]
    # One addition to the repo's rules: drop an order line that a later cancellation reverses exactly
    # (same customer, SKU and quantity). Without it, two single orders of 80,995 and 74,215 units that
    # were cancelled the same day rank among the "top SKUs".
    canc = df[df.invoice.str.startswith("C")]
    key = ["customer_id", "stockcode", "quantity"]
    rev = canc.assign(quantity=-canc.quantity)[key].dropna().drop_duplicates().assign(_cancelled=True)
    df = df.merge(rev, on=key, how="left")
    global N_CANCELLED_UNITS
    N_CANCELLED_UNITS = int(df.loc[df._cancelled.eq(True) & (df.quantity > 0), "quantity"].sum())
    df = df[df._cancelled.isna()].drop(columns="_cancelled")
    df = df[~df.invoice.str.startswith("C") & (df.quantity > 0) & (df.price > 0)].drop_duplicates()
    df["date"] = df.invoicedate.dt.normalize()
    df["revenue"] = df.quantity * df.price
    return df


def features(Y: np.ndarray, o: int, wd: np.ndarray, month: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rows (sku, h) of features known at origin index o (last observed day = o)."""
    hist = Y[:, : o + 1]
    m28 = hist[:, -28:].mean(1)
    m7 = hist[:, -7:].mean(1)
    sd28 = hist[:, -28:].std(1)
    last = hist[:, -1]
    scale = m28 + 1.0
    rows = []
    for h in range(1, H + 1):
        t = o + h
        same = np.array([hist[s, [i for i in range(o, max(o - 60, -1), -1) if wd[i] == wd[t]][:4]].mean() for s in range(Y.shape[0])])
        rows.append(np.column_stack([np.full(Y.shape[0], h), np.full(Y.shape[0], wd[t]), np.full(Y.shape[0], month[t]),
                                     m7 / scale, sd28 / scale, last / scale, same / scale, np.log1p(m28)]))
    return np.vstack(rows), np.tile(scale, H)


def main(path: str) -> None:
    df = load(path)
    cal = pd.DatetimeIndex(sorted(df.date.unique()))
    wd, month = cal.dayofweek.values, cal.month.values
    qty = df.groupby(["stockcode", "date"]).quantity.sum()
    top = qty.groupby("stockcode").sum().sort_values(ascending=False).head(N_SKUS).index.tolist()
    desc = df[df.stockcode.isin(top)].groupby("stockcode").description.agg(lambda s: s.mode().iat[0]).to_dict()
    Y = np.vstack([qty.loc[s].reindex(cal, fill_value=0).values for s in top]).astype(float)
    T = len(cal)
    origins = [T - H - 1 - STEP * k for k in range(N_ORIGINS)][::-1]

    preds = {m: np.zeros((len(top), len(origins), H)) for m in MODELS}
    actual = np.zeros((len(top), len(origins), H))
    for j, o in enumerate(origins):
        actual[:, j] = Y[:, o + 1 : o + 1 + H]
        for h in range(1, H + 1):
            t = o + h
            last_same = next(i for i in range(o, o - 40, -1) if wd[i] == wd[t])  # holiday weeks can skip a weekday
            preds["Seasonal naive"][:, j, h - 1] = Y[:, last_same]
        preds["Moving average"][:, j] = Y[:, o - 27 : o + 1].mean(1, keepdims=True)

        # XGBoost: train on every earlier origin whose horizon ends before o
        Xs, ys = [], []
        for o2 in range(60, o - H + 1, 2):
            X2, sc2 = features(Y, o2, wd, month)
            Xs.append(X2)
            ys.append(np.concatenate([Y[:, o2 + h] for h in range(1, H + 1)]) / sc2)
        model = xgb.XGBRegressor(n_estimators=400, max_depth=5, learning_rate=0.03, subsample=0.8,
                                 colsample_bytree=0.8, objective="reg:absoluteerror", random_state=42)
        model.fit(np.vstack(Xs), np.concatenate(ys))
        Xo, sco = features(Y, o, wd, month)
        p = np.clip(model.predict(Xo) * sco, 0, None)
        preds["XGBoost"][:, j] = p.reshape(H, len(top)).T

        for s in range(len(top)):
            hist = pd.DataFrame({"ds": cal[: o + 1], "y": Y[s, : o + 1]})
            m = Prophet(yearly_seasonality=True, weekly_seasonality=True, daily_seasonality=False,
                        seasonality_mode="multiplicative", changepoint_prior_scale=0.05,
                        seasonality_prior_scale=10.0, n_changepoints=25, uncertainty_samples=0)
            m.fit(hist)
            fc = m.predict(pd.DataFrame({"ds": cal[o + 1 : o + 1 + H]}))
            preds["Prophet"][s, j] = np.clip(fc.yhat.values, 0, None)
        print(f"origin {j + 1}/{len(origins)} {cal[o].date()}", flush=True)

    wape = lambda a, p: float(np.abs(a - p).sum() / a.sum())
    summary = []
    for m in MODELS:
        e = preds[m] - actual
        summary.append({"model": m, "wape": wape(actual, preds[m]), "mae": float(np.abs(e).mean()),
                        "bias": float(e.sum() / actual.sum()),
                        "byH": [wape(actual[:, :, h], preds[m][:, :, h]) for h in range(H)],
                        "byOrigin": [wape(actual[:, j], preds[m][:, j]) for j in range(len(origins))]})
    skus = []
    for s, code in enumerate(top):
        skus.append({
            "code": code, "name": str(desc[code]).strip().capitalize(), "total": int(Y[s].sum()),
            "zeroShare": float((Y[s] == 0).mean()), "maxDay": int(Y[s].max()),
            "wape": {m: wape(actual[s], preds[m][s]) for m in MODELS},
            "history": [round(v) for v in Y[s, origins[0] - 120 :]],
            "fc": {m: [[round(v, 1) for v in preds[m][s, j]] for j in range(len(origins))] for m in MODELS},
        })
    weekly = df.set_index("date").revenue.resample("W-SUN").sum()
    out = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "rows": int(len(df)), "skus": int(df.stockcode.nunique()), "customers": int(df.customer_id.nunique()),
        "countries": int(df.country.nunique()), "from": str(cal[0].date()), "to": str(cal[-1].date()),
        "tradingDays": T, "H": H, "cancelledUnits": N_CANCELLED_UNITS, "nSkus": N_SKUS, "topShare": float(Y.sum() / df.quantity.sum()),
        "calendar": [str(d.date()) for d in cal[origins[0] - 120 :]],
        "origins": [int(o - (origins[0] - 120)) for o in origins], "originDates": [str(cal[o].date()) for o in origins],
        "summary": summary, "sku": skus,
        "weekly": [{"d": str(d.date()), "v": round(float(v))} for d, v in weekly.items()],
        "weekday": {d: int(v) for d, v in df.groupby(df.date.dt.day_name()).quantity.sum().items()},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, separators=(",", ":")))
    print(f"wrote {OUT.relative_to(ROOT)} ({OUT.stat().st_size / 1024:.0f} KB)")
    for r in summary:
        print(f"  {r['model']:16s} WAPE {r['wape']:.3f}  MAE {r['mae']:.1f}  bias {r['bias']:+.3f}")


if __name__ == "__main__":
    main(sys.argv[1])

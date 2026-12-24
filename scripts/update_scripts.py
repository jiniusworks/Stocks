import io
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import requests
import yfinance as yf

OUT_PATH = Path("data/stocks.json")
NSE_NIFTY500_CSV = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"
NSE_ALL_CSV = "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv"


def cap_bucket(idx: int) -> str:
    if idx < 100:
        return "Large Cap"
    if idx < 250:
        return "Mid Cap"
    if idx < 500:
        return "Small Cap"
    return "Micro Cap"


def fetch_nse_universe(limit: int = 1000) -> list[dict]:
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"}
    rows: list[dict] = []
    seen: set[str] = set()

    # 1) Primary Nifty 500 list (gives clean sector/industry tags)
    try:
        resp = requests.get(NSE_NIFTY500_CSV, headers=headers, timeout=20)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        for _, r in df.iterrows():
            sym = str(r.get("Symbol", "")).strip().upper()
            if not sym or sym in seen:
                continue
            seen.add(sym)
            rows.append({
                "symbol": sym,
                "ticker": f"{sym}.NS",
                "name": str(r.get("Company Name", sym)).strip(),
                "sector": str(r.get("Industry", "Other")).strip(),
            })
    except Exception as exc:
        print(f"Nifty 500 CSV fetch failed: {exc}")

    # 2) Top-up to 1,000 from NSE equity master (501-1000 -> Micro Cap)
    if len(rows) < limit:
        try:
            resp = requests.get(NSE_ALL_CSV, headers=headers, timeout=20)
            resp.raise_for_status()
            df_all = pd.read_csv(io.StringIO(resp.text))
            sym_col = "SYMBOL" if "SYMBOL" in df_all.columns else df_all.columns[0]
            name_col = "NAME OF COMPANY" if "NAME OF COMPANY" in df_all.columns else sym_col
            for _, r in df_all.iterrows():
                sym = str(r.get(sym_col, "")).strip().upper()
                if not sym or sym in seen:
                    continue
                seen.add(sym)
                rows.append({
                    "symbol": sym,
                    "ticker": f"{sym}.NS",
                    "name": str(r.get(name_col, sym)).strip(),
                    "sector": "NSE Equity",
                })
                if len(rows) >= limit:
                    break
        except Exception as exc:
            print(f"NSE EQUITY_L fetch failed: {exc}")

    fallback = [
        ("RELIANCE", "Reliance Industries", "Energy"),
        ("TCS", "Tata Consultancy Services", "IT"),
        ("HDFCBANK", "HDFC Bank", "Financials"),
        ("ICICIBANK", "ICICI Bank", "Financials"),
        ("INFY", "Infosys", "IT"),
        ("BHARTIARTL", "Bharti Airtel", "Telecom"),
        ("ITC", "ITC Ltd", "FMCG"),
        ("SBIN", "State Bank of India", "Financials"),
        ("LT", "Larsen & Toubro", "Industrials"),
        ("HINDUNILVR", "Hindustan Unilever", "FMCG"),
    ]
    for sym, name, sector in fallback:
        if sym not in seen:
            rows.append({"symbol": sym, "ticker": f"{sym}.NS", "name": name, "sector": sector})
            seen.add(sym)

    trimmed = rows[:limit]
    for idx, item in enumerate(trimmed):
        item["rank"] = idx + 1
        item["cap"] = cap_bucket(idx)
    return trimmed


def safe_pct(new_val: float | None, old_val: float | None) -> float | None:
    if old_val is None or new_val is None or old_val <= 0 or math.isnan(old_val) or math.isnan(new_val):
        return None
    return round(((new_val - old_val) / old_val) * 100, 2)


def cagr_pct(end_val: float | None, start_val: float | None, years: float) -> float | None:
    if not start_val or not end_val or start_val <= 0 or end_val <= 0:
        return None
    return round(((end_val / start_val) ** (1 / years) - 1) * 100, 2)


def close_on_or_before(close: pd.Series, target_date: pd.Timestamp) -> float | None:
    idx = close.index
    if getattr(idx, "tz", None) is not None:
        target_date = target_date.tz_localize(idx.tz) if target_date.tzinfo is None else target_date.tz_convert(idx.tz)
    sub = close[idx <= target_date]
    return float(sub.iloc[-1]) if not sub.empty else None


def extract_series(data: pd.DataFrame, ticker: str, batch_len: int) -> tuple[pd.Series, pd.Series]:
    if data is None or data.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    if

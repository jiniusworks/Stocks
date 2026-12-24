import io
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import yfinance as yf

OUT_PATH = Path("data/stocks.json")
NSE_NIFTY500_CSV = "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv"


def fetch_nse_universe(limit: int = 1000) -> list[dict]:
    headers = {
        "User-Agent": "Mozilla/5.0",
        "Accept": "text/csv,*/*",
    }
    rows = []
    try:
        resp = requests.get(NSE_NIFTY500_CSV, headers=headers, timeout=20)
        resp.raise_for_status()
        df = pd.read_csv(io.StringIO(resp.text))
        for idx, r in df.iterrows():
            sym = str(r.get("Symbol", "")).strip()
            if not sym:
                continue
            cap = "Large Cap" if idx < 100 else ("Mid Cap" if idx < 250 else "Small Cap")
            rows.append({
                "symbol": sym,
                "ticker": f"{sym}.NS",
                "name": str(r.get("Company Name", sym)).strip(),
                "sector": str(r.get("Industry", "Other")).strip(),
                "cap": cap,
            })
    except Exception as exc:
        print(f"NSE CSV fetch failed ({exc}); using fallback seed list.")

    fallback = [
        ("RELIANCE", "Reliance Industries", "Energy", "Large Cap"),
        ("TCS", "Tata Consultancy Services", "IT", "Large Cap"),
        ("HDFCBANK", "HDFC Bank", "Financials", "Large Cap"),
        ("ICICIBANK", "ICICI Bank", "Financials", "Large Cap"),
        ("INFY", "Infosys", "IT", "Large Cap"),
        ("BHARTIARTL", "Bharti Airtel", "Telecom", "Large Cap"),
        ("ITC", "ITC Ltd", "FMCG", "Large Cap"),
        ("SBIN", "State Bank of India", "Financials", "Large Cap"),
        ("LT", "Larsen & Toubro", "Industrials", "Large Cap"),
        ("HINDUNILVR", "Hindustan Unilever", "FMCG", "Large Cap"),
    ]
    seen = {x["symbol"] for x in rows}
    for sym, name, sector, cap in fallback:
        if sym not in seen:
            rows.append({"symbol": sym, "ticker": f"{sym}.NS", "name": name, "sector": sector, "cap": cap})
            seen.add(sym)

    return rows[:limit]


def safe_pct(new_val: float, old_val: float) -> float | None:
    if old_val is None or new_val is None or old_val <= 0 or math.isnan(old_val) or math.isnan(new_val):
        return None
    return round(((new_val - old_val) / old_val) * 100, 2)


def cagr_pct(end_val: float, start_val: float, years: float) -> float | None:
    if not start_val or not end_val or start_val <= 0 or end_val <= 0:
        return None
    return round(((end_val / start_val) ** (1 / years) - 1) * 100, 2)


def fy_end_close(close: pd.Series, fy_end_year: int) -> float | None:
    cutoff = pd.Timestamp(f"{fy_end_year}-03-31", tz=close.index.tz)
    sub = close[close.index <= cutoff]
    return float(sub.iloc[-1]) if not sub.empty else None


def compute_metrics(meta: dict, close: pd.Series, volume: pd.Series, pe: float | None = None) -> dict | None:
    close = close.dropna()
    if len(close) < 20:
        return None

    cmp = float(close.iloc[-1])
    dma_20 = float(close.tail(20).mean())
    dma_50 = float(close.tail(50).mean()) if len(close) >= 50 else None
    dma_100 = float(close.tail(100).mean()) if len(close) >= 100 else None
    dma_200 = float(close.tail(200).mean()) if len(close) >= 200 else None
    high_52w = float(close.tail(252).max())

    vol = volume.reindex(close.index).fillna(0)
    latest_vol = int(vol.iloc[-1]) if len(vol) else 0
    avg_vol_20 = float(vol.tail(20).mean()) if len(vol) >= 20 else 0.0
    vol_ratio = round(latest_vol / avg_vol_20, 2) if avg_vol_20 > 0 else None

    def lookback_return(days: int) -> float | None:
        if len(close) <= days:
            return None
        return safe_pct(cmp, float(close.iloc[-(days + 1)]))

    now_year = datetime.now(timezone.utc).year
    fy_marks = [fy_end_close(close, y) for y in (now_year - 3, now_year - 2, now_year - 1, now_year)]
    fy_returns = {}
    for label, start_px, end_px in [
        ("FY24", fy_marks[0], fy_marks[1]),
        ("FY25", fy_marks[1], fy_marks[2]),
        ("FY26", fy_marks[2], fy_marks[3]),
    ]:
        if start_px and end_px:
            fy_returns[label] = safe_pct(end_px, start_px)

    return {
        **meta,
        "cmp": round(cmp, 2),
        "dma20": round(dma_20, 2),
        "dma50": round(dma_50, 2) if dma_50 else None,
        "dma100": round(dma_100, 2) if dma_100 else None,
        "dma200": round(dma_200, 2) if dma_200 else None,
        "high52w": round(high_52w, 2),
        "aboveDma20": cmp > dma_20,
        "aboveDma50": dma_50 is not None and cmp > dma_50,
        "aboveDma100": dma_100 is not None and cmp > dma_100,
        "aboveDma200": dma_200 is not None and cmp > dma_200,
        "upsidePct": None,
        "volume": latest_vol,
        "volRatio20d": vol_ratio,
        "pe": round(pe, 2) if pe and not math.isnan(pe) else None,
        "ret1m": lookback_return(21),
        "ret3m": lookback_return(63),
        "ret6m": lookback_return(126),
        "ret1y": lookback_return(252),
        "cagr3y": cagr_pct(cmp, float(close.iloc[-756]), 3) if len(close) > 756 else None,
        "cagr5y": cagr_pct(cmp, float(close.iloc[-1260]), 5) if len(close) > 1260 else None,
        "fyReturns": fy_returns,
    }


def main() -> None:
    universe = fetch_nse_universe(limit=1000)
    tickers = [u["ticker"] for u in universe]
    meta_by_ticker = {u["ticker"]: u for u in universe}

    batch_size = 100
    records = []

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        data = yf.download(
            tickers=" ".join(batch),
            period="5y",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        for t in batch:
            try:
                df_t = data[t] if len(batch) > 1 else data
                if df_t is None or df_t.empty:
                    continue
                rec = compute_metrics(meta_by_ticker[t], df_t["Close"], df_t["Volume"], pe=None)
                if rec:
                    records.append(rec)
            except Exception:
                continue
        time.sleep(1.5)

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updatedAtUtc": datetime.now(timezone.utc).isoformat(),
        "count": len(records),
        "stocks": records,
    }
    OUT_PATH.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(records)} records to {OUT_PATH}")


if __name__ == "__main__":
    main()

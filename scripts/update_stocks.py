#!/usr/bin/env python3
"""
Update NiftyPulse data/stocks.json with up to 10Y daily history,
5-day 5m intraday overlay, normalized INR Crore market cap,
DMA indicators, 52W/ATH upside, returns, CAGRs, and FY returns.
"""

import json
import math
import os
import sys
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_PATH = DATA_DIR / "stocks.json"
UNIVERSE_PATH = DATA_DIR / "universe.json"

MAX_STOCKS = int(os.getenv("MAX_STOCKS", "1000"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "50"))
FETCH_INFO_LIMIT = int(os.getenv("FETCH_INFO_LIMIT", "150"))

DEFAULT_UNIVERSE = [
    {"symbol": "RELIANCE", "name": "Reliance Industries Ltd.", "sector": "Energy", "cap": "Large Cap", "rank": 1},
    {"symbol": "TCS", "name": "Tata Consultancy Services Ltd.", "sector": "IT", "cap": "Large Cap", "rank": 2},
    {"symbol": "HDFCBANK", "name": "HDFC Bank Ltd.", "sector": "Financial Services", "cap": "Large Cap", "rank": 3},
    {"symbol": "BHARTIARTL", "name": "Bharti Airtel Ltd.", "sector": "Telecom", "cap": "Large Cap", "rank": 4},
    {"symbol": "ICICIBANK", "name": "ICICI Bank Ltd.", "sector": "Financial Services", "cap": "Large Cap", "rank": 5},
    {"symbol": "INFY", "name": "Infosys Ltd.", "sector": "IT", "cap": "Large Cap", "rank": 6},
    {"symbol": "SBIN", "name": "State Bank of India", "sector": "Financial Services", "cap": "Large Cap", "rank": 7},
    {"symbol": "HINDUNILVR", "name": "Hindustan Unilever Ltd.", "sector": "FMCG", "cap": "Large Cap", "rank": 8},
    {"symbol": "ITC", "name": "ITC Ltd.", "sector": "FMCG", "cap": "Large Cap", "rank": 9},
    {"symbol": "LT", "name": "Larsen & Toubro Ltd.", "sector": "Infrastructure", "cap": "Large Cap", "rank": 10},
    {"symbol": "AXISBANK", "name": "Axis Bank Ltd.", "sector": "Financial Services", "cap": "Large Cap", "rank": 11},
    {"symbol": "KOTAKBANK", "name": "Kotak Mahindra Bank Ltd.", "sector": "Financial Services", "cap": "Large Cap", "rank": 12},
    {"symbol": "BAJFINANCE", "name": "Bajaj Finance Ltd.", "sector": "Financial Services", "cap": "Large Cap", "rank": 13},
    {"symbol": "MARUTI", "name": "Maruti Suzuki India Ltd.", "sector": "Automobile", "cap": "Large Cap", "rank": 14},
    {"symbol": "SUNPHARMA", "name": "Sun Pharmaceutical Industries Ltd.", "sector": "Healthcare", "cap": "Large Cap", "rank": 15},
    {"symbol": "HCLTECH", "name": "HCL Technologies Ltd.", "sector": "IT", "cap": "Large Cap", "rank": 16},
    {"symbol": "M&M", "name": "Mahindra & Mahindra Ltd.", "sector": "Automobile", "cap": "Large Cap", "rank": 17},
    {"symbol": "ULTRACEMCO", "name": "UltraTech Cement Ltd.", "sector": "Cement", "cap": "Large Cap", "rank": 18},
    {"symbol": "NTPC", "name": "NTPC Ltd.", "sector": "Power", "cap": "Large Cap", "rank": 19},
    {"symbol": "TITAN", "name": "Titan Company Ltd.", "sector": "Consumer Durables", "cap": "Large Cap", "rank": 20},
    {"symbol": "WIPRO", "name": "Wipro Ltd.", "sector": "IT", "cap": "Large Cap", "rank": 21},
    {"symbol": "DIXON", "name": "Dixon Technologies (India) Ltd.", "sector": "Consumer Durables", "cap": "Mid Cap", "rank": 110},
    {"symbol": "MTARTECH", "name": "MTAR Technologies Ltd.", "sector": "Capital Goods", "cap": "Small Cap", "rank": 350},
]


def is_nse_market_open(now_ist: datetime) -> bool:
    if now_ist.weekday() >= 5:
        return False
    t = now_ist.time()
    return time(9, 15) <= t <= time(15, 30)


def safe_float(val):
    if val is None:
        return None
    try:
        f = float(val)
        return None if (math.isnan(f) or math.isinf(f)) else f
    except (TypeError, ValueError):
        return None


def get_usd_inr_rate() -> float:
    try:
        hist = yf.Ticker("USDINR=X").history(period="5d", interval="1d")
        if hist is not None and not hist.empty:
            close = safe_float(hist["Close"].dropna().iloc[-1])
            if close and 50.0 <= close <= 150.0:
                return close
    except Exception:
        pass
    try:
        resp = requests.get("https://open.er-api.com/v6/latest/USD", timeout=5)
        if resp.ok:
            rate = safe_float(resp.json().get("rates", {}).get("INR"))
            if rate and 50.0 <= rate <= 150.0:
                return rate
    except Exception:
        pass
    return 85.0


def normalize_mcap_cr(raw_mcap, shares=None, cmp=None, currency=None, usd_inr=85.0):
    """
    Normalize market cap into INR Crores (₹ Cr).
    yfinance returns `marketCap` in the ticker's native currency (usually INR for .NS/.BO).
    1 Crore = 10,000,000 (1e7).
    """
    fx = 1.0
    if currency and str(currency).upper() == "USD":
        fx = usd_inr

    m = safe_float(raw_mcap)
    sh = safe_float(shares)
    px = safe_float(cmp)

    if m is not None and m > 0:
        m_inr = m * fx
        # Guard against feeds that already store INR Crores vs raw INR
        if m_inr > 1e9:
            return round(m_inr / 1e7, 2)
        if 1.0 <= m_inr <= 5_000_000.0 and (sh is None or m_inr < sh * 0.01):
            return round(m_inr, 2)
        return round(m_inr / 1e7, 2)

    if sh is not None and px is not None and sh > 0 and px > 0:
        derived_inr = sh * px * fx
        return round(derived_inr / 1e7, 2)

    return None


def load_universe() -> list[dict]:
    if UNIVERSE_PATH.exists():
        try:
            with open(UNIVERSE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            rows = data.get("stocks") if isinstance(data, dict) else data
            if isinstance(rows, list) and rows:
                return rows[:MAX_STOCKS]
        except Exception as exc:
            print(f"Warning: failed reading {UNIVERSE_PATH}: {exc}", file=sys.stderr)
    return DEFAULT_UNIVERSE[:MAX_STOCKS]


def load_existing_stocks() -> dict[str, dict]:
    if not OUTPUT_PATH.exists():
        return {}
    try:
        with open(OUTPUT_PATH, "r", encoding="utf-8") as f:
            payload = json.load(f)
        stocks = payload.get("stocks") or []
        return {s["symbol"]: s for s in stocks if isinstance(s, dict) and s.get("symbol")}
    except Exception:
        return {}


def chunked(seq, size):
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def extract_ticker_df(batch_df, ticker: str, is_multi: bool) -> pd.DataFrame:
    if batch_df is None or batch_df.empty:
        return pd.DataFrame()
    if is_multi:
        if ticker not in batch_df.columns.get_level_values(0):
            return pd.DataFrame()
        df = batch_df[ticker].copy()
    else:
        df = batch_df.copy()
    if df is None or df.empty:
        return pd.DataFrame()
    df = df.dropna(how="all")
    return df


def compute_cagr(series: pd.Series, years: float) -> float | None:
    s = series.dropna()
    if len(s) < 2:
        return None
    end_dt = s.index[-1]
    end_val = safe_float(s.iloc[-1])
    if end_val is None or end_val <= 0:
        return None
    target_dt = end_dt - pd.Timedelta(days=years * 365.25)
    candidates = s[s.index <= target_dt]
    if candidates.empty:
        return None
    start_dt = candidates.index[-1]
    start_val = safe_float(candidates.iloc[-1])
    if start_val is None or start_val <= 0:
        return None
    elapsed_years = (end_dt - start_dt).total_seconds() / (365.25 * 86400.0)
    if elapsed_years < max(0.5, years * 0.7):
        return None
    return round(((end_val / start_val) ** (1.0 / elapsed_years) - 1.0) * 100.0, 2)


def compute_period_return(series: pd.Series, days: int) -> float | None:
    s = series.dropna()
    if len(s) < 2:
        return None
    end_dt = s.index[-1]
    end_val = safe_float(s.iloc[-1])
    if end_val is None or end_val <= 0:
        return None
    target_dt = end_dt - pd.Timedelta(days=days)
    candidates = s[s.index <= target_dt]
    if candidates.empty:
        return None
    start_val = safe_float(candidates.iloc[-1])
    if start_val is None or start_val <= 0:
        return None
    return round(((end_val / start_val) - 1.0) * 100.0, 2)


def compute_fy_returns(series: pd.Series) -> dict[str, float]:
    s = series.dropna()
    if s.empty:
        return {}
    # Indian FY runs Apr 1 .. Mar 31
    fy_series = s.copy()
    fy_series.index = pd.to_datetime(fy_series.index)
    groups: dict[str, pd.Series] = {}
    for dt, val in fy_series.items():
        fy_start_year = dt.year if dt.month >= 4 else dt.year - 1
        label = f"FY{str(fy_start_year + 1)[-2:]}"
        groups.setdefault(label, []).append((dt, float(val)))

    labels = sorted(groups.keys())
    fy_returns: dict[str, float] = {}
    prev_close = None
    for label in labels:
        pts = sorted(groups[label], key=lambda x: x[0])
        end_close = pts[-1][1]
        if prev_close is not None and prev_close > 0:
            fy_returns[label] = round(((end_close / prev_close) - 1.0) * 100.0, 2)
        prev_close = end_close
    return fy_returns


def main():
    now_ist = datetime.now(IST)
    market_open = is_nse_market_open(now_ist)
    updated_at = now_ist.strftime("%d%b%y %H:%M IST")
    generated_at = now_ist.isoformat()

    universe = load_universe()
    existing = load_existing_stocks()
    usd_inr = get_usd_inr_rate()

    symbols = [u["symbol"].strip().upper() for u in universe if u.get("symbol")]
    nse_tickers = [f"{sym}.NS" for sym in symbols]

    daily_map: dict[str, pd.DataFrame] = {}
    intraday_map: dict[str, pd.DataFrame] = {}

    for batch in chunked(nse_tickers, BATCH_SIZE):
        batch_str = " ".join(batch)
        try:
            df_10y = yf.download(
                tickers=batch_str,
                period="10y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            is_multi = isinstance(df_10y.columns, pd.MultiIndex)
            for tkr in batch:
                sym = tkr[:-3]
                sub = extract_ticker_df(df_10y, tkr, is_multi)
                if not sub.empty:
                    daily_map[sym] = sub
        except Exception as exc:
            print(f"Warning: 10y batch failed ({batch[0]}): {exc}", file=sys.stderr)

        try:
            df_5d = yf.download(
                tickers=batch_str,
                period="5d",
                interval="5m",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
            is_multi_5d = isinstance(df_5d.columns, pd.MultiIndex)
            for tkr in batch:
                sym = tkr[:-3]
                sub = extract_ticker_df(df_5d, tkr, is_multi_5d)
                if not sub.empty:
                    intraday_map[sym] = sub
        except Exception as exc:
            print(f"Warning: 5d/5m batch failed ({batch[0]}): {exc}", file=sys.stderr)

    info_cache: dict[str, dict] = {}
    for u in universe[:FETCH_INFO_LIMIT]:
        sym = u["symbol"].strip().upper()
        tkr = yf.Ticker(f"{sym}.NS")
        entry = {}
        try:
            fi = getattr(tkr, "fast_info", None)
            if fi:
                entry["market_cap"] = safe_float(fi.get("market_cap") if isinstance(fi, dict) else getattr(fi, "market_cap", None))
                entry["shares"] = safe_float(fi.get("shares") if isinstance(fi, dict) else getattr(fi, "shares", None))
                entry["currency"] = fi.get("currency") if isinstance(fi, dict) else getattr(fi, "currency", None)
                entry["last_price"] = safe_float(fi.get("last_price") if isinstance(fi, dict) else getattr(fi, "last_price", None))
        except Exception:
            pass
        try:
            info = tkr.info or {}
            entry["market_cap"] = safe_float(info.get("marketCap")) or entry.get("market_cap")
            entry["shares"] = safe_float(info.get("sharesOutstanding")) or entry.get("shares")
            entry["currency"] = info.get("currency") or entry.get("currency") or "INR"
            entry["pe"] = safe_float(info.get("trailingPE"))
            entry["roe"] = round(float(info["returnOnEquity"]) * 100.0, 2) if safe_float(info.get("returnOnEquity")) is not None else None
            entry["sector"] = info.get("sector") or u.get("sector")
        except Exception:
            pass
        info_cache[sym] = entry

    stocks_out = []
    for u in universe:
        sym = u["symbol"].strip().upper()
        prev = existing.get(sym, {})
        meta = info_cache.get(sym, {})

        df_d = daily_map.get(sym, pd.DataFrame())
        df_i = intraday_map.get(sym, pd.DataFrame())

        history = []
        close_series = pd.Series(dtype=float)
        vol_series = pd.Series(dtype=float)

        if not df_d.empty and "Close" in df_d.columns:
            df_d = df_d.copy()
            df_d.index = pd.to_datetime(df_d.index)
            if getattr(df_d.index, "tz", None) is not None:
                df_d.index = df_d.index.tz_convert(IST).tz_localize(None)
            close_series = df_d["Close"].astype(float).dropna()
            vol_series = df_d["Volume"].astype(float).reindex(close_series.index).fillna(0.0) if "Volume" in df_d.columns else pd.Series(0.0, index=close_series.index)

            for dt, px in close_series.items():
                v = int(max(0.0, float(vol_series.get(dt, 0.0))))
                history.append([dt.strftime("%Y-%m-%d"), round(float(px), 2), v])

        cmp_val = safe_float(prev.get("cmp"))
        price_as_of = prev.get("priceAsOf")

        if not df_i.empty and "Close" in df_i.columns:
            df_i = df_i.copy()
            df_i.index = pd.to_datetime(df_i.index)
            if getattr(df_i.index, "tz", None) is None:
                df_i.index = df_i.index.tz_localize("UTC").tz_convert(IST)
            else:
                df_i.index = df_i.index.tz_convert(IST)
            i_close = df_i["Close"].astype(float).dropna()
            if not i_close.empty:
                cmp_val = round(float(i_close.iloc[-1]), 2)
                price_as_of = i_close.index[-1].strftime("%d%b%y %H:%M IST")

        if not close_series.empty:
            daily_last = round(float(close_series.iloc[-1]), 2)
            if cmp_val is None:
                cmp_val = daily_last
            if not price_as_of:
                price_as_of = close_series.index[-1].strftime("%Y-%m-%d")
            # Keep last history point aligned with latest CMP
            if history:
                history[-1][1] = cmp_val

        if meta.get("last_price") and cmp_val is None:
            cmp_val = round(float(meta["last_price"]), 2)

        dma20 = round(float(close_series.tail(20).mean()), 2) if len(close_series) >= 20 else None
        dma50 = round(float(close_series.tail(50).mean()), 2) if len(close_series) >= 50 else None
        dma100 = round(float(close_series.tail(100).mean()), 2) if len(close_series) >= 100 else None
        dma200 = round(float(close_series.tail(200).mean()), 2) if len(close_series) >= 200 else None

        high52w = round(float(close_series.tail(252).max()), 2) if len(close_series) >= 1 else None
        ath = round(float(close_series.max()), 2) if len(close_series) >= 1 else None

        upside52w_pct = None
        if cmp_val and high52w and cmp_val > 0:
            upside52w_pct = round(((high52w - cmp_val) / cmp_val) * 100.0, 2)

        latest_vol = int(vol_series.iloc[-1]) if len(vol_series) >= 1 else int(prev.get("volume") or 0)
        avg_vol_20 = float(vol_series.tail(20).mean()) if len(vol_series) >= 20 else 0.0
        vol_ratio_20d = round(latest_vol / avg_vol_20, 2) if avg_vol_20 > 0 else None

        mcap_cr = normalize_mcap_cr(
            raw_mcap=meta.get("market_cap"),
            shares=meta.get("shares"),
            cmp=cmp_val,
            currency=meta.get("currency"),
            usd_inr=usd_inr,
        )
        if mcap_cr is None:
            mcap_cr = normalize_mcap_cr(prev.get("mcapCr"), cmp=cmp_val, usd_inr=usd_inr)

        ret1m = compute_period_return(close_series, 30)
        ret3m = compute_period_return(close_series, 91)
        ret6m = compute_period_return(close_series, 182)
        ret1y = compute_period_return(close_series, 365)
        cagr3y = compute_cagr(close_series, 3.0)
        cagr5y = compute_cagr(close_series, 5.0)
        cagr10y = compute_cagr(close_series, 10.0)
        fy_returns = compute_fy_returns(close_series) or prev.get("fyReturns") or {}

        stocks_out.append({
            "symbol": sym,
            "name": u.get("name") or prev.get("name") or sym,
            "sector": meta.get("sector") or u.get("sector") or prev.get("sector") or "Other",
            "cap": u.get("cap") or prev.get("cap") or "Mid Cap",
            "rank": u.get("rank") or prev.get("rank"),
            "mcapCr": mcap_cr,
            "cmp": cmp_val,
            "priceAsOf": price_as_of,
            "dma20": dma20,
            "dma50": dma50,
            "dma100": dma100,
            "dma200": dma200,
            "aboveDma20": bool(cmp_val is not None and dma20 is not None and cmp_val >= dma20),
            "aboveDma50": bool(cmp_val is not None and dma50 is not None and cmp_val >= dma50),
            "aboveDma100": bool(cmp_val is not None and dma100 is not None and cmp_val >= dma100),
            "aboveDma200": bool(cmp_val is not None and dma200 is not None and cmp_val >= dma200),
            "high52w": high52w,
            "ath": ath,
            "upside52wPct": upside52w_pct,
            "volume": latest_vol,
            "volRatio20d": vol_ratio_20d,
            "pe": meta.get("pe") if meta.get("pe") is not None else prev.get("pe"),
            "roe": meta.get("roe") if meta.get("roe") is not None else prev.get("roe"),
            "roce": prev.get("roce"),
            "ret1m": ret1m if ret1m is not None else prev.get("ret1m"),
            "ret3m": ret3m if ret3m is not None else prev.get("ret3m"),
            "ret6m": ret6m if ret6m is not None else prev.get("ret6m"),
            "ret1y": ret1y if ret1y is not None else prev.get("ret1y"),
            "cagr3y": cagr3y if cagr3y is not None else prev.get("cagr3y"),
            "cagr5y": cagr5y if cagr5y is not None else prev.get("cagr5y"),
            "cagr10y": cagr10y if cagr10y is not None else prev.get("cagr10y"),
            "fyReturns": fy_returns,
            "history": history if history else prev.get("history", []),
        })

    # Keep stocks strictly ordered by descending MCap
    stocks_out.sort(key=lambda s: (s.get("mcapCr") is not None, s.get("mcapCr") or -1.0), reverse=True)

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generatedAt": generated_at,
        "updatedAt": updated_at,
        "marketOpen": market_open,
        "usdInr": round(usd_inr, 2),
        "count": len(stocks_out),
        "stocks": stocks_out,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    print(f"Wrote {len(stocks_out)} stocks to {OUTPUT_PATH} (marketOpen={market_open}, usdInr={usd_inr:.2f})")


if __name__ == "__main__":
    main()

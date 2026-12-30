#!/usr/bin/env python3
"""
Update NiftyPulse data/stocks.json with up to 10Y daily history,
5-day 5m intraday overlay, normalized INR Crore market cap,
DMA indicators, 52W/ATH upside, returns, CAGRs, and FY returns.
"""

import csv
import io
import json
import math
import os
import sys
import time as pytime
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, time
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

IST = ZoneInfo("Asia/Kolkata")
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
OUTPUT_PATH = DATA_DIR / "stocks.json"
UNIVERSE_PATH = DATA_DIR / "universe.json"


def env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


MAX_STOCKS = int(os.getenv("MAX_STOCKS", "1000"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "40"))
BATCH_SLEEP_SEC = float(os.getenv("BATCH_SLEEP_SEC", "1.5"))
FETCH_INFO_LIMIT = int(os.getenv("FETCH_INFO_LIMIT", "1000"))
INFO_WORKERS = int(os.getenv("INFO_WORKERS", "4"))
INFO_SLEEP_MS = float(os.getenv("INFO_SLEEP_MS", "80"))

RESET_MCAP = env_bool("RESET_MCAP", False)
AUTO_UNIVERSE = env_bool("AUTO_UNIVERSE", True)
KEEP_EXISTING = env_bool("KEEP_EXISTING", True)
REQUIRE_FULL_UNIVERSE = env_bool("REQUIRE_FULL_UNIVERSE", True)

DEFAULT_NSE_CSV_SOURCES = [
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_niftymicrocap250_list.csv",
]

CUSTOM_CSV_ENV = os.getenv("UNIVERSE_CSV_URLS", "").strip()
NSE_CSV_SOURCES = (
    [u.strip() for u in CUSTOM_CSV_ENV.split(",") if u.strip()]
    if CUSTOM_CSV_ENV
    else DEFAULT_NSE_CSV_SOURCES
)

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


def raw_to_inr_crores(raw_val, fx: float) -> float | None:
    v = safe_float(raw_val)
    if v is None or v <= 0:
        return None
    inr = v * fx
    if inr > 1e7:
        return inr / 1e7
    return inr


def resolve_mcap_cr(meta: dict, cmp_val, prev: dict, usd_inr: float) -> tuple[float | None, str]:
    currency = meta.get("currency") or prev.get("currency") or "INR"
    fx = usd_inr if str(currency).upper() == "USD" else 1.0

    shares = safe_float(meta.get("shares"))
    px = safe_float(cmp_val)
    derived_cr = (shares * px * fx) / 1e7 if (shares and px and shares > 0 and px > 0) else None

    candidates = [
        ("info", raw_to_inr_crores(meta.get("info_market_cap"), fx)),
        ("fast", raw_to_inr_crores(meta.get("fast_market_cap"), fx)),
    ]

    for src, val in candidates:
        if val is None or val <= 0:
            continue
        if derived_cr and derived_cr > 0:
            ratio = val / derived_cr
            if ratio > 25.0 or ratio < 0.04:
                continue
        return round(val, 2), src

    if derived_cr is not None and derived_cr > 0:
        return round(derived_cr, 2), "derived"

    if not RESET_MCAP:
        prev_mcap = safe_float(
            prev.get("mcapCr") or prev.get("marketCapCr") or prev.get("mcap") or prev.get("marketCap")
        )
        if prev_mcap is not None and prev_mcap > 0:
            if prev_mcap > 1e9:
                return round(prev_mcap / 1e7, 2), "prev_scaled"
            return round(prev_mcap, 2), "prev"

    return None, "missing"


def fetch_auto_universe() -> tuple[list[dict], list[str]]:
    errors: list[str] = []
    session = requests.Session()
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36",
        "Accept": "text/csv,text/html,application/xhtml+xml,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    try:
        session.get("https://www.nseindia.com/", headers=headers, timeout=10)
    except Exception as exc:
        errors.append(f"warmup:{exc}")

    seen: dict[str, dict] = {}
    for idx, url in enumerate(NSE_CSV_SOURCES):
        label = url.split("/")[-1] or f"source_{idx}"
        try:
            r = session.get(url, headers=headers, timeout=15)
            if not r.ok:
                errors.append(f"{label}:HTTP_{r.status_code}")
                continue
            reader = csv.DictReader(io.StringIO(r.text))
            for row in reader:
                sym = (row.get("Symbol") or row.get("SYMBOL") or "").strip().upper()
                if not sym or sym in seen:
                    continue
                cap = (
                    "Large Cap"
                    if idx == 0 and len(seen) < 100
                    else (
                        "Mid Cap"
                        if len(seen) < 250
                        else ("Small Cap" if len(seen) < 500 else "Micro Cap")
                    )
                )
                seen[sym] = {
                    "symbol": sym,
                    "name": (row.get("Company Name") or sym).strip(),
                    "sector": (row.get("Industry") or "Other").strip(),
                    "cap": cap,
                    "rank": len(seen) + 1,
                }
                if len(seen) >= MAX_STOCKS:
                    break
        except Exception as exc:
            errors.append(f"{label}:{exc}")
        if len(seen) >= MAX_STOCKS:
            break

    return list(seen.values()), errors


def load_universe(existing: dict[str, dict]) -> tuple[list[dict], str, list[str]]:
    errors: list[str] = []

    if UNIVERSE_PATH.exists():
        try:
            with open(UNIVERSE_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
            rows = data.get("stocks") if isinstance(data, dict) else data
            if isinstance(rows, list) and rows:
                print(f"Universe source: {UNIVERSE_PATH} ({len(rows)} rows, cap={MAX_STOCKS})")
                return rows[:MAX_STOCKS], "universe_json", errors
        except Exception as exc:
            msg = f"universe_json:{exc}"
            errors.append(msg)
            print(f"Warning: failed reading {UNIVERSE_PATH}: {exc}", file=sys.stderr)

    if AUTO_UNIVERSE:
        auto_rows, fetch_errors = fetch_auto_universe()
        errors.extend(fetch_errors)
        if auto_rows:
            print(f"Universe source: NSE CSV auto-fetch ({len(auto_rows)} rows, cap={MAX_STOCKS})")
            return auto_rows[:MAX_STOCKS], "auto_nse", errors
        print("::warning::NSE CSV auto-fetch returned 0 rows", file=sys.stderr)

    if KEEP_EXISTING and len(existing) > len(DEFAULT_UNIVERSE):
        rows = [
            {
                "symbol": sym,
                "name": s.get("name") or sym,
                "sector": s.get("sector") or "Other",
                "cap": s.get("cap") or "Mid Cap",
                "rank": s.get("rank") or i + 1,
            }
            for i, (sym, s) in enumerate(existing.items())
        ]
        print(f"Universe source: existing stocks.json ({len(rows)} rows, cap={MAX_STOCKS})")
        return rows[:MAX_STOCKS], "existing_stocks", errors

    print(f"::warning::Falling back to DEFAULT_UNIVERSE ({len(DEFAULT_UNIVERSE)} rows)", file=sys.stderr)
    return DEFAULT_UNIVERSE[:MAX_STOCKS], "default_fallback", errors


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
    return df.dropna(how="all")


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
    fy_series = s.copy()
    fy_series.index = pd.to_datetime(fy_series.index)
    groups: dict[str, list] = {}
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


def fetch_ticker_meta(sym: str) -> tuple[str, dict]:
    entry = {}
    tkr = yf.Ticker(f"{sym}.NS")
    if INFO_SLEEP_MS > 0:
        pytime.sleep(INFO_SLEEP_MS / 1000.0)
    try:
        info = tkr.info or {}
        entry["info_market_cap"] = safe_float(info.get("marketCap"))
        entry["shares"] = safe_float(info.get("sharesOutstanding"))
        entry["currency"] = info.get("currency") or "INR"
        entry["pe"] = safe_float(info.get("trailingPE"))
        roe = safe_float(info.get("returnOnEquity"))
        entry["roe"] = round(roe * 100.0, 2) if roe is not None else None
        entry["sector"] = info.get("sector")
    except Exception:
        pass

    try:
        fi = getattr(tkr, "fast_info", None)
        if fi:
            get_fi = (lambda k: fi.get(k)) if isinstance(fi, dict) else (lambda k: getattr(fi, k, None))
            entry["fast_market_cap"] = safe_float(get_fi("market_cap"))
            entry["shares"] = entry.get("shares") or safe_float(get_fi("shares"))
            entry["currency"] = entry.get("currency") or get_fi("currency") or "INR"
            entry["last_price"] = safe_float(get_fi("last_price"))
    except Exception:
        pass
    return sym, entry


def main():
    now_ist = datetime.now(IST)
    market_open = is_nse_market_open(now_ist)
    updated_at = now_ist.strftime("%d%b%y %H:%M IST")
    generated_at = now_ist.isoformat()

    existing = load_existing_stocks()
    universe, universe_source, universe_errors = load_universe(existing)

    if REQUIRE_FULL_UNIVERSE and len(universe) <= len(DEFAULT_UNIVERSE):
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        if not existing:
            diag_payload = {
                "generatedAt": generated_at,
                "updatedAt": updated_at,
                "marketOpen": market_open,
                "usdInr": 85.0,
                "universeSource": universe_source,
                "universeErrors": universe_errors[:10],
                "count": 0,
                "stocks": [],
            }
            with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
                json.dump(diag_payload, f, ensure_ascii=False, separators=(",", ":"))
        raise RuntimeError(
            f"Aborting: universe source '{universe_source}' returned {len(universe)} stocks. "
            f"Errors: {universe_errors[:5]}"
        )

    usd_inr = get_usd_inr_rate()

    symbols = [u["symbol"].strip().upper() for u in universe if u.get("symbol")]
    nse_tickers = [f"{sym}.NS" for sym in symbols]

    daily_map: dict[str, pd.DataFrame] = {}
    intraday_map: dict[str, pd.DataFrame] = {}

    batches = list(chunked(nse_tickers, BATCH_SIZE))
    for idx, batch in enumerate(batches):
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
            print(f"Warning: 10y batch {idx+1}/{len(batches)} failed ({batch[0]}): {exc}", file=sys.stderr)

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
            print(f"Warning: 5d/5m batch {idx+1}/{len(batches)} failed ({batch[0]}): {exc}", file=sys.stderr)

        if BATCH_SLEEP_SEC > 0 and idx < len(batches) - 1:
            pytime.sleep(BATCH_SLEEP_SEC)

    info_targets = symbols[:FETCH_INFO_LIMIT]
    info_cache: dict[str, dict] = {}
    if info_targets:
        with ThreadPoolExecutor(max_workers=max(1, INFO_WORKERS)) as pool:
            futures = [pool.submit(fetch_ticker_meta, sym) for sym in info_targets]
            for fut in as_completed(futures):
                try:
                    sym, entry = fut.result()
                    info_cache[sym] = entry
                except Exception:
                    pass

    stocks_out = []
    source_counts: dict[str, int] = {}
    fetched_prices = 0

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
            fetched_prices += 1
            df_d = df_d.copy()
            df_d.index = pd.to_datetime(df_d.index)
            if getattr(df_d.index, "tz", None) is not None:
                df_d.index = df_d.index.tz_convert(IST).tz_localize(None)
            close_series = df_d["Close"].astype(float).dropna()
            vol_series = (
                df_d["Volume"].astype(float).reindex(close_series.index).fillna(0.0)
                if "Volume" in df_d.columns
                else pd.Series(0.0, index=close_series.index)
            )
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

        mcap_cr, mcap_src = resolve_mcap_cr(meta, cmp_val, prev, usd_inr)
        source_counts[mcap_src] = source_counts.get(mcap_src, 0) + 1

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
            "sector": u.get("sector") or meta.get("sector") or prev.get("sector") or "Other",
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

    if not stocks_out and existing:
        print("::warning::No stocks produced; preserving existing stocks.json", file=sys.stderr)
        return

    stocks_out.sort(
        key=lambda s: (
            s.get("mcapCr") is not None,
            s.get("mcapCr") if s.get("mcapCr") is not None else -1.0,
            -(s.get("rank") or 999999),
        ),
        reverse=True,
    )

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    payload = {
        "generatedAt": generated_at,
        "updatedAt": updated_at,
        "marketOpen": market_open,
        "usdInr": round(usd_inr, 2),
        "universeSource": universe_source,
        "universeErrors": universe_errors[:10],
        "count": len(stocks_out),
        "stocks": stocks_out,
    }

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, separators=(",", ":"))

    top_preview = ", ".join(f"{s['symbol']}:{s['mcapCr']}" for s in stocks_out[:8])
    print(f"Wrote {len(stocks_out)} stocks (daily_ok={fetched_prices}) to {OUTPUT_PATH}")
    print(f"MCap sources: {source_counts}")
    print(f"Top MCap (₹ Cr): {top_preview}")


if __name__ == "__main__":
    main()

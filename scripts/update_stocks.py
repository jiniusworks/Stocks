import csv
import io
import json
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import yfinance as yf

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
OUT_FILE = DATA_DIR / "stocks.json"

MAX_STOCKS = int(os.getenv("MAX_STOCKS", "1000"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "50"))
FETCH_INFO_LIMIT = int(os.getenv("FETCH_INFO_LIMIT", "150"))
IST = ZoneInfo("Asia/Kolkata")

NSE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": "application/json,text/plain,*/*",
    "Accept-Language": "en-US,en;q=0.9",
    "Accept-Encoding": "gzip, deflate, br",
    "Referer": "https://www.nseindia.com/market-data/live-equity-market",
    "Connection": "keep-alive",
}

INDEX_URLS = [
    "https://www.nseindia.com/api/equity-stockIndices?index=NIFTY%20500",
    "https://www.nseindia.com/api/equity-stockIndices?index=NIFTY%20NEXT%2050",
    "https://www.nseindia.com/api/equity-stockIndices?index=NIFTY%20MIDCAP%20150",
    "https://www.nseindia.com/api/equity-stockIndices?index=NIFTY%20SMALLCAP%20250",
    "https://www.nseindia.com/api/equity-stockIndices?index=NIFTY%20MICROCAP%20250",
]

ARCHIVE_CSV_URLS = [
    "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://archives.nseindia.com/content/indices/ind_niftynext50list.csv",
    "https://archives.nseindia.com/content/indices/ind_niftymidcap150list.csv",
    "https://archives.nseindia.com/content/indices/ind_niftysmallcap250list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_niftymicrocap250_list.csv",
]

FALLBACK_SYMBOLS = [
    ("RELIANCE", "Reliance Industries Ltd.", "Energy"),
    ("TCS", "Tata Consultancy Services Ltd.", "IT"),
    ("HDFCBANK", "HDFC Bank Ltd.", "Financial Services"),
    ("ICICIBANK", "ICICI Bank Ltd.", "Financial Services"),
    ("INFY", "Infosys Ltd.", "IT"),
    ("BHARTIARTL", "Bharti Airtel Ltd.", "Telecom"),
    ("ITC", "ITC Ltd.", "FMCG"),
    ("SBIN", "State Bank of India", "Financial Services"),
    ("LT", "Larsen & Toubro Ltd.", "Construction"),
    ("HINDUNILVR", "Hindustan Unilever Ltd.", "FMCG"),
]


def safe_float(val, digits=2):
    if val is None:
        return None
    try:
        f = float(val)
        if math.isnan(f) or math.isinf(f):
            return None
        return round(f, digits)
    except (TypeError, ValueError):
        return None


def cap_bucket(rank: int) -> str:
    if rank <= 100:
        return "Large Cap"
    if rank <= 250:
        return "Mid Cap"
    if rank <= 500:
        return "Small Cap"
    return "Micro Cap"


def is_nse_market_hours(now_ist: datetime) -> bool:
    if now_ist.weekday() >= 5:
        return False
    mins = now_ist.hour * 60 + now_ist.minute
    return (9 * 60 + 10) <= mins <= (15 * 60 + 40)


def fetch_nse_universe(limit: int = 1000) -> list[dict]:
    session = requests.Session()
    session.headers.update(NSE_HEADERS)
    try:
        session.get("https://www.nseindia.com/", timeout=12)
        time.sleep(0.6)
    except Exception as exc:
        print(f"[universe] warm-up request failed: {exc}")

    seen = {}

    for url in INDEX_URLS:
        try:
            resp = session.get(url, timeout=15)
            if resp.status_code != 200:
                print(f"[universe] JSON {url.split('=')[-1]} -> HTTP {resp.status_code}")
                continue
            data = resp.json().get("data", [])
            added = 0
            for item in data:
                sym = (item.get("symbol") or "").strip().upper()
                if not sym or sym.startswith("NIFTY") or sym in seen:
                    continue
                meta = item.get("meta") or {}
                ffmc = safe_float(item.get("ffmc"), 2) or 0.0
                seen[sym] = {
                    "symbol": sym,
                    "name": meta.get("companyName") or item.get("companyName") or sym,
                    "sector": meta.get("industry") or item.get("industry") or "Others",
                    "ffmc": ffmc,
                }
                added += 1
            print(f"[universe] JSON {url.split('=')[-1]} -> +{added} (total {len(seen)})")
        except Exception as exc:
            print(f"[universe] JSON error for {url}: {exc}")

    if len(seen) < 50:
        csv_headers = {
            "User-Agent": NSE_HEADERS["User-Agent"],
            "Accept": "text/csv,text/plain,*/*",
        }
        for idx, url in enumerate(ARCHIVE_CSV_URLS):
            try:
                resp = requests.get(url, headers=csv_headers, timeout=20)
                if resp.status_code != 200:
                    print(f"[universe] CSV {url.split('/')[-1]} -> HTTP {resp.status_code}")
                    continue
                reader = csv.DictReader(io.StringIO(resp.text))
                added = 0
                for row in reader:
                    sym = (row.get("Symbol") or row.get("SYMBOL") or "").strip().upper()
                    if not sym or sym in seen:
                        continue
                    seen[sym] = {
                        "symbol": sym,
                        "name": (row.get("Company Name") or sym).strip(),
                        "sector": (row.get("Industry") or "Others").strip(),
                        "ffmc": float((5 - idx) * 10000 - added),
                    }
                    added += 1
                print(f"[universe] CSV {url.split('/')[-1]} -> +{added} (total {len(seen)})")
            except Exception as exc:
                print(f"[universe] CSV error for {url}: {exc}")

    if not seen:
        print("[universe] WARNING: all NSE sources failed; using 10-stock fallback")
        return [
            {"symbol": s, "name": n, "sector": sec, "ffmc": float(1000 - i)}
            for i, (s, n, sec) in enumerate(FALLBACK_SYMBOLS)
        ]

    ordered = sorted(seen.values(), key=lambda x: x["ffmc"], reverse=True)
    return ordered[:limit]


def compute_fy_returns(close: pd.Series) -> dict:
    if close is None or close.empty:
        return {}
    s = close.dropna().sort_index()
    if s.empty:
        return {}

    fy_map = {}
    for dt, val in s.items():
        ts = pd.Timestamp(dt)
        fy_start = ts.year if ts.month >= 4 else ts.year - 1
        fy_label = f"FY{(fy_start + 1) % 100:02d}"
        fy_map.setdefault(fy_label, []).append((ts, float(val)))

    labels_desc = sorted(fy_map.keys(), reverse=True)
    out = {}
    for i, lbl in enumerate(labels_desc):
        cur_end = fy_map[lbl][-1][1]
        if i + 1 < len(labels_desc):
            prev_lbl = labels_desc[i + 1]
            prev_end = fy_map[prev_lbl][-1][1]
            out[lbl] = round(((cur_end - prev_end) / prev_end) * 100, 2) if prev_end and prev_end > 0 else None
        else:
            start_val = fy_map[lbl][0][1]
            out[lbl] = round(((cur_end - start_val) / start_val) * 100, 2) if start_val else None
    return out


def pct_lookback(close: pd.Series, trading_days: int):
    if len(close) <= trading_days:
        return None
    cur = float(close.iloc[-1])
    prev = float(close.iloc[-1 - trading_days])
    if prev <= 0:
        return None
    return round(((cur - prev) / prev) * 100, 2)


def cagr_lookback(close: pd.Series, years: int):
    days = years * 252
    if len(close) <= days:
        return None
    cur = float(close.iloc[-1])
    prev = float(close.iloc[-1 - days])
    if prev <= 0 or cur <= 0:
        return None
    return round(((cur / prev) ** (1.0 / years) - 1.0) * 100, 2)


def extract_ticker_df(bulk_df: pd.DataFrame, yf_sym: str, n_tickers: int) -> pd.DataFrame:
    if bulk_df is None or bulk_df.empty:
        return pd.DataFrame()
    if n_tickers == 1:
        return bulk_df.dropna(how="all")
    if isinstance(bulk_df.columns, pd.MultiIndex):
        lvl0 = bulk_df.columns.get_level_values(0)
        if yf_sym in lvl0:
            return bulk_df[yf_sym].dropna(how="all")
        lvl1 = bulk_df.columns.get_level_values(1)
        if yf_sym in lvl1:
            return bulk_df.xs(yf_sym, level=1, axis=1).dropna(how="all")
    return pd.DataFrame()


def extract_intraday_quote(intra_df: pd.DataFrame, yf_sym: str, n_tickers: int) -> tuple[float | None, float | None]:
    df = extract_ticker_df(intra_df, yf_sym, n_tickers)
    if df is None or df.empty or "Close" not in df.columns:
        return None, None
    close_s = df["Close"].dropna()
    if close_s.empty:
        return None, None
    last_px = safe_float(close_s.iloc[-1], 4)
    if last_px is None or last_px <= 0:
        return None, None

    vol_sum = None
    if "Volume" in df.columns:
        last_ts = pd.Timestamp(close_s.index[-1])
        same_day = df[df.index.date == last_ts.date()]["Volume"].fillna(0)
        if not same_day.empty:
            vol_sum = float(same_day.sum())
    return last_px, vol_sum


def fetch_fast_price(yf_sym: str) -> float | None:
    try:
        fi = yf.Ticker(yf_sym).fast_info
        for attr in ("last_price", "lastPrice", "regular_market_price"):
            val = getattr(fi, attr, None) if not isinstance(fi, dict) else fi.get(attr)
            px = safe_float(val, 4)
            if px is not None and px > 0:
                return px
    except Exception:
        pass
    return None


def compute_metrics(
    meta: dict,
    rank: int,
    hist_df: pd.DataFrame,
    info: dict,
    live_price: float | None = None,
    live_day_vol: float | None = None,
) -> dict | None:
    if hist_df is None or hist_df.empty or "Close" not in hist_df.columns:
        return None

    close = hist_df["Close"].dropna().copy()
    if len(close) < 20:
        return None

    volume = (
        hist_df["Volume"].reindex(close.index).fillna(0).copy()
        if "Volume" in hist_df.columns
        else pd.Series(0.0, index=close.index)
    )

    now_ist = datetime.now(IST)
    today_str = now_ist.strftime("%Y-%m-%d")
    last_dt = pd.Timestamp(close.index[-1])
    last_dt_str = last_dt.strftime("%Y-%m-%d")

    effective_cmp = float(close.iloc[-1])
    if live_price is not None and live_price > 0:
        effective_cmp = float(live_price)
        if last_dt_str == today_str:
            close.iloc[-1] = effective_cmp
        else:
            close.loc[pd.Timestamp(today_str)] = effective_cmp
            volume.loc[pd.Timestamp(today_str)] = float(live_day_vol or 0.0)

    if live_day_vol is not None and live_day_vol > 0 and last_dt_str == today_str:
        volume.iloc[-1] = float(live_day_vol)

    def dma(n):
        if len(close) < n:
            return None
        return float(close.tail(n).mean())

    dma20 = dma(20)
    dma50 = dma(50)
    dma100 = dma(100)
    dma200 = dma(200)

    high_52w = float(close.tail(252).max())
    ath = float(close.max())
    upside_52w = ((high_52w - effective_cmp) / effective_cmp) * 100 if effective_cmp > 0 else None

    latest_vol = float(volume.iloc[-1])
    avg_vol_20 = float(volume.tail(20).mean()) if len(volume) >= 20 else 0.0
    vol_ratio_20d = round(latest_vol / avg_vol_20, 2) if avg_vol_20 > 0 else None

    shares = info.get("sharesOutstanding")
    market_cap = info.get("marketCap")
    if market_cap:
        mcap_cr = float(market_cap) / 1e7
    elif shares:
        mcap_cr = (float(shares) * effective_cmp) / 1e7
    else:
        mcap_cr = safe_float(meta.get("ffmc"), 2)

    pe = info.get("trailingPE")
    roe = info.get("returnOnEquity")
    roe_pct = round(float(roe) * 100, 2) if roe is not None else None

    roce_pct = None
    ebitda = info.get("ebitda")
    total_assets = info.get("totalAssets")
    if ebitda and total_assets and float(total_assets) > 0:
        roce_pct = round((float(ebitda) / float(total_assets)) * 100, 2)

    sampled_close = close.iloc[::5]
    sampled_vol = volume.reindex(sampled_close.index).fillna(0)
    history = [
        [pd.Timestamp(dt).strftime("%Y-%m-%d"), round(float(px), 2), int(sampled_vol.loc[dt])]
        for dt, px in sampled_close.items()
    ]
    final_dt_str = pd.Timestamp(close.index[-1]).strftime("%Y-%m-%d")
    if not history or history[-1][0] != final_dt_str:
        history.append([final_dt_str, round(effective_cmp, 2), int(latest_vol)])
    else:
        history[-1] = [final_dt_str, round(effective_cmp, 2), int(latest_vol)]

    sector = info.get("sector") or info.get("industry") or meta.get("sector") or "Others"
    name = info.get("shortName") or info.get("longName") or meta.get("name") or meta["symbol"]

    return {
        "symbol": meta["symbol"],
        "name": name,
        "sector": sector,
        "rank": rank,
        "cap": cap_bucket(rank),
        "mcapCr": safe_float(mcap_cr, 0),
        "cmp": safe_float(effective_cmp, 2),
        "priceAsOf": final_dt_str,
        "dma20": safe_float(dma20, 2),
        "dma50": safe_float(dma50, 2),
        "dma100": safe_float(dma100, 2),
        "dma200": safe_float(dma200, 2),
        "aboveDma20": bool(dma20 is not None and effective_cmp > dma20),
        "aboveDma50": bool(dma50 is not None and effective_cmp > dma50),
        "aboveDma100": bool(dma100 is not None and effective_cmp > dma100),
        "aboveDma200": bool(dma200 is not None and effective_cmp > dma200),
        "high52w": safe_float(high_52w, 2),
        "ath": safe_float(ath, 2),
        "upside52wPct": safe_float(upside_52w, 2),
        "volume": int(latest_vol),
        "volRatio20d": vol_ratio_20d,
        "pe": safe_float(pe, 2),
        "roe": roe_pct,
        "roce": roce_pct,
        "ret1m": pct_lookback(close, 21),
        "ret3m": pct_lookback(close, 63),
        "ret6m": pct_lookback(close, 126),
        "ret1y": pct_lookback(close, 252),
        "cagr3y": cagr_lookback(close, 3),
        "cagr5y": cagr_lookback(close, 5),
        "cagr10y": cagr_lookback(close, 10),
        "fyReturns": compute_fy_returns(close),
        "history": history,
    }


def main():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    universe = fetch_nse_universe(MAX_STOCKS)
    print(f"[main] fetched universe: {len(universe)} symbols")

    now_ist = datetime.now(IST)
    market_open = is_nse_market_hours(now_ist)
    results = []

    for start in range(0, len(universe), BATCH_SIZE):
        batch = universe[start : start + BATCH_SIZE]
        yf_syms = [f"{item['symbol']}.NS" for item in batch]
        ticker_str = " ".join(yf_syms)

        try:
            bulk_df = yf.download(
                tickers=ticker_str,
                period="10y",
                interval="1d",
                group_by="ticker",
                auto_adjust=True,
                threads=True,
                progress=False,
            )
        except Exception:
            bulk_df = pd.DataFrame()

        intra_df = pd.DataFrame()
        if market_open:
            try:
                intra_df = yf.download(
                    tickers=ticker_str,
                    period="5d",
                    interval="5m",
                    group_by="ticker",
                    auto_adjust=True,
                    threads=True,
                    progress=False,
                )
            except Exception:
                intra_df = pd.DataFrame()

        for offset, item in enumerate(batch):
            rank = start + offset + 1
            yf_sym = f"{item['symbol']}.NS"
            hist_df = extract_ticker_df(bulk_df, yf_sym, len(yf_syms))

            live_price, live_vol = extract_intraday_quote(intra_df, yf_sym, len(yf_syms))
            if market_open and live_price is None and rank <= FETCH_INFO_LIMIT:
                live_price = fetch_fast_price(yf_sym)

            info = {}
            if rank <= FETCH_INFO_LIMIT:
                try:
                    info = yf.Ticker(yf_sym).info or {}
                except Exception:
                    info = {}

            record = compute_metrics(item, rank, hist_df, info, live_price=live_price, live_day_vol=live_vol)
            if record is not None:
                results.append(record)

        time.sleep(0.5)

    results.sort(key=lambda r: r.get("mcapCr") or 0, reverse=True)
    for idx, r in enumerate(results, start=1):
        r["rank"] = idx
        r["cap"] = cap_bucket(idx)

    now_utc = datetime.now(timezone.utc)
    payload = {
        "generatedAt": now_utc.isoformat(),
        "updatedAt": now_ist.strftime("%d%b%y %H:%M IST"),
        "marketOpen": market_open,
        "count": len(results),
        "stocks": results,
    }
    OUT_FILE.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")
    print(f"Wrote {len(results)} stocks to {OUT_FILE}")


if __name__ == "__main__":
    main()

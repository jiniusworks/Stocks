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

    # 1) Primary Nifty 500 list (sector/industry tags)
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
        target_date = (
            target_date.tz_localize(idx.tz)
            if target_date.tzinfo is None
            else target_date.tz_convert(idx.tz)
        )
    sub = close[idx <= target_date]
    return float(sub.iloc[-1]) if not sub.empty else None


def extract_series(data: pd.DataFrame, ticker: str, batch_len: int) -> tuple[pd.Series, pd.Series]:
    if data is None or data.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    if isinstance(data.columns, pd.MultiIndex):
        lvl0 = set(data.columns.get_level_values(0))
        lvl1 = set(data.columns.get_level_values(1))
        if ticker in lvl0:
            sub = data[ticker]
        elif ticker in lvl1:
            sub = data.xs(ticker, level=1, axis=1)
        else:
            return pd.Series(dtype=float), pd.Series(dtype=float)
    else:
        sub = data if batch_len == 1 else pd.DataFrame()
    if sub.empty or "Close" not in sub:
        return pd.Series(dtype=float), pd.Series(dtype=float)
    close = pd.to_numeric(sub["Close"], errors="coerce").dropna()
    vol = (
        pd.to_numeric(sub["Volume"], errors="coerce").reindex(close.index).fillna(0)
        if "Volume" in sub
        else pd.Series(0, index=close.index)
    )
    return close, vol


def fetch_pe_map(tickers: list[str], max_workers: int = 10) -> dict[str, float | None]:
    pe_map: dict[str, float | None] = {}

    def one_pe(t: str) -> tuple[str, float | None]:
        try:
            tk = yf.Ticker(t)
            val = getattr(tk.fast_info, "pe_ratio", None)
            if isinstance(val, (int, float)) and not math.isnan(val) and val > 0:
                return t, round(float(val), 2)
            full = tk.info or {}
            pe = full.get("trailingPE")
            if isinstance(pe, (int, float)) and not math.isnan(pe) and pe > 0:
                return t, round(float(pe), 2)
        except Exception:
            pass
        return t, None

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {pool.submit(one_pe, t): t for t in tickers}
        for fut in as_completed(futures):
            t, pe = fut.result()
            pe_map[t] = pe
    return pe_map


def compute_metrics(meta: dict, close: pd.Series, volume: pd.Series, pe: float | None) -> dict | None:
    if len(close) < 20:
        return None

    cmp = float(close.iloc[-1])
    dma_20 = float(close.tail(20).mean())
    dma_50 = float(close.tail(50).mean()) if len(close) >= 50 else None
    dma_100 = float(close.tail(100).mean()) if len(close) >= 100 else None
    dma_200 = float(close.tail(200).mean()) if len(close) >= 200 else None
    high_52w = float(close.tail(252).max())
    ath = float(close.max())

    # Volume / 20D Avg using prior 20 completed sessions
    latest_vol = int(volume.iloc[-1]) if len(volume) else 0
    prior_20_vol = volume.iloc[-21:-1] if len(volume) >= 21 else volume.iloc[:-1]
    avg_vol_20 = float(prior_20_vol.mean()) if len(prior_20_vol) > 0 else 0.0
    vol_ratio = round(latest_vol / avg_vol_20, 2) if avg_vol_20 > 0 else None

    last_ts = pd.Timestamp(close.index[-1])
    last_dt = last_ts.tz_localize(None) if getattr(last_ts, "tzinfo", None) else last_ts

    def lookback_return(days_approx: int) -> float | None:
        ref = close_on_or_before(close, last_dt - pd.Timedelta(days=days_approx))
        return safe_pct(cmp, ref)

    px_3y = close_on_or_before(close, last_dt - pd.DateOffset(years=3))
    px_5y = close_on_or_before(close, last_dt - pd.DateOffset(years=5))

    # Apr-Mar financial year returns from FY20 to FY27, descending
    fy_years = list(range(2027, 2018, -1))
    fy_marks = {y: close_on_or_before(close, pd.Timestamp(f"{y}-03-31")) for y in fy_years}

    fy_returns: dict[str, float | None] = {}
    for fy_end in range(2027, 2019, -1):
        label = f"FY{str(fy_end)[-2:]}"
        start_px = fy_marks.get(fy_end - 1)
        end_px = cmp if fy_end == 2027 and last_dt < pd.Timestamp("2027-03-31") else fy_marks.get(fy_end)
        if start_px and end_px:
            fy_returns[label] = safe_pct(end_px, start_px)

    upside_52w = safe_pct(high_52w, cmp)
    upside_ath = safe_pct(ath, cmp)

    return {
        **meta,
        "cmp": round(cmp, 2),
        "dma20": round(dma_20, 2),
        "dma50": round(dma_50, 2) if dma_50 is not None else None,
        "dma100": round(dma_100, 2) if dma_100 is not None else None,
        "dma200": round(dma_200, 2) if dma_200 is not None else None,
        "high52w": round(high_52w, 2),
        "ath": round(ath, 2),
        "aboveDma20": cmp > dma_20,
        "aboveDma50": dma_50 is not None and cmp > dma_50,
        "aboveDma100": dma_100 is not None and cmp > dma_100,
        "aboveDma200": dma_200 is not None and cmp > dma_200,
        "upsidePct": upside_52w,
        "upside52wPct": upside_52w,
        "upsideAthPct": upside_ath,
        "volume": latest_vol,
        "avgVol20d": int(round(avg_vol_20)) if avg_vol_20 > 0 else None,
        "volRatio20d": vol_ratio,
        "pe": pe,
        "ret1m": lookback_return(30),
        "ret3m": lookback_return(91),
        "ret6m": lookback_return(182),
        "ret1y": lookback_return(365),
        "cagr3y": cagr_pct(cmp, px_3y, 3),
        "cagr5y": cagr_pct(cmp, px_5y, 5),
        "fyReturns": fy_returns,
    }


def main() -> None:
    universe = fetch_nse_universe(limit=1000)
    tickers = [u["ticker"] for u in universe]
    meta_by_ticker = {u["ticker"]: u for u in universe}

    batch_size = 100
    records: list[dict] = []

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        data = yf.download(
            tickers=" ".join(batch),
            period="6y",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        pe_map = fetch_pe_map(batch, max_workers=10) if i < 600 else {}
        for t in batch:
            try:
                close, vol = extract_series(data, t, len(batch))
                rec = compute_metrics(meta_by_ticker[t], close, vol, pe=pe_map.get(t))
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

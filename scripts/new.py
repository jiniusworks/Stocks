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
NSE_URLS = [
    "https://nsearchives.nseindia.com/content/indices/ind_nifty500list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_niftysmallcap250_list.csv",
    "https://nsearchives.nseindia.com/content/indices/ind_niftymicrocap250_list.csv",
    "https://nsearchives.nseindia.com/content/equities/EQUITY_L.csv",
]


def cap_bucket_by_rank(rank: int) -> str:
    if rank <= 100:
        return "Large Cap"
    if rank <= 250:
        return "Mid Cap"
    if rank <= 500:
        return "Small Cap"
    return "Micro Cap"


def fetch_nse_universe(limit: int = 1000) -> list[dict]:
    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36",
        "Accept": "text/csv,application/json,*/*",
        "Referer": "https://www.nseindia.com/",
    }
    rows: list[dict] = []
    seen: set[str] = set()

    for url in NSE_URLS:
        if len(rows) >= limit:
            break
        try:
            resp = requests.get(url, headers=headers, timeout=20)
            resp.raise_for_status()
            df = pd.read_csv(io.StringIO(resp.text))
            sym_col = next((c for c in ["Symbol", "SYMBOL", "symbol"] if c in df.columns), df.columns[0])
            name_col = next(
                (c for c in ["Company Name", "NAME OF COMPANY", "name"] if c in df.columns),
                sym_col,
            )
            sec_col = next((c for c in ["Industry", "SECTOR", "Sector"] if c in df.columns), None)
            for _, r in df.iterrows():
                sym = str(r.get(sym_col, "")).strip().upper()
                if not sym or sym in seen or len(sym) > 20:
                    continue
                seen.add(sym)
                sector = str(r.get(sec_col, "NSE Equity")).strip() if sec_col else "NSE Equity"
                rows.append({
                    "symbol": sym,
                    "ticker": f"{sym}.NS",
                    "name": str(r.get(name_col, sym)).strip(),
                    "sector": sector or "NSE Equity",
                })
                if len(rows) >= limit:
                    break
        except Exception as exc:
            print(f"NSE list fetch failed ({url}): {exc}")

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
        if sym not in seen and len(rows) < limit:
            rows.append({"symbol": sym, "ticker": f"{sym}.NS", "name": name, "sector": sector})
            seen.add(sym)

    return rows[:limit]


def safe_pct(new_val: float | None, old_val: float | None) -> float | None:
    if old_val is None or new_val is None or old_val <= 0 or math.isnan(old_val) or math.isnan(new_val):
        return None
    return round(((new_val - old_val) / old_val) * 100, 2)


def cagr_pct(end_val: float | None, start_val: float | None, years: float) -> float | None:
    if not start_val or not end_val or start_val <= 0 or end_val <= 0:
        return None
    return round(((end_val / start_val) ** (1 / years) - 1) * 100, 2)


def close_on_or_before(close: pd.Series, target_date: pd.Timestamp) -> float | None:
    if close.empty:
        return None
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
    if close.empty:
        return pd.Series(dtype=float), pd.Series(dtype=float)

    if "Volume" in sub:
        vol = pd.to_numeric(sub["Volume"], errors="coerce").reindex(close.index).fillna(0)
    else:
        vol = pd.Series(0, index=close.index)
    return close, vol


def fetch_fundamentals_batch_yahoo(tickers: list[str]) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}
    headers = {"User-Agent": "Mozilla/5.0", "Accept": "application/json"}
    chunk_size = 50
    for i in range(0, len(tickers), chunk_size):
        chunk = tickers[i : i + chunk_size]
        try:
            resp = requests.get(
                "https://query1.finance.yahoo.com/v7/finance/quote",
                params={"symbols": ",".join(chunk), "fields": "trailingPE,marketCap"},
                headers=headers,
                timeout=15,
            )
            if resp.status_code == 200:
                results = resp.json().get("quoteResponse", {}).get("result", [])
                for item in results:
                    sym = item.get("symbol")
                    if not sym:
                        continue
                    pe = item.get("trailingPE")
                    mcap = item.get("marketCap")
                    out[sym] = {
                        "pe": round(float(pe), 2) if isinstance(pe, (int, float)) and not math.isnan(pe) and pe > 0 else None,
                        "mcapCr": round(float(mcap) / 1e7, 2) if isinstance(mcap, (int, float)) and not math.isnan(mcap) and mcap > 0 else None,
<<<<<<< HEAD
                        "roe": None,
                        "roce": None,
=======
>>>>>>> f62dbb7ce4206513261d8d29203fd66e418356d1
                    }
        except Exception:
            pass
    return out


def fetch_fundamentals_fallback(missing: list[str], max_workers: int = 8) -> dict[str, dict[str, float | None]]:
    out: dict[str, dict[str, float | None]] = {}

    def one(t: str) -> tuple[str, dict[str, float | None]]:
        pe_val = None
        mcap_cr = None
<<<<<<< HEAD
        roe_val = None
        roce_val = None
=======
>>>>>>> f62dbb7ce4206513261d8d29203fd66e418356d1
        try:
            tk = yf.Ticker(t)
            fi = tk.fast_info
            f_mcap = getattr(fi, "market_cap", None)
            if isinstance(f_mcap, (int, float)) and not math.isnan(f_mcap) and f_mcap > 0:
                mcap_cr = round(float(f_mcap) / 1e7, 2)
            info = tk.info or {}
            pe = info.get("trailingPE") or info.get("forwardPE")
            if isinstance(pe, (int, float)) and not math.isnan(pe) and pe > 0:
                pe_val = round(float(pe), 2)
            if mcap_cr is None:
                i_mcap = info.get("marketCap")
                if isinstance(i_mcap, (int, float)) and not math.isnan(i_mcap) and i_mcap > 0:
                    mcap_cr = round(float(i_mcap) / 1e7, 2)
<<<<<<< HEAD
            roe = info.get("returnOnEquity")
            if isinstance(roe, (int, float)) and not math.isnan(roe):
                roe_val = round(float(roe) * 100 if abs(roe) <= 2 else float(roe), 2)
            roa = info.get("returnOnAssets")
            if isinstance(roa, (int, float)) and not math.isnan(roa):
                roce_val = round(float(roa) * 100 if abs(roa) <= 2 else float(roa), 2)
        except Exception:
            pass
        return t, {"pe": pe_val, "mcapCr": mcap_cr, "roe": roe_val, "roce": roce_val}
=======
        except Exception:
            pass
        return t, {"pe": pe_val, "mcapCr": mcap_cr}
>>>>>>> f62dbb7ce4206513261d8d29203fd66e418356d1

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(one, t): t for t in missing}
        for f in as_completed(futs):
            t, res = f.result()
            out[t] = res
    return out


def compute_metrics(meta: dict, close: pd.Series, volume: pd.Series, fund: dict[str, float | None]) -> dict | None:
    if len(close) < 20:
        return None

    cmp = float(close.iloc[-1])
    dma_20 = float(close.tail(20).mean())
    dma_50 = float(close.tail(50).mean()) if len(close) >= 50 else None
    dma_100 = float(close.tail(100).mean()) if len(close) >= 100 else None
    dma_200 = float(close.tail(200).mean()) if len(close) >= 200 else None
    high_52w = float(close.tail(252).max())
    ath = float(close.max())

    latest_vol = int(volume.iloc[-1]) if len(volume) else 0
    active_vol = volume[volume > 0]
    prior_20_vol = active_vol.iloc[-21:-1] if len(active_vol) >= 21 else active_vol.iloc[:-1]
    avg_vol_20 = float(prior_20_vol.mean()) if len(prior_20_vol) > 0 else 0.0
    vol_ratio = round(latest_vol / avg_vol_20, 2) if avg_vol_20 > 0 else None

    last_ts = pd.Timestamp(close.index[-1])
    last_dt = last_ts.tz_localize(None) if getattr(last_ts, "tzinfo", None) else last_ts

    def lookback_return(days_approx: int) -> float | None:
        ref = close_on_or_before(close, last_dt - pd.Timedelta(days=days_approx))
        return safe_pct(cmp, ref)

    px_3y = close_on_or_before(close, last_dt - pd.DateOffset(years=3))
    px_5y = close_on_or_before(close, last_dt - pd.DateOffset(years=5))

    fy_marks = {y: close_on_or_before(close, pd.Timestamp(f"{y}-03-31")) for y in range(2019, 2028)}
    fy_returns: dict[str, float | None] = {}
    if fy_marks.get(2026):
        fy_returns["FY27"] = safe_pct(cmp, fy_marks[2026])
    for fy_end in range(2026, 2019, -1):
        label = f"FY{str(fy_end)[-2:]}"
        start_px = fy_marks.get(fy_end - 1)
        end_px = fy_marks.get(fy_end)
        if start_px and end_px:
            fy_returns[label] = safe_pct(end_px, start_px)

    upside_52w = safe_pct(high_52w, cmp)
    upside_ath = safe_pct(ath, cmp)

<<<<<<< HEAD
    # Compact weekly/sampled history for user start-date charts
    sampled = close.iloc[::5]
    history = [
        [pd.Timestamp(dt).strftime("%Y-%m-%d"), round(float(px), 2)]
        for dt, px in sampled.items()
    ]
    latest_dt_str = last_dt.strftime("%Y-%m-%d")
    if not history or history[-1][0] != latest_dt_str:
        history.append([latest_dt_str, round(cmp, 2)])

=======
>>>>>>> f62dbb7ce4206513261d8d29203fd66e418356d1
    return {
        **meta,
        "mcapCr": fund.get("mcapCr"),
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
        "pe": fund.get("pe"),
<<<<<<< HEAD
        "roe": fund.get("roe"),
        "roce": fund.get("roce"),
=======
>>>>>>> f62dbb7ce4206513261d8d29203fd66e418356d1
        "ret1m": lookback_return(30),
        "ret3m": lookback_return(91),
        "ret6m": lookback_return(182),
        "ret1y": lookback_return(365),
        "cagr3y": cagr_pct(cmp, px_3y, 3),
        "cagr5y": cagr_pct(cmp, px_5y, 5),
        "fyReturns": fy_returns,
<<<<<<< HEAD
        "history": history,
=======
>>>>>>> f62dbb7ce4206513261d8d29203fd66e418356d1
    }


def main() -> None:
    universe = fetch_nse_universe(limit=1000)
    tickers = [u["ticker"] for u in universe]
    meta_by_ticker = {u["ticker"]: u for u in universe}

    fund_map = fetch_fundamentals_batch_yahoo(tickers)
    missing = [t for t in tickers[:500] if t not in fund_map or fund_map[t].get("mcapCr") is None]
    if missing:
        fb = fetch_fundamentals_fallback(missing, max_workers=8)
        for t, vals in fb.items():
<<<<<<< HEAD
            cur = fund_map.setdefault(t, {"pe": None, "mcapCr": None, "roe": None, "roce": None})
            for k in ("pe", "mcapCr", "roe", "roce"):
                if vals.get(k) is not None:
                    cur[k] = vals[k]
=======
            cur = fund_map.setdefault(t, {"pe": None, "mcapCr": None})
            if vals.get("pe") is not None:
                cur["pe"] = vals["pe"]
            if vals.get("mcapCr") is not None:
                cur["mcapCr"] = vals["mcapCr"]
>>>>>>> f62dbb7ce4206513261d8d29203fd66e418356d1

    batch_size = 100
    records: list[dict] = []

    for i in range(0, len(tickers), batch_size):
        batch = tickers[i : i + batch_size]
        data = yf.download(
            tickers=" ".join(batch),
            period="8y",
            interval="1d",
            group_by="ticker",
            auto_adjust=True,
            threads=True,
            progress=False,
        )
        for t in batch:
            try:
                close, vol = extract_series(data, t, len(batch))
                rec = compute_metrics(meta_by_ticker[t], close, vol, fund_map.get(t, {}))
                if rec:
                    records.append(rec)
            except Exception:
                continue
        time.sleep(1.5)

<<<<<<< HEAD
=======
    # Sort descending by Market Cap (in crores), then assign MCap-based rank & cap bucket
>>>>>>> f62dbb7ce4206513261d8d29203fd66e418356d1
    records.sort(key=lambda r: (r.get("mcapCr") is not None, r.get("mcapCr") or -1), reverse=True)
    for idx, rec in enumerate(records):
        rank = idx + 1
        rec["rank"] = rank
        rec["cap"] = cap_bucket_by_rank(rank)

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

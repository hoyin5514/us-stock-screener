import datetime
import json
import math
from zoneinfo import ZoneInfo
import numpy as np
import pandas as pd
import requests
import yfinance as yf

HK_TZ = ZoneInfo("Asia/Hong_Kong")
ET_TZ = ZoneInfo("America/New_York")

# 核心追蹤與後備股票池（可隨時自行增減）
CORE_WATCHLIST = [
    "LSCC", "FTNT", "PANW", "SHOP", "NVDA", "AMD", "AVGO", "MRVL",
    "ARM", "NOW", "CRWD", "PLTR", "APP", "NET", "TSLA", "META",
    "MSFT", "AAPL", "AMZN", "GOOGL", "MU", "TSM", "ANET", "VRT",
    "USAR", "TSEM"
]


def is_quadruple_witching(d: datetime.date) -> bool:
    """美股四巫日：3、6、9、12 月第三個星期五"""
    return d.month in (3, 6, 9, 12) and d.weekday() == 4 and (15 <= d.day <= 21)


def safe_float(val, default=None):
    try:
        if val is None or (isinstance(val, float) and (math.isnan(val) or math.isinf(val))):
            return default
        return float(val)
    except Exception:
        return default


def get_us_universe() -> list[str]:
    """動態抓取 S&P 500 + Nasdaq 100 + 當日異動股，並合併核心名單"""
    tickers = set(CORE_WATCHLIST)
    headers = {"User-Agent": "Mozilla/5.0"}

    # 1. S&P 500
    try:
        resp = requests.get("https://en.wikipedia.org/wiki/List_of_S%26P_500_companies", headers=headers, timeout=15)
        tables = pd.read_html(resp.text)
        for sym in tables[0]["Symbol"].tolist():
            tickers.add(str(sym).replace(".", "-").strip())
    except Exception as e:
        print(f"[Warn] 無法抓取 S&P 500 名單: {e}")

    # 2. Nasdaq 100
    try:
        resp = requests.get("https://en.wikipedia.org/wiki/Nasdaq-100", headers=headers, timeout=15)
        tables = pd.read_html(resp.text)
        for tbl in tables:
            if "Ticker" in tbl.columns:
                for sym in tbl["Ticker"].tolist():
                    tickers.add(str(sym).replace(".", "-").strip())
                break
    except Exception as e:
        print(f"[Warn] 無法抓取 Nasdaq 100 名單: {e}")

    # 3. Yahoo Finance 當日活躍 / 升幅榜（補充中小盤 PRE Market 標的）
    for scr_id in ("day_gainers", "most_actives"):
        try:
            url = f"https://query1.finance.yahoo.com/v1/finance/screener/predefined/saved?count=50&scrIds={scr_id}"
            r = requests.get(url, headers=headers, timeout=10).json()
            quotes = r.get("finance", {}).get("result", [{}])[0].get("quotes", [])
            for q in quotes:
                sym = q.get("symbol")
                if sym and sym.isalpha() and len(sym) <= 5:
                    tickers.add(sym)
        except Exception:
            pass

    return sorted(tickers)


def check_fundamentals(ticker_obj: yf.Ticker) -> dict:
    """檢核 2A（自由現金流強勁/由負轉正）及 2B（近三季 YoY EPS 連續增長）"""
    fcf_ok, fcf_note = False, "數據不足"
    eps_ok, eps_growths = False, []

    try:
        cf = ticker_obj.cashflow
        if cf is not None and not cf.empty:
            for row_name in ("Free Cash Flow", "FreeCashFlow"):
                if row_name in cf.index:
                    vals = [safe_float(v) for v in cf.loc[row_name].dropna().tolist()]
                    if len(vals) >= 1 and vals[0] is not None:
                        latest_fcf = vals[0]
                        prev_fcf = vals[1] if len(vals) >= 2 else None
                        if latest_fcf > 0:
                            fcf_ok = True
                            if prev_fcf is not None and prev_fcf <= 0:
                                fcf_note = f"由負轉正 (${latest_fcf/1e6:,.0f}M)"
                            else:
                                fcf_note = f"強勁 (${latest_fcf/1e9:.2f}B)" if latest_fcf >= 1e9 else f"強勁 (${latest_fcf/1e6:,.0f}M)"
                        else:
                            fcf_note = f"負值 (${latest_fcf/1e6:,.0f}M)"
                    break
    except Exception:
        pass

    try:
        q_inc = ticker_obj.quarterly_income_stmt
        if q_inc is not None and not q_inc.empty:
            eps_row = None
            for row_name in ("Diluted EPS", "Basic EPS"):
                if row_name in q_inc.index:
                    eps_row = q_inc.loc[row_name].dropna()
                    break
            if eps_row is not None and len(eps_row) >= 7:
                vals = [safe_float(v) for v in eps_row.tolist()]
                checks = []
                for i in range(3):
                    curr_e, prev_e = vals[i], vals[i + 4]
                    if curr_e is not None and prev_e is not None and prev_e != 0:
                        yoy = ((curr_e - prev_e) / abs(prev_e)) * 100
                        eps_growths.append(round(yoy, 1))
                        checks.append(curr_e > prev_e)
                if len(checks) == 3 and all(checks):
                    eps_ok = True
    except Exception:
        pass

    return {
        "fcf_ok": fcf_ok,
        "fcf_note": fcf_note,
        "eps_ok": eps_ok,
        "eps_yoy_3q": eps_growths
    }


def fetch_benchmarks_and_news() -> tuple[dict, list]:
    """抓取 SPY、QQQ、DIA、IWM、10年美債、布蘭特期油與最新市場新聞"""
    benchmarks = {}
    pairs = [
        ("spy", "SPY"),
        ("qqq", "QQQ"),
        ("dia", "DIA"),
        ("iwm", "IWM"),
        ("us10y", "^TNX"),
        ("brent", "BZ=F"),
    ]
    for key, sym in pairs:
        try:
            hist = yf.Ticker(sym).history(period="5d")
            if len(hist) >= 2:
                close = float(hist["Close"].iloc[-1])
                prev = float(hist["Close"].iloc[-2])
                chg_pct = ((close - prev) / prev) * 100
                benchmarks[key] = {
                    "symbol": sym,
                    "price": round(close, 2),
                    "change_pct": round(chg_pct, 2)
                }
        except Exception:
            pass

    news_items = []
    try:
        raw_news = yf.Ticker("SPY").news or []
        for item in raw_news[:10]:
            content = item.get("content", item)
            title = content.get("title")
            pub = content.get("provider", {}).get("displayName", "Market News")
            link = content.get("canonicalUrl", {}).get("url", "")
            if title:
                news_items.append({
                    "title": title,
                    "source": pub,
                    "url": link
                })
    except Exception:
        pass

    return benchmarks, news_items


def run_scan():
    now_hk = datetime.datetime.now(HK_TZ)
    now_et = datetime.datetime.now(ET_TZ)

    print(f"[{now_hk.strftime('%Y-%m-%d %H:%M HKT')}] 開始執行美股全自動掃描...")

    universe = get_us_universe()
    print(f"總掃描候選股數量: {len(universe)}")

    dl_list = list(set(universe + ["SPY"]))
    data = yf.download(
        dl_list,
        period="1y",
        interval="1d",
        group_by="ticker",
        threads=True,
        auto_adjust=False,
        progress=False
    )

    spy_df = data["SPY"].dropna(subset=["Close"])
    spy_ret_1m = (spy_df["Close"].iloc[-1] / spy_df["Close"].iloc[-21] - 1) * 100 if len(spy_df) >= 21 else 0
    spy_last_date = spy_df.index[-1].date()
    is_witching_last_day = is_quadruple_witching(spy_last_date)

    tech_candidates = []
    pre_market_candidates = []

    for sym in universe:
        try:
            if sym not in data.columns.get_level_values(0):
                continue
            df = data[sym].dropna(subset=["Close", "High", "Low", "Volume"])
            if len(df) < 200:
                continue

            last_date = df.index[-1].date()
            last_is_witching = is_quadruple_witching(last_date)

            # 1C 成交額基準（若當日為四巫日，退回前一個非四巫日交易日）
            vol_idx = -2 if (last_is_witching and len(df) >= 2) else -1
            ref_close = float(df["Close"].iloc[vol_idx])
            ref_vol = float(df["Volume"].iloc[vol_idx])
            dollar_vol = ref_close * ref_vol

            if dollar_vol <= 50_000_000:
                continue

            close = float(df["Close"].iloc[-1])
            prev_close = float(df["Close"].iloc[-2])
            change_pct = ((close - prev_close) / prev_close) * 100

            # 2D: 股價 > 10MA > 50MA > 200MA
            ma10 = float(df["Close"].rolling(10).mean().iloc[-1])
            ma50 = float(df["Close"].rolling(50).mean().iloc[-1])
            ma200 = float(df["Close"].rolling(200).mean().iloc[-1])
            ma_aligned = close > ma10 > ma50 > ma200

            # 1D: 近 20 日平均日波幅 ADR% > 3%
            adr_pct = float(((df["High"] - df["Low"]) / df["Low"] * 100).tail(20).mean())

            # 2F: 距離 52 週最高價 15% 以內
            high_52w = float(df["High"].tail(252).max())
            dist_52w_pct = ((close - high_52w) / high_52w) * 100

            # 2C: 相對 SPY 強度（近 1 個月跑贏 SPY）
            ret_1m = (close / float(df["Close"].iloc[-21]) - 1) * 100 if len(df) >= 21 else 0
            rs_vs_spy = ret_1m - spy_ret_1m

            # 2E: 成交量 >= 50 日均量（四巫日排除失真）
            vol_ma50 = float(df["Volume"].rolling(50).mean().iloc[-1])
            vol_ratio = float(df["Volume"].iloc[-1]) / vol_ma50 if vol_ma50 > 0 else 0
            vol_ok = True if last_is_witching else (vol_ratio >= 1.0)

            if ma_aligned and adr_pct > 3.0 and dist_52w_pct >= -15.0 and rs_vs_spy > 0:
                tech_candidates.append({
                    "ticker": sym,
                    "price": round(close, 2),
                    "change_pct": round(change_pct, 2),
                    "ma10": round(ma10, 2),
                    "ma50": round(ma50, 2),
                    "ma200": round(ma200, 2),
                    "high_52w": round(high_52w, 2),
                    "dist_52w_pct": round(dist_52w_pct, 2),
                    "adr_pct": round(adr_pct, 2),
                    "dollar_vol_m": round(dollar_vol / 1e6, 1),
                    "vol_ratio": round(vol_ratio, 2),
                    "vol_ok": vol_ok,
                    "witching_vol_skipped": last_is_witching,
                    "rs_1m_vs_spy": round(rs_vs_spy, 2),
                    "ret_1m": round(ret_1m, 2),
                    "history_60d": [round(float(x), 2) for x in df["Close"].tail(60).tolist()]
                })

            pre_market_candidates.append((sym, close, dollar_vol, last_is_witching))

        except Exception:
            continue

    strong_momentum = []
    quasi_momentum = []

    for item in sorted(tech_candidates, key=lambda x: x["rs_1m_vs_spy"], reverse=True)[:40]:
        try:
            t_obj = yf.Ticker(item["ticker"])
            info = t_obj.info or {}
            fund = check_fundamentals(t_obj)

            item["name"] = info.get("shortName") or info.get("longName") or item["ticker"]
            item["sector"] = info.get("sector", "N/A")
            item["market_cap_b"] = round((info.get("marketCap") or 0) / 1e9, 2)
            item.update(fund)

            if fund["fcf_ok"] and fund["eps_ok"]:
                if item["vol_ok"]:
                    item["tier"] = "strong"
                    strong_momentum.append(item)
                else:
                    item["tier"] = "quasi"
                    quasi_momentum.append(item)
        except Exception:
            continue

    pre_market_list = []
    pre_market_candidates.sort(key=lambda x: x[2], reverse=True)
    for sym, prev_close, dollar_vol, prev_is_witching in pre_market_candidates[:100]:
        try:
            info = yf.Ticker(sym).info or {}
            pm_price = safe_float(info.get("preMarketPrice"))
            mcap = safe_float(info.get("marketCap"), 0)
            if not pm_price or prev_close <= 0:
                continue

            gap_pct = ((pm_price - prev_close) / prev_close) * 100
            is_large_cap = mcap >= 20_000_000_000

            if (is_large_cap and gap_pct >= 5.0) or (not is_large_cap and gap_pct >= 15.0):
                pre_market_list.append({
                    "ticker": sym,
                    "name": info.get("shortName") or sym,
                    "market_cap_b": round(mcap / 1e9, 2),
                    "prev_close": round(prev_close, 2),
                    "pre_market_price": round(pm_price, 2),
                    "gap_pct": round(gap_pct, 2),
                    "prev_dollar_vol_m": round(dollar_vol / 1e6, 1),
                    "track": "中大型股 ≥5%" if is_large_cap else "一般股 ≥15%",
                    "witching_fallback_used": prev_is_witching
                })
        except Exception:
            continue

    pre_market_list.sort(key=lambda x: x["gap_pct"], reverse=True)

    benchmarks, news_items = fetch_benchmarks_and_news()

    output = {
        "updated_at_hkt": now_hk.strftime("%Y-%m-%d %H:%M:%S HKT"),
        "updated_at_et": now_et.strftime("%Y-%m-%d %H:%M:%S ET"),
        "last_trade_date": spy_last_date.isoformat(),
        "is_quadruple_witching": is_witching_last_day,
        "benchmarks": benchmarks,
        "news": news_items,
        "strong_momentum": strong_momentum,
        "quasi_momentum": quasi_momentum,
        "pre_market": pre_market_list
    }

    with open("data.json", "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)

    print(
        f"掃描完成！強動能: {len(strong_momentum)} 隻 | "
        f"準強動能: {len(quasi_momentum)} 隻 | "
        f"PRE Market: {len(pre_market_list)} 隻"
    )


if __name__ == "__main__":
    run_scan()

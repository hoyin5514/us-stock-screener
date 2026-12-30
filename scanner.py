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

# 核心追蹤與網安/成長/AI 基礎設施股票池（可隨時自行增減）
CORE_WATCHLIST = [
    # 網安與雲端基礎設施（新增 RBRK, OKTA, NTSK, NET, BB 等）
    "RBRK", "OKTA", "NTSK", "NET", "BB", "FTNT", "PANW", "CRWD",
    "ZS", "S", "CYBR", "CHKP", "QLYS", "TENB", "VRNS", "SAIL",
    # 高成長軟件與 SaaS
    "SHOP", "NOW", "PLTR", "APP", "DDOG", "SNOW", "MDB", "IOT",
    "RDDT", "DUOL", "GTLB", "DOCU", "ESTC", "CFLT", "MNDY", "TTD",
    # 半導體、光通訊與 AI 基建
    "LSCC", "NVDA", "AMD", "AVGO", "MRVL", "ARM", "MU", "TSM",
    "ANET", "VRT", "ALAB", "CLS", "COHR", "LITE", "CIEN", "TSEM",
    "SMCI", "DELL", "MOD", "GEV", "CEG", "VST",
    # 科技巨頭與熱門主題股
    "TSLA", "META", "MSFT", "AAPL", "AMZN", "GOOGL",
    "USAR", "OKLO", "IONQ", "LUNR", "RDW", "CRCL", "NBIS", "GLXY", "SEDG"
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

    # 3. Yahoo Finance 當日活躍 / 升幅榜（補充中小盤與 PRE Market 標的）
    for scr_id in ("day_gainers", "most_actives", "growth_technology_stocks"):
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


def check_fundamentals(ticker_obj: yf.Ticker, info: dict) -> dict:
    """
    檢核 2A（自由現金流強勁/由負轉正）及 2B（近三季 YoY EPS 連續增長）。
    2B 優先採用 Non-GAAP Reported EPS (earnings_dates)，並對數據不足 7 季的標的作容錯處理。
    """
    fcf_ok, fcf_note = False, "數據不足"
    eps_ok, eps_growths = False, []
    eps_source = "Non-GAAP"

    # --- 2A: 自由現金流 (FCF) ---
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
        # 後備：若年報 cashflow 缺失，改讀 info.freeCashflow
        if fcf_note == "數據不足":
            info_fcf = safe_float(info.get("freeCashflow"))
            if info_fcf is not None:
                if info_fcf > 0:
                    fcf_ok = True
                    fcf_note = f"強勁 (${info_fcf/1e9:.2f}B)" if info_fcf >= 1e9 else f"強勁 (${info_fcf/1e6:,.0f}M)"
                else:
                    fcf_note = f"負值 (${info_fcf/1e6:,.0f}M)"
    except Exception:
        pass

    # --- 2B: Non-GAAP EPS 增長（優先 earnings_dates） ---
    try:
        ed = ticker_obj.get_earnings_dates(limit=12)
        if ed is not None and not ed.empty and "Reported EPS" in ed.columns:
            rep = ed["Reported EPS"].dropna()
            vals = [safe_float(v) for v in rep.tolist() if safe_float(v) is not None]
            if len(vals) >= 7:
                checks = []
                for i in range(3):
                    curr_e, prev_e = vals[i], vals[i + 4]
                    if prev_e != 0:
                        yoy = ((curr_e - prev_e) / abs(prev_e)) * 100
                        eps_growths.append(round(yoy, 1))
                        checks.append(curr_e > prev_e)
                    else:
                        checks.append(curr_e > 0)
                        eps_growths.append(100.0 if curr_e > 0 else 0.0)
                if len(checks) == 3 and all(checks):
                    eps_ok = True
            elif len(vals) >= 5:
                # 數據僅夠對比 1~2 季 YoY（例如次新股或歷史較短）
                pairs = min(3, len(vals) - 4)
                checks = []
                for i in range(pairs):
                    curr_e, prev_e = vals[i], vals[i + 4]
                    if prev_e != 0:
                        yoy = ((curr_e - prev_e) / abs(prev_e)) * 100
                        eps_growths.append(round(yoy, 1))
                        checks.append(curr_e > prev_e)
                if checks and all(checks):
                    eps_ok = True
            elif len(vals) >= 2:
                # 次新股不足 5 季：檢查近兩季 EPS 環比改善或為正
                if vals[0] > vals[1]:
                    eps_ok = True
                    eps_growths = [round(vals[0], 2), round(vals[1], 2)]
                    eps_source = "Non-GAAP (QoQ)"
    except Exception:
        pass

    # --- 後備方案：若 Non-GAAP 抓不到，改讀 quarterly_income_stmt 或 info ---
    if not eps_ok and not eps_growths:
        eps_source = "GAAP/Info"
        try:
            q_inc = ticker_obj.quarterly_income_stmt
            if q_inc is not None and not q_inc.empty:
                eps_row = None
                for row_name in ("Diluted EPS", "Basic EPS"):
                    if row_name in q_inc.index:
                        eps_row = q_inc.loc[row_name].dropna()
                        break
                if eps_row is not None and len(eps_row) >= 5:
                    vals = [safe_float(v) for v in eps_row.tolist()]
                    pairs = min(3, len(vals) - 4)
                    checks = []
                    for i in range(pairs):
                        curr_e, prev_e = vals[i], vals[i + 4]
                        if curr_e is not None and prev_e is not None and prev_e != 0:
                            yoy = ((curr_e - prev_e) / abs(prev_e)) * 100
                            eps_growths.append(round(yoy, 1))
                            checks.append(curr_e > prev_e)
                    if checks and all(checks):
                        eps_ok = True
        except Exception:
            pass

        if not eps_ok:
            eqg = safe_float(info.get("earningsQuarterlyGrowth"))
            if eqg is not None and eqg > 0:
                eps_ok = True
                eps_growths = [round(eqg * 100, 1)]

    return {
        "fcf_ok": fcf_ok,
        "fcf_note": fcf_note,
        "eps_ok": eps_ok,
        "eps_yoy_3q": eps_growths,
        "eps_source": eps_source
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
            # 支援次新股：最少 50 個交易日即可納入評估（不再要求強制 200 日）
            if len(df) < 50:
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

            # 2D: 均線多頭排列（上市滿 200 日用 10>50>200MA；未滿 200 日次新股用 10>50MA）
            is_ipo_short = len(df) < 200
            ma10 = float(df["Close"].rolling(10).mean().iloc[-1])
            ma50 = float(df["Close"].rolling(50).mean().iloc[-1])
            if not is_ipo_short:
                ma200 = float(df["Close"].rolling(200).mean().iloc[-1])
                ma_aligned = close > ma10 > ma50 > ma200
            else:
                ma200 = 0.0
                ma_aligned = close > ma10 > ma50

            # 1D: 近 20 日平均日波幅 ADR% > 3%
            adr_pct = float(((df["High"] - df["Low"]) / df["Low"] * 100).tail(20).mean())

            # 2F: 距離 52 週最高價（或上市以來最高價）15% 以內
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
                    "is_ipo_short": is_ipo_short,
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

    # 擴大基本面檢核上限至前 60 隻技術面最強候選股
    for item in sorted(tech_candidates, key=lambda x: x["rs_1m_vs_spy"], reverse=True)[:60]:
        try:
            t_obj = yf.Ticker(item["ticker"])
            info = t_obj.info or {}
            fund = check_fundamentals(t_obj, info)

            name = info.get("shortName") or info.get("longName") or item["ticker"]
            if item.get("is_ipo_short"):
                name = f"{name} [次新股]"
            item["name"] = name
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

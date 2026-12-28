#!/usr/bin/env python3
"""
AI Stock Signal Bot  -  price trend + news sentiment -> BUY / SELL / HOLD

This bot gives SIGNALS only. It never places trades. You decide and you click.

Usage (from the folder this file is in):
    python ai_trading_bot.py                    # daily signals + HTML report
    python ai_trading_bot.py --tickers MU AMD   # just a few tickers
    python ai_trading_bot.py --no-news          # skip headlines (faster)
    python ai_trading_bot.py --no-street        # skip analysts / P/E / institutions / options
    python ai_trading_bot.py --refresh          # re-pull analyst/options data even if pulled today
    python ai_trading_bot.py --finbert          # stronger finance AI model for news (big download)
    python ai_trading_bot.py --backtest         # test the price rules + market switch on past data
    python ai_trading_bot.py --test-alert       # check email / phone alerts
    python ai_trading_bot.py --check            # check add-ons and data connection
    python ai_trading_bot.py --web site         # also write a website copy into ./site (used by GitHub)

Files it uses (all optional, next to this script):
    config.json     tickers, weights, thresholds
    holdings.csv    ticker,shares,avg_cost   -> adds P/L, position size checks
Files it writes (in ./reports):
    report_YYYY-MM-DD.html, signals_history.csv, backtest_YYYY-MM-DD.csv
"""

from __future__ import annotations

import argparse
import csv
import html
import json
import math
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import quote_plus

import numpy as np
import pandas as pd

BASE = Path(__file__).resolve().parent
REPORTS = BASE / "reports"

DISCLAIMER = ("Signals come from simple rules on price, headlines, analyst and market data. "
              "They are not financial advice and can be wrong, especially around earnings "
              "and big news. Leveraged ETFs (SOXL, CRDU) can lose value fast.")

# --------------------------------------------------------------------------------------
# Config
# --------------------------------------------------------------------------------------

DEFAULT_CONFIG = {
    "watchlist": [],
    # The bot picks its own list: the biggest `auto_top` AI companies from `pool` (by market value,
    # re-ranked weekly), plus anything in `always_include` (e.g. the stocks/ETFs you own).
    "universe": {"auto_top": 50, "always_include": [],
                 "pool": ["NVDA", "AMD", "AVGO", "TSM", "MU", "SKHY", "MRVL", "ARM", "QCOM", "INTC", "CBRS", "ALAB", "CRDO", "MPWR", "SMCI",
                          "ASML", "AMAT", "LRCX", "KLAC", "TER", "SNDK", "WDC", "STX", "PSTG",
                          "ANET", "CSCO", "CIEN", "COHR", "LITE", "FN", "CLS", "GLW", "DELL", "HPE",
                          "VRT", "ETN", "GEV", "VST", "CEG", "PWR", "EQIX", "DLR", "CRWV", "NBIS", "IREN",
                          "MSFT", "GOOGL", "AMZN", "META", "ORCL", "AAPL", "IBM", "TSLA", "ANT", "SPCX",
                          "PLTR", "NOW", "CRM", "SNOW", "DDOG", "CRWD", "PANW", "NET", "APP", "ADBE"]},
    "benchmark": "SMH",
    "leveraged": {},
    "news_queries": {},
    "weights": {"technical": 0.40, "news": 0.20, "street": 0.25, "market": 0.15},
    "technical_weights": {"trend": 0.30, "momentum": 0.20, "roc20": 0.15,
                          "relative_strength": 0.15, "rsi": 0.10, "volume": 0.10},
    "street_weights": {"earnings": 0.30, "analysts": 0.30, "valuation": 0.15, "institutions": 0.10, "options": 0.15},
    "thresholds": {"strong_buy": 55, "buy": 25, "sell": -25, "strong_sell": -55},
    "risk": {"atr_stop_multiple": 3.0, "no_new_buy_rsi": 80, "trim_rsi": 75,
             "trim_extension_pct": 30, "earnings_warning_days": 7,
             "max_position_pct": 20, "max_leveraged_pct": 15, "leader_earnings_warning_days": 7},
    "news": {"lookback_days": 7, "half_life_days": 2, "max_headlines": 40,
             "sector_queries": ["semiconductor stocks", "AI stocks", "Nvidia", "TSMC", "AI data center capex"]},
    "backtest": {"years": 3, "enter_score": 25, "exit_score": -15, "cost_bps": 10},
    "regime": {"index": "QQQ", "vix": "^VIX", "yield": "^TNX", "vix_caution": 22, "vix_risk_off": 30,
               "vix_jump_pct": 30, "yield_jump_pts": 0.35, "caution_buy_threshold_add": 0},
    "leaders": {"NVDA": "Nvidia", "TSM": "TSMC", "MSFT": "Microsoft", "GOOGL": "Alphabet",
                "AMZN": "Amazon", "META": "Meta"},
    "market_weights": {"semis": 0.35, "leaders": 0.20, "regime": 0.25, "sector_news": 0.20},
    "sizing": {"portfolio_value": 0, "cash": 0, "risk_per_trade_pct": 1.0,
               "leveraged_risk_factor": 0.5, "trim_fraction": 0.25},
    # Your name and an optional note, shown under the title and at the bottom of the page
    "about": {"made_by": "", "note": "", "link": ""},
    # Live prices on the page (TradingView, slightly delayed). Swap any symbol that doesn't show.
    "live": {"enabled": True,
             "cards": [["FOREXCOM:SPXUSD", "S&P 500"], ["FOREXCOM:NSXUSD", "Nasdaq 100"],
                       ["FOREXCOM:DJI", "Dow 30"], ["CAPITALCOM:VIX", "VIX"]],
             "tape": [["FOREXCOM:SPXUSD", "S&P 500"], ["FOREXCOM:NSXUSD", "Nasdaq 100"], ["FOREXCOM:DJI", "Dow 30"],
                      ["CAPITALCOM:VIX", "VIX"], ["NASDAQ:NVDA", "Nvidia"], ["NASDAQ:SMH", "Chip stocks (SMH)"]]},
    "alerts": {"send_when": "changes", "desktop_popup": True,
               "email": {"enabled": False, "smtp_server": "smtp.gmail.com", "smtp_port": 587,
                         "from": "", "to": "", "password": ""},
               "ntfy": {"enabled": False, "server": "https://ntfy.sh", "topic": ""}},
}


def use_windows_certificates(verbose: bool = False) -> bool:
    """Company / work networks often check secure (https) traffic with their own certificate.
    Windows trusts it, but Python keeps its own list and doesn't, so downloads fail with
    CERTIFICATE_VERIFY_FAILED. Fix: one certificate file = Python's usual list + the
    certificates Windows trusts, and point the download libraries at it.
    Security checks stay ON - this only adds certificates Windows already trusts."""
    import os
    import ssl
    if sys.platform != "win32" or os.environ.get("AI_BOT_NO_WINDOWS_CERTS"):
        return False
    try:
        import certifi
        pems, seen = [Path(certifi.where()).read_text(encoding="utf-8")], set()
        server_auth = "1.3.6.1.5.5.7.3.1"
        for store in ("ROOT", "CA"):
            for cert, enc, trust in ssl.enum_certificates(store):
                if enc != "x509_asn" or cert in seen:
                    continue
                if trust is not True and not (isinstance(trust, (set, frozenset)) and server_auth in trust):
                    continue
                seen.add(cert)
                pems.append(ssl.DER_cert_to_PEM_cert(cert))
        out = REPORTS / "cache" / "ca-bundle.pem"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("\n".join(pems), encoding="utf-8")
        for var in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE", "CURL_CA_BUNDLE"):
            os.environ[var] = str(out)
        if verbose:
            print(f"  OK       using Python's certificates + {len(seen)} trusted by Windows")
        return True
    except Exception as e:
        print(f"  ! could not read the Windows certificates ({e}) - downloads may fail on a company network")
        return False


def _merge(base: dict, extra: dict) -> dict:
    out = dict(base)
    for k, v in extra.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def load_config(path: Path) -> dict:
    cfg = json.loads(json.dumps(DEFAULT_CONFIG))
    if path.exists():
        cfg = _merge(cfg, json.loads(path.read_text(encoding="utf-8")))
    cfg["watchlist"] = [t.upper().strip() for t in cfg.get("watchlist") or []]
    return cfg


def load_holdings(path: Path) -> dict:
    """holdings.csv with columns: ticker,shares,avg_cost (avg_cost optional)."""
    if not path.exists():
        return {}
    out = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            t = (row.get("ticker") or "").upper().strip()
            if not t or t.startswith("#"):
                continue
            try:
                shares = float(row.get("shares") or 0)
            except ValueError:
                continue
            try:
                cost = float(row.get("avg_cost") or "nan")
            except ValueError:
                cost = float("nan")
            out[t] = {"shares": shares, "avg_cost": cost}
    return out


# --------------------------------------------------------------------------------------
# Data fetching (kept in small functions so they're easy to swap or test)
# --------------------------------------------------------------------------------------

def fetch_history(ticker: str, period: str = "2y") -> pd.DataFrame:
    import yfinance as yf
    for attempt in range(3):
        try:
            df = yf.Ticker(ticker).history(period=period, auto_adjust=True)
            if df is not None and not df.empty:
                df = df[["Open", "High", "Low", "Close", "Volume"]].dropna()
                df.index = pd.to_datetime(df.index).tz_localize(None)
                return df
        except Exception as e:  # network hiccup / rate limit
            if attempt == 2:
                print(f"  ! price download failed for {ticker}: {e}")
        time.sleep(1.5 * (attempt + 1))
    return pd.DataFrame()


def fetch_volumes(tickers: list[str]) -> dict[str, float]:
    """Shares traded so far on the latest day, for many tickers in one go (used by the 15-minute volume refresh)."""
    import yfinance as yf
    out: dict[str, float] = {}
    for attempt in range(2):
        try:
            df = yf.download(tickers, period="5d", interval="1d", group_by="ticker", auto_adjust=False,
                             progress=False, threads=True)
            if df is None or df.empty:
                raise ValueError("no data")
            for t in tickers:
                try:
                    if isinstance(df.columns, pd.MultiIndex):
                        if t not in df.columns.get_level_values(0):
                            continue
                        vol = df[t]["Volume"]
                    else:
                        vol = df["Volume"]
                    vol = vol.dropna()
                    if len(vol) and float(vol.iloc[-1]) > 0:
                        out[t] = float(vol.iloc[-1])
                except Exception:
                    pass
            if out:
                return out
        except Exception as e:
            print(f"  ! volume download failed: {e}")
        time.sleep(20)
    return out


def _live_json(volumes: dict[str, float]) -> str:
    now, zone = _now_eastern()
    when = now.strftime("%I:%M %p").lstrip("0").lower() + (" " + zone if zone else "")
    return json.dumps({"time": when, "volume": {t: round(float(v or 0)) for t, v in volumes.items()}})


def refresh_volume_only(site: Path) -> int | None:
    """Quick run between the hourly checks: re-publish the last page with fresh volume numbers.
    Returns None if there is no saved page yet (then a full run is done instead)."""
    saved = REPORTS / "cache" / "web"
    if not (saved / "index.html").exists() or not (saved / "live.json").exists():
        print("No saved page yet - doing a full run instead.")
        return None
    import shutil
    site.mkdir(parents=True, exist_ok=True)
    for f in saved.iterdir():
        if f.is_file():
            shutil.copy(f, site / f.name)
    old = json.loads((saved / "live.json").read_text(encoding="utf-8")).get("volume", {})
    fresh = fetch_volumes(sorted(old))
    print(f"Volume refreshed for {len(fresh)} of {len(old)} stocks.")
    if fresh:                                 # if Yahoo didn't answer, the last numbers (and their time) stay
        (site / "live.json").write_text(_live_json({**old, **fresh}), encoding="utf-8")
    return 0


def fetch_earnings_date(ticker: str):
    """Next earnings date if Yahoo has one, else None."""
    try:
        import yfinance as yf
        cal = yf.Ticker(ticker).calendar
        dates = None
        if isinstance(cal, dict):
            dates = cal.get("Earnings Date")
        elif isinstance(cal, pd.DataFrame) and "Earnings Date" in cal.index:
            dates = list(cal.loc["Earnings Date"].values)
        if not dates:
            return None
        if not isinstance(dates, (list, tuple)):
            dates = [dates]
        today = pd.Timestamp.today().normalize()
        future = [pd.Timestamp(d) for d in dates if pd.Timestamp(d) >= today]
        return min(future) if future else None
    except Exception:
        return None


def _norm_title(t: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", t.lower())[:70]


def fetch_news(ticker: str | None, query: str | None, lookback_days: int, max_items: int) -> list[dict]:
    """Headlines from Yahoo Finance (by ticker) and Google News RSS (by company name)."""
    items: list[dict] = []
    now = datetime.now(timezone.utc)

    # 1) Yahoo Finance news for the ticker
    if ticker:
        try:
            import yfinance as yf
            for n in (yf.Ticker(ticker).news or []):
                c = n.get("content", n) if isinstance(n, dict) else {}
                title = c.get("title")
                if not title:
                    continue
                ts = c.get("pubDate") or c.get("displayTime")
                if ts:
                    dt = pd.Timestamp(ts).tz_convert("UTC") if pd.Timestamp(ts).tzinfo else pd.Timestamp(ts, tz="UTC")
                elif n.get("providerPublishTime"):
                    dt = pd.Timestamp(n["providerPublishTime"], unit="s", tz="UTC")
                else:
                    continue
                link = ((c.get("canonicalUrl") or {}).get("url") or (c.get("clickThroughUrl") or {}).get("url")
                        or c.get("link") or n.get("link") or "")
                source = (c.get("provider") or {}).get("displayName") or n.get("publisher") or "Yahoo Finance"
                items.append({"title": title.strip(), "time": dt.to_pydatetime(), "link": link, "source": source})
        except Exception as e:
            print(f"  ! Yahoo news failed for {ticker}: {e}")

    # 2) Google News RSS search
    if query:
        try:
            import feedparser
            import requests
            q = quote_plus(f"{query} when:{lookback_days}d")
            url = f"https://news.google.com/rss/search?q={q}&hl=en-US&gl=US&ceid=US:en"
            r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0 (ai-stock-bot)"})
            feed = feedparser.parse(r.content)
            for e in feed.entries:
                title = e.get("title", "")
                source = (e.get("source") or {}).get("title", "")
                if source and title.endswith(" - " + source):
                    title = title[: -len(" - " + source)]
                if not e.get("published_parsed"):
                    continue
                dt = datetime(*e.published_parsed[:6], tzinfo=timezone.utc)
                items.append({"title": title.strip(), "time": dt, "link": e.get("link", ""), "source": source or "Google News"})
        except Exception as e:
            print(f"  ! Google News failed for '{query}': {e}")

    # keep recent, de-duplicate, newest first
    seen, clean = set(), []
    for it in sorted(items, key=lambda x: x["time"], reverse=True):
        age_days = (now - it["time"]).total_seconds() / 86400
        key = _norm_title(it["title"])
        if age_days > lookback_days or age_days < -1 or not key or key in seen:
            continue
        seen.add(key)
        it["age_days"] = max(age_days, 0.0)
        clean.append(it)
    return clean[:max_items]


# --------------------------------------------------------------------------------------
# News sentiment
# --------------------------------------------------------------------------------------

# Finance words VADER doesn't know (or gets wrong). Scale is about -4..+4.
FIN_LEXICON = {
    "beat": 2.0, "beats": 2.0, "miss": -2.0, "misses": -2.0, "missed": -2.0,
    "upgrade": 2.5, "upgrades": 2.5, "upgraded": 2.5,
    "downgrade": -2.5, "downgrades": -2.5, "downgraded": -2.5,
    "surge": 2.5, "surges": 2.5, "surged": 2.5, "soar": 2.5, "soars": 2.5, "soared": 2.5,
    "jump": 1.8, "jumps": 1.8, "jumped": 1.8, "rally": 2.0, "rallies": 2.0, "rallied": 2.0,
    "climb": 1.5, "climbs": 1.5, "gain": 1.5, "gains": 1.5, "rebound": 1.5, "rebounds": 1.5,
    "record": 1.5, "outperform": 2.0, "outperforms": 2.0, "overweight": 1.5,
    "bullish": 2.5, "upbeat": 2.0, "buyback": 1.5, "partnership": 1.2, "wins": 1.5,
    "plunge": -3.0, "plunges": -3.0, "plunged": -3.0, "tumble": -2.5, "tumbles": -2.5, "tumbled": -2.5,
    "slump": -2.5, "slumps": -2.5, "sink": -2.0, "sinks": -2.0, "slide": -1.8, "slides": -1.8,
    "drop": -1.5, "drops": -1.5, "dropped": -1.5, "fall": -1.5, "falls": -1.5, "fell": -1.5,
    "selloff": -2.5, "sell-off": -2.5, "crash": -3.0, "crashes": -3.0,
    "underperform": -2.0, "underweight": -1.5, "bearish": -2.5, "bubble": -1.5,
    "warns": -2.0, "warning": -1.5, "lawsuit": -2.0, "probe": -1.5, "investigation": -1.5,
    "ban": -2.0, "curbs": -1.5, "tariff": -1.2, "tariffs": -1.2, "layoffs": -1.5,
    "dilution": -2.0, "glut": -2.0, "oversupply": -2.0, "shortage": 0.5,
    "weak": -1.5, "weaker": -1.5, "strong": 1.5, "stronger": 1.5,
}

PHRASE_BOOSTS = [
    (r"price target (raised|hike|boost|lift|increase)", 0.30),
    (r"(raises?|lifts?|boosts?|hikes?|ups|bumps?) .{0,30}price target", 0.30),
    (r"(cuts?|lowers?|slashes|trims?|reduces?) .{0,30}price target", -0.30),
    (r"(raises?|raised|lifts?|boosts?|hikes?) (its |full-year |annual )?(guidance|outlook|forecast)", 0.40),
    (r"(beats?|tops?|topped|crush(es)?) (estimates|expectations|forecasts)", 0.30),
    (r"upgrade[sd]? (to )?(buy|outperform|overweight|strong buy)", 0.30),
    (r"price target (cut|lowered|slashed|trimmed|reduced)", -0.30),
    (r"(cuts?|lowers?|lowered|slashes|slashed) (its )?(guidance|outlook|forecast)", -0.40),
    (r"(miss(es|ed)?|falls? short of) (estimates|expectations|forecasts)", -0.30),
    (r"downgrade[sd]? (to )?(sell|underperform|underweight|neutral|hold|equal.weight)", -0.30),
    (r"export (curbs|controls|restrictions|ban)", -0.20),
    (r"short.seller|short report", -0.40),
]


class SentimentScorer:
    def __init__(self, use_finbert: bool = False):
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        self.vader = SentimentIntensityAnalyzer()
        self.vader.lexicon.update(FIN_LEXICON)
        self.finbert = None
        if use_finbert:
            try:
                from transformers import pipeline
                print("Loading FinBERT model (first time downloads ~400 MB)...")
                self.finbert = pipeline("text-classification", model="ProsusAI/finbert", top_k=None)
            except Exception as e:
                print(f"  ! FinBERT not available ({e}); using VADER instead.")

    def score(self, text: str) -> float:
        if self.finbert is not None:
            res = self.finbert(text[:512])
            res = res[0] if res and isinstance(res[0], list) else res
            probs = {r["label"].lower(): r["score"] for r in res}
            s = probs.get("positive", 0) - probs.get("negative", 0)
        else:
            s = self.vader.polarity_scores(text)["compound"]
        low = text.lower()
        for pat, boost in PHRASE_BOOSTS:
            if re.search(pat, low):
                s += boost
        return float(np.clip(s, -1, 1))


def news_score(items: list[dict], scorer: SentimentScorer, half_life_days: float) -> dict:
    """Recency-weighted headline sentiment -> -100..+100, shrunk when there are few headlines."""
    if not items:
        return {"score": 0.0, "count": 0, "items": []}
    for it in items:
        it["sentiment"] = scorer.score(it["title"])
        it["weight"] = 0.5 ** (it["age_days"] / half_life_days)
    w = np.array([it["weight"] for it in items])
    s = np.array([it["sentiment"] for it in items])
    mean = float((w * s).sum() / w.sum())
    confidence = min(1.0, w.sum() / 4.0)          # ~4 fresh headlines = full confidence
    score = float(np.clip(mean / 0.5, -1, 1) * confidence * 100)
    return {"score": score, "count": len(items), "mean": mean, "items": items}


# --------------------------------------------------------------------------------------
# "Street" data: analysts, price targets, valuation, institutions, insiders, options
# --------------------------------------------------------------------------------------

INFO_KEYS = ["quoteType", "trailingPE", "forwardPE", "pegRatio", "trailingPegRatio",
             "priceToSalesTrailing12Months", "revenueGrowth", "earningsGrowth",
             "recommendationMean", "recommendationKey", "numberOfAnalystOpinions",
             "targetMeanPrice", "targetMedianPrice", "targetHighPrice", "targetLowPrice",
             "heldPercentInstitutions", "shortPercentOfFloat"]


def _num(v):
    try:
        v = float(v)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def fetch_street_data(ticker: str, last_price: float) -> dict:
    """Pull everything from Yahoo in one go. Each piece is optional - missing data is just skipped."""
    import yfinance as yf
    tk = yf.Ticker(ticker)
    d: dict = {"ticker": ticker}

    def safe(fn):
        for attempt in (1, 2):
            try:
                return fn()
            except Exception as e:
                limited = "too many requests" in str(e).lower() or "ratelimit" in type(e).__name__.lower()
                if limited and attempt == 1:
                    time.sleep(20)          # Yahoo asked us to slow down - wait once, then retry
                    continue
                d.setdefault("error", f"{type(e).__name__}: {str(e)[:160]}")
                return None

    info = safe(lambda: tk.info) or {}
    for k in INFO_KEYS:
        v = info.get(k)
        if isinstance(v, str):
            d[k] = v
        elif _num(v) is not None:
            d[k] = _num(v)

    # Analyst rating changes and price-target changes, last 30 days
    ud = safe(lambda: tk.upgrades_downgrades)
    if isinstance(ud, pd.DataFrame) and not ud.empty:
        ud = ud.sort_index(ascending=False)
        recent = ud[ud.index >= pd.Timestamp.today() - pd.Timedelta(days=30)]
        act = recent.get("Action", pd.Series(dtype=str)).astype(str).str.lower()
        d["upgrades_30d"] = int((act == "up").sum())
        d["downgrades_30d"] = int((act == "down").sum())
        pta = recent.get("priceTargetAction", pd.Series(dtype=str)).astype(str).str.lower()
        d["pt_raises_30d"] = int(pta.str.startswith("raise").sum())
        d["pt_cuts_30d"] = int(pta.str.startswith("lower").sum())
        acts = []
        for dt, r in ud.head(6).iterrows():
            acts.append({"date": f"{dt:%b %d}", "firm": str(r.get("Firm", "")), "to": str(r.get("ToGrade", "")),
                         "action": str(r.get("Action", "")), "pt": _num(r.get("currentPriceTarget")),
                         "prior_pt": _num(r.get("priorPriceTarget"))})
        d["recent_actions"] = acts

    # Earnings estimates: are analysts raising or cutting EPS forecasts? Did the company beat?
    et = safe(lambda: tk.eps_trend)
    if isinstance(et, pd.DataFrame) and not et.empty:
        for per in ("0y", "+1y"):
            if per in et.index:
                cur, ago = _num(et.loc[per].get("current")), _num(et.loc[per].get("90daysAgo"))
                if cur is not None and ago:
                    d[f"eps_{per}_chg90"] = (cur - ago) / abs(ago)
    er = safe(lambda: tk.eps_revisions)
    if isinstance(er, pd.DataFrame) and not er.empty:
        cols = {c.lower(): c for c in er.columns}
        upc, dnc = cols.get("uplast30days"), cols.get("downlast30days")
        if upc or dnc:
            d["eps_rev_up30"] = int(pd.to_numeric(er[upc], errors="coerce").fillna(0).sum()) if upc else 0
            d["eps_rev_down30"] = int(pd.to_numeric(er[dnc], errors="coerce").fillna(0).sum()) if dnc else 0
    eh = safe(lambda: tk.earnings_history)
    if isinstance(eh, pd.DataFrame) and not eh.empty and {"epsActual", "epsEstimate"} <= set(eh.columns):
        eh = eh.sort_index().tail(4)
        a_, e_ = pd.to_numeric(eh["epsActual"], errors="coerce"), pd.to_numeric(eh["epsEstimate"], errors="coerce")
        ok = a_.notna() & e_.notna() & (e_ != 0)
        if ok.any():
            surprise = (a_[ok] - e_[ok]) / e_[ok].abs()
            d["eps_quarters"] = int(ok.sum())
            d["eps_beats"] = int((surprise > 0).sum())
            d["eps_avg_surprise"] = float(surprise.mean())
    rv = safe(lambda: tk.revenue_estimate)
    if isinstance(rv, pd.DataFrame) and not rv.empty and "growth" in rv.columns:
        for per, key in (("0y", "rev_growth_this_y"), ("+1y", "rev_growth_next_y")):
            if per in rv.index and _num(rv.loc[per, "growth"]) is not None:
                d[key] = _num(rv.loc[per, "growth"])

    # Top institutions: did they add or cut last quarter? (13F filings - ~45 days old)
    ih = safe(lambda: tk.institutional_holders)
    if isinstance(ih, pd.DataFrame) and not ih.empty and "pctChange" in ih:
        ch = pd.to_numeric(ih["pctChange"], errors="coerce")
        w = pd.to_numeric(ih.get("pctHeld", pd.Series(1.0, index=ih.index)), errors="coerce").fillna(0)
        ok = ch.notna()
        if ok.any():
            d["inst_count"] = int(ok.sum())
            d["inst_added"] = int((ch > 0).sum())
            d["inst_cut"] = int((ch < 0).sum())
            ww = w[ok] if w[ok].sum() > 0 else pd.Series(1.0, index=ch[ok].index)
            d["inst_avg_change"] = float((ch[ok] * ww).sum() / ww.sum())
            if "Date Reported" in ih:
                d["inst_report_date"] = f"{pd.to_datetime(ih['Date Reported']).max():%b %d, %Y}"

    # Insider buying/selling, last 6 months
    ip = safe(lambda: tk.insider_purchases)
    if isinstance(ip, pd.DataFrame) and not ip.empty:
        label_col = ip.columns[0]
        for _, r in ip.iterrows():
            lab = str(r[label_col])
            if lab.startswith("Net Shares Purchased"):
                d["insider_net_shares"] = _num(r.get("Shares"))
            elif lab.startswith("% Net Shares Purchased"):
                d["insider_net_pct"] = _num(r.get("Shares"))
            elif lab == "Purchases":
                d["insider_buys"] = _num(r.get("Trans"))
            elif lab == "Sales":
                d["insider_sells"] = _num(r.get("Trans"))

    # Options: put/call volume and open interest for expiries in the next ~60 days
    exps = safe(lambda: tk.options) or ()
    today = pd.Timestamp.today().normalize()
    chosen = [e for e in exps if 0 <= (pd.Timestamp(e) - today).days <= 60][:2]
    cv = pv = coi = poi = 0.0
    for e in chosen:
        oc = safe(lambda: tk.option_chain(e))
        if oc is None:
            continue
        calls, puts = oc.calls, oc.puts
        cv += float(pd.to_numeric(calls.get("volume"), errors="coerce").fillna(0).sum())
        pv += float(pd.to_numeric(puts.get("volume"), errors="coerce").fillna(0).sum())
        coi += float(pd.to_numeric(calls.get("openInterest"), errors="coerce").fillna(0).sum())
        poi += float(pd.to_numeric(puts.get("openInterest"), errors="coerce").fillna(0).sum())
        if "atm_iv" not in d and not calls.empty and last_price:
            i = (calls["strike"] - last_price).abs().idxmin()
            iv = _num(calls.loc[i, "impliedVolatility"])
            if iv:
                d["atm_iv"] = iv
        time.sleep(0.3)
    if chosen:
        d.update({"opt_call_vol": cv, "opt_put_vol": pv, "opt_call_oi": coi, "opt_put_oi": poi})
    return d


def _band(x, cuts, vals):
    for c, v in zip(cuts, vals):
        if x < c:
            return v
    return vals[-1]


def street_score(d: dict, price: float, weights: dict) -> dict:
    """Turn the raw street data into a -100..+100 score plus plain-English notes."""
    parts, notes = {}, []
    if not d:
        return {"score": None, "parts": parts, "notes": notes}

    # Analysts: rating + price-target upside + recent revisions
    a, aw = [], []
    rm, n_an = d.get("recommendationMean"), d.get("numberOfAnalystOpinions")
    if rm:
        a.append(float(np.clip((2.4 - rm) / 0.9, -1, 1))); aw.append(0.3)
        word = _band(rm, [1.5, 2.5, 3.5, 4.5], ["Strong Buy", "Buy", "Hold", "Sell", "Strong Sell"])
        notes.append(f"Wall Street analysts: {int(n_an or 0)} cover it, average rating {rm:.1f} ({word}) "
                     f"on a 1 = Strong Buy to 5 = Sell scale. This is their view, one input to the bot's signal")
    tgt = d.get("targetMeanPrice")
    if tgt and price:
        up = tgt / price - 1
        parts["target_upside"] = up * 100
        a.append(float(np.clip(up / 0.25, -1, 1))); aw.append(0.4)
        lo, hi = d.get("targetLowPrice"), d.get("targetHighPrice")
        rng = f" (range {lo:.0f} to {hi:.0f})" if lo and hi else ""
        notes.append(f"Average price target {tgt:.2f}{rng} = {up*100:+.0f}% from here")
    if any(k in d for k in ("upgrades_30d", "pt_raises_30d")):
        pos = d.get("upgrades_30d", 0) + d.get("pt_raises_30d", 0)
        neg = d.get("downgrades_30d", 0) + d.get("pt_cuts_30d", 0)
        if pos or neg:
            a.append(float(np.clip((pos - neg) / 4, -1, 1))); aw.append(0.3)
        notes.append(f"Last 30 days: {d.get('upgrades_30d', 0)} upgrades, {d.get('downgrades_30d', 0)} downgrades, "
                     f"{d.get('pt_raises_30d', 0)} target raises, {d.get('pt_cuts_30d', 0)} target cuts")
    if a:
        parts["analysts"] = float(np.average(a, weights=aw))

    # Earnings: estimate revisions (strongest), revision breadth, beat/miss history
    e, ew = [], []
    chgs = [d[k] for k in ("eps_0y_chg90", "eps_+1y_chg90") if d.get(k) is not None]
    if chgs:
        e.append(float(np.clip(np.mean(chgs) / 0.10, -1, 1))); ew.append(0.5)
    up30, dn30 = d.get("eps_rev_up30"), d.get("eps_rev_down30")
    if up30 is not None and (up30 + (dn30 or 0)) > 0:
        e.append((up30 - (dn30 or 0)) / (up30 + (dn30 or 0))); ew.append(0.25)
    if d.get("eps_quarters"):
        beat_rate = d["eps_beats"] / d["eps_quarters"]
        e.append(0.5 * (2 * beat_rate - 1) + 0.5 * float(np.clip(d["eps_avg_surprise"] / 0.10, -1, 1))); ew.append(0.25)
    if e:
        parts["earnings"] = float(np.average(e, weights=ew))
    bits = []
    if d.get("eps_0y_chg90") is not None:
        bits.append(f"this year {d['eps_0y_chg90']*100:+.1f}%")
    if d.get("eps_+1y_chg90") is not None:
        bits.append(f"next year {d['eps_+1y_chg90']*100:+.1f}%")
    if bits or up30 is not None:
        msg = "Earnings estimates over 90 days: " + (", ".join(bits) if bits else "n/a")
        if up30 is not None:
            msg += f" ({up30} raised, {dn30 or 0} cut in the last 30 days)"
        notes.append(msg)
    if d.get("eps_quarters"):
        notes.append(f"Beat earnings estimates in {d['eps_beats']} of the last {d['eps_quarters']} quarters "
                     f"(average surprise {d['eps_avg_surprise']*100:+.1f}%)")
    if d.get("rev_growth_next_y") is not None:
        rg = f"Analysts expect revenue growth of {d['rev_growth_next_y']*100:+.0f}% next year"
        if d.get("rev_growth_this_y") is not None:
            rg += f" ({d['rev_growth_this_y']*100:+.0f}% this year)"
        notes.append(rg)

    # Valuation: PEG if available, else forward P/E bands; bonus if earnings expected to grow
    peg = d.get("pegRatio") or d.get("trailingPegRatio")
    fpe, tpe = d.get("forwardPE"), d.get("trailingPE")
    v = None
    if peg and peg > 0:
        v = _band(peg, [1, 1.5, 2.5, 3.5], [1.0, 0.5, 0.0, -0.5, -1.0])
    elif fpe:
        v = -0.5 if fpe <= 0 else _band(fpe, [20, 35, 50, 80], [0.6, 0.2, -0.2, -0.5, -0.8])
    if v is not None:
        if fpe and tpe and 0 < fpe < tpe:
            v += 0.25
        parts["valuation"] = float(np.clip(v, -1, 1))
    val_bits = []
    if tpe:
        val_bits.append(f"trailing P/E {tpe:.0f}")
    if fpe:
        val_bits.append(f"forward P/E {fpe:.0f}")
    if peg:
        val_bits.append(f"PEG {peg:.1f}")
    if val_bits:
        msg = "Valuation: " + ", ".join(val_bits)
        if fpe and tpe and 0 < fpe < tpe:
            msg += " (earnings expected to grow)"
        notes.append(msg)

    # Institutions (+ a little insider signal)
    if "inst_avg_change" in d:
        ic = d["inst_avg_change"]
        breadth = (d["inst_added"] - d["inst_cut"]) / max(d["inst_count"], 1)
        inst = 0.5 * float(np.clip(ic / 0.05, -1, 1)) + 0.5 * breadth
        when = f", filings as of {d['inst_report_date']}" if d.get("inst_report_date") else ""
        notes.append(f"Top institutions: {d['inst_added']} of {d['inst_count']} added shares, {d['inst_cut']} cut "
                     f"(weighted avg change {ic*100:+.1f}%{when})")
        np_ = d.get("insider_net_pct")
        if np_ is not None:
            inst += 0.3 if np_ > 0 else (-0.2 if np_ < -0.10 else 0)
        parts["institutions"] = float(np.clip(inst, -1, 1))
    if d.get("insider_net_shares") is not None:
        ns = d["insider_net_shares"]
        notes.append(f"Insiders (6 months): {int(d.get('insider_buys') or 0)} buys, {int(d.get('insider_sells') or 0)} sells, "
                     f"net {'bought' if ns > 0 else 'sold'} {abs(ns):,.0f} shares")
    if d.get("heldPercentInstitutions"):
        notes.append(f"Institutions own {d['heldPercentInstitutions']*100:.0f}% of shares")

    # Options positioning
    cv, pv = d.get("opt_call_vol", 0), d.get("opt_put_vol", 0)
    if cv and cv + pv >= 200:
        pcr = pv / cv
        parts["options"] = _band(pcr, [0.5, 0.8, 1.1, 1.5], [0.8, 0.4, 0.0, -0.4, -0.8])
        oi = d.get("opt_call_oi", 0) + d.get("opt_put_oi", 0)
        activity = (cv + pv) / oi if oi else 0
        msg = f"Options: put/call volume {pcr:.2f} ({'more calls - bullish bets' if pcr < 0.8 else 'more puts - hedging/bearish bets' if pcr > 1.1 else 'balanced'})"
        if d.get("atm_iv"):
            msg += f", implied volatility {d['atm_iv']*100:.0f}%"
        notes.append(msg)
        if activity >= 0.5:
            notes.append(f"Heavy options activity: today's volume is {activity*100:.0f}% of open interest")
    if (d.get("shortPercentOfFloat") or 0) >= 0.10:
        notes.append(f"Short interest {d['shortPercentOfFloat']*100:.0f}% of float - high, can mean sharp swings both ways")

    keys = [k for k in ("earnings", "analysts", "valuation", "institutions", "options") if k in parts]
    if not keys:
        return {"score": None, "parts": parts, "notes": notes}
    w = np.array([weights.get(k, 0) for k in keys])
    s = np.array([parts[k] for k in keys])
    score = float((w * s).sum() / w.sum() * 100) if w.sum() else None
    return {"score": score, "parts": parts, "notes": notes}


def _has_street_data(d: dict) -> bool:
    return bool(d) and any(k not in ("ticker", "quoteType", "error") for k in d)


def prune_cache(keep_days: int = 7, keep_weeks: int = 4) -> None:
    """Delete old cache files by the date in their name (file times aren't kept on GitHub)."""
    cache = REPORTS / "cache"
    if not cache.exists():
        return
    today = datetime.now().date()
    for f in cache.glob("street_*.json"):
        try:
            if (today - datetime.strptime(f.stem[7:], "%Y-%m-%d").date()).days > keep_days:
                f.unlink()
        except Exception:
            pass
    for f in cache.glob("universe_*.json"):
        try:
            y, w = f.stem[9:].split("-W")
            monday = datetime.fromisocalendar(int(y), int(w), 1).date()
            if (today - monday).days > keep_weeks * 7:
                f.unlink()
        except Exception:
            pass


def load_street_cache(path: Path) -> dict:
    """Today's analyst/options pull, minus any ticker whose pull failed (those get retried)."""
    try:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        return {k: v for k, v in data.items() if _has_street_data(v)}
    except Exception:
        return {}


# --------------------------------------------------------------------------------------
# The stock list: top N AI companies by size, picked automatically
# --------------------------------------------------------------------------------------

def fetch_profile(ticker: str) -> dict:
    """Company size (market value) and name, for ranking. Cached for the week."""
    import yfinance as yf
    out: dict = {}
    try:
        info = yf.Ticker(ticker).info or {}
        cap, name = _num(info.get("marketCap")), info.get("shortName") or info.get("longName")
        if cap:
            out["cap"] = cap
        if name:
            out["name"] = str(name)
        if info.get("quoteType"):
            out["type"] = str(info["quoteType"])
        if info.get("exchange"):
            out["exchange"] = str(info["exchange"])
    except Exception as e:
        out["error"] = f"{type(e).__name__}: {str(e)[:120]}"
    if "cap" not in out:
        try:
            cap = _num(yf.Ticker(ticker).fast_info["marketCap"])
            if cap:
                out["cap"] = cap
        except Exception:
            pass
    return out


# Yahoo exchange codes -> TradingView exchange names
TV_EXCHANGE = {"NMS": "NASDAQ", "NGM": "NASDAQ", "NCM": "NASDAQ", "NAS": "NASDAQ", "NASDAQ": "NASDAQ",
               "NYQ": "NYSE", "NYS": "NYSE", "NYSE": "NYSE",
               "ASE": "AMEX", "AMEX": "AMEX", "PCX": "AMEX", "NYSEARCA": "AMEX",
               "BTS": "CBOE", "BATS": "CBOE", "CBOE": "CBOE"}


def tv_symbol(ticker: str, profile: dict | None) -> str:
    ex = TV_EXCHANGE.get(str((profile or {}).get("exchange", "")).upper())
    return f"{ex}:{ticker}" if ex else ""


def build_universe(cfg: dict, refresh: bool = False) -> tuple[list[str], dict, set]:
    """Returns (tickers, {ticker: profile}, tickers on your own list)."""
    u = cfg.get("universe") or {}
    always = list(dict.fromkeys(t.upper().strip() for t in (u.get("always_include") or cfg.get("watchlist") or [])))
    n = int(u.get("auto_top") or 0)
    pool = list(dict.fromkeys(t.upper().strip() for t in (u.get("pool") or [])))
    if n <= 0 or not pool:
        return always, {}, set(always)

    year, week, _ = datetime.now().isocalendar()
    path = REPORTS / "cache" / f"universe_{year}-W{week:02d}.json"
    data = {}
    if path.exists() and not refresh:
        try:
            data = {k: v for k, v in json.loads(path.read_text(encoding="utf-8")).items() if v.get("cap") or v.get("name")}
        except Exception:
            data = {}
    everyone = list(dict.fromkeys(pool + always))
    todo = [t for t in everyone if t not in data or (t in pool and not data[t].get("cap")) or not data[t].get("exchange")]
    if todo:
        print(f"Ranking {len(pool)} AI companies by size ({len(todo)} to look up - this happens once a week) ...")
        for t in todo:
            data[t] = fetch_profile(t)
            time.sleep(0.2)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({k: v for k, v in data.items() if v.get("cap") or v.get("name")}, indent=1), encoding="utf-8")

    sized = [t for t in pool if data.get(t, {}).get("cap")]
    if len(sized) >= 0.6 * min(n, len(pool)):
        top = sorted(sized, key=lambda t: -data[t]["cap"])[:n]
    else:
        print("  ! company sizes unavailable from Yahoo right now - ranking by trading volume instead")
        dollar_vol = {}
        for t in pool:
            df = fetch_history(t, "3mo")
            if not df.empty:
                dollar_vol[t] = float((df["Close"] * df["Volume"]).tail(60).mean())
        top = sorted(dollar_vol, key=lambda t: -dollar_vol[t])[:n]
    extra = [t for t in always if t not in top]
    print(f"List: top {len(top)} AI companies + {len(extra)} more from your own list")
    return top + extra, data, set(always)


# --------------------------------------------------------------------------------------
# Technical indicators and score
# --------------------------------------------------------------------------------------

def sma(s, n):
    return s.rolling(n, min_periods=n).mean()


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def rsi(close, n=14):
    d = close.diff()
    up = d.clip(lower=0).ewm(alpha=1 / n, adjust=False).mean()
    dn = (-d.clip(upper=0)).ewm(alpha=1 / n, adjust=False).mean()
    rs = up / dn.replace(0, np.nan)
    return (100 - 100 / (1 + rs)).fillna(100)


def atr(df, n=14):
    tr = pd.concat([df["High"] - df["Low"],
                    (df["High"] - df["Close"].shift()).abs(),
                    (df["Low"] - df["Close"].shift()).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1 / n, adjust=False).mean()


def technical_frame(df: pd.DataFrame, bench_close: pd.Series | None, weights: dict) -> pd.DataFrame:
    """Every row gets a technical score -100..+100 (used both live and in the backtest)."""
    c = df["Close"]
    f = pd.DataFrame(index=df.index)
    f["close"] = c
    f["sma50"] = sma(c, 50)
    f["sma200"] = sma(c, 200)
    macd = ema(c, 12) - ema(c, 26)
    hist = macd - ema(macd, 9)
    f["macd_hist"] = hist
    f["rsi"] = rsi(c)
    f["atr"] = atr(df)
    f["ret20"] = c.pct_change(20)
    f["high_22"] = c.rolling(22, min_periods=1).max()

    def sign_vs(a, b):
        out = pd.Series(np.where(a > b, 1.0, -1.0), index=a.index)
        return out.where(b.notna())

    trend = pd.concat([sign_vs(c, f["sma50"]), sign_vs(c, f["sma200"]),
                       sign_vs(f["sma50"], f["sma200"])], axis=1).mean(axis=1, skipna=True)
    momentum = 0.5 * np.sign(hist) + 0.5 * np.sign(hist - hist.shift(3))
    roc20 = (f["ret20"] / 0.20).clip(-1, 1)
    r = f["rsi"]
    rsi_comp = pd.Series(np.select([r < 25, r < 35, r < 65, r < 75, r < 85],
                                   [1.0, 0.5, 0.0, -0.3, -0.7], default=-1.0), index=c.index)
    if bench_close is not None and not bench_close.empty:
        b = bench_close.reindex(c.index).ffill()
        f["rel63"] = c.pct_change(63) - b.pct_change(63)
        rel = (f["rel63"] / 0.30).clip(-1, 1)
    else:
        f["rel63"] = np.nan
        rel = pd.Series(np.nan, index=c.index)

    # Volume: is more volume trading on up days (buying) or down days (selling)?
    chg = c.diff()
    up_v = df["Volume"].where(chg > 0, 0).rolling(20, min_periods=10).sum()
    dn_v = df["Volume"].where(chg < 0, 0).rolling(20, min_periods=10).sum()
    f["updown_vol"] = up_v / dn_v.replace(0, np.nan)
    f["vol_vs_avg"] = df["Volume"].rolling(5).mean() / df["Volume"].rolling(50, min_periods=20).mean()
    vol_comp = (np.log(f["updown_vol"]) / np.log(2)).clip(-1, 1)      # 2x up-volume = +1

    comps = pd.DataFrame({"trend": trend, "momentum": momentum, "roc20": roc20,
                          "relative_strength": rel, "rsi": rsi_comp, "volume": vol_comp})
    for k in comps:
        f["c_" + k] = comps[k]
    w = pd.Series({k: weights.get(k, 0) for k in comps.columns})
    avail = comps.notna()
    num = (comps.fillna(0) * w).sum(axis=1)
    den = (avail * w).sum(axis=1).replace(0, np.nan)
    f["tech"] = (num / den * 100).clip(-100, 100)
    return f


def tech_reasons(row: pd.Series) -> list[str]:
    out = []
    c, s50, s200 = row["close"], row["sma50"], row["sma200"]
    if pd.notna(s50) and pd.notna(s200):
        if c > s50 and c > s200:
            out.append("Uptrend: above 50-day and 200-day averages")
        elif c < s50 and c < s200:
            out.append("Downtrend: below 50-day and 200-day averages")
        elif c > s200:
            out.append("Pullback inside a long-term uptrend (below 50-day, above 200-day)")
        else:
            out.append("Bouncing above 50-day but still under 200-day average")
    elif pd.notna(s50):
        out.append(("Above" if c > s50 else "Below") + " 50-day average (not enough history for 200-day)")
    out.append("MACD momentum " + ("rising" if row["c_momentum"] > 0 else "falling" if row["c_momentum"] < 0 else "mixed"))
    r = row["rsi"]
    if r >= 75:
        out.append(f"RSI {r:.0f}: overbought")
    elif r <= 30:
        out.append(f"RSI {r:.0f}: oversold")
    else:
        out.append(f"RSI {r:.0f}: neutral")
    if pd.notna(row["ret20"]):
        out.append(f"{row['ret20']*100:+.1f}% over last 20 trading days")
    if pd.notna(row.get("rel63")):
        out.append(f"{row['rel63']*100:+.1f}% vs SMH over 3 months")
    uv = row.get("updown_vol")
    if pd.notna(uv):
        side = "buying" if uv >= 1.15 else "selling" if uv <= 0.87 else "balanced"
        out.append(f"Volume: up-day volume is {uv:.1f}x down-day volume over 20 days ({side} pressure)")
    va = row.get("vol_vs_avg")
    if pd.notna(va) and va >= 1.5:
        out.append(f"Trading volume running {va:.1f}x its normal level this week")
    return out


# --------------------------------------------------------------------------------------
# Signal decision
# --------------------------------------------------------------------------------------

BUYS = ("STRONG BUY", "BUY")


def base_signal(score: float, th: dict) -> str:
    if score >= th["strong_buy"]:
        return "STRONG BUY"
    if score >= th["buy"]:
        return "BUY"
    if score <= th["strong_sell"]:
        return "STRONG SELL"
    if score <= th["sell"]:
        return "SELL"
    return "HOLD"


def apply_risk_rules(sig: str, ctx: dict, cfg: dict) -> tuple[str, list[str]]:
    risk, notes = cfg["risk"], []
    row = ctx["row"]
    lev = ctx.get("lev")

    # 1. Trailing stop: close under (22-day high - k * ATR)
    #    Trend already broken -> SELL. Trend still up -> just a dip: no new buys, watch it.
    if row["close"] < ctx["stop"] and sig not in ("SELL", "STRONG SELL"):
        trend_broken = row["tech"] <= 0 or (pd.notna(row["sma50"]) and row["close"] < row["sma50"])
        if trend_broken:
            notes.append(f"Closed below trailing stop {ctx['stop']:.2f} and trend is weak - protect gains / limit loss")
            sig = "SELL"
        else:
            notes.append(f"Dipped below trailing stop {ctx['stop']:.2f} but the bigger trend is still up - watch closely")
            if sig in BUYS:
                sig = "HOLD"

    # 2. Leveraged ETF guard: only hold them when the underlying is trending up
    if lev:
        u = ctx.get("underlying_row")
        if u is not None:
            if pd.notna(u["sma200"]) and u["close"] < u["sma200"]:
                if sig not in ("SELL", "STRONG SELL"):
                    notes.append(f"{lev['underlying']} is below its 200-day average - "
                                 f"{lev['leverage']}x ETFs decay in downtrends")
                    sig = "SELL"
            elif pd.notna(u["sma50"]) and u["close"] < u["sma50"] and sig in BUYS:
                notes.append(f"{lev['underlying']} below its 50-day average - no new leveraged buys")
                sig = "HOLD"

    # 3. Whole-market switch
    reg = ctx.get("regime", "RISK-ON")
    if reg == "RISK-OFF":
        if sig == "STRONG BUY":
            notes.append("Market is RISK-OFF - toned down from STRONG BUY")
            sig = "BUY"
        if sig in BUYS and not lev:
            notes.append("Market is RISK-OFF - buy at half size")
        if lev and sig in BUYS:
            notes.append("Market is RISK-OFF - no new leveraged buys")
            sig = "HOLD"
        if lev and sig not in ("SELL", "STRONG SELL") and ctx.get("held"):
            notes.append("Market is RISK-OFF - leveraged ETFs get hit hardest in selloffs")
            sig = "SELL"
    elif reg == "CAUTION":
        if sig == "STRONG BUY":
            notes.append("Market on CAUTION - toned down from STRONG BUY")
            sig = "BUY"
        if lev and sig in BUYS:
            notes.append("Market on CAUTION - no new leveraged buys")
            sig = "HOLD"

    # 4. Too hot to buy / take some profit
    ext = (row["close"] / row["sma50"] - 1) * 100 if pd.notna(row["sma50"]) else 0
    ext_limit = risk["trim_extension_pct"] * (lev["leverage"] if lev else 1)
    if row["rsi"] >= risk["trim_rsi"] and ext >= ext_limit and sig not in ("SELL", "STRONG SELL"):
        notes.append(f"Stretched {ext:.0f}% above 50-day avg with RSI {row['rsi']:.0f} - consider trimming some")
        sig = "TRIM"
    elif row["rsi"] >= risk["no_new_buy_rsi"] and sig in BUYS:
        notes.append(f"RSI {row['rsi']:.0f} - wait for a pullback before adding")
        sig = "HOLD"

    # 5. Earnings coming up (this stock, and the big AI names that move the whole group)
    ed = ctx.get("earnings")
    if ed is not None:
        days = (ed - pd.Timestamp.today().normalize()).days
        if 0 <= days <= risk["earnings_warning_days"]:
            notes.append(f"Earnings in {days} day(s) ({ed:%b %d}) - expect a big move; size small")
    if sig in BUYS and ctx.get("leader_events"):
        notes.append("A big AI company (" + ", ".join(e.split(" (")[0] for e in ctx["leader_events"]) +
                     ") reports earnings this week - consider buying in two halves, before and after")

    return sig, notes


# --------------------------------------------------------------------------------------
# Main run
# --------------------------------------------------------------------------------------

LEVELS = {"RISK-ON": 0, "CAUTION": 1, "RISK-OFF": 2}


def compute_regime(idx_f, vix_df, tnx_df, rc: dict) -> dict:
    """Whole-market mood from the Nasdaq-100 trend, the VIX fear index and the 10-year yield."""
    label, reasons, comps, drivers = "RISK-ON", [], [], []

    def raise_to(new, why):
        nonlocal label
        drivers.append((LEVELS[new], why))
        if LEVELS[new] > LEVELS[label]:
            label = new

    name = rc.get("index", "QQQ")
    if idx_f is not None and len(idx_f):
        r = idx_f.iloc[-1]
        comps.append(float(r["tech"]) / 100)
        if pd.notna(r["sma200"]) and r["close"] < r["sma200"]:
            raise_to("RISK-OFF", f"{name} (Nasdaq-100) below its 200-day average")
            reasons.append(f"{name} (Nasdaq-100) is below its 200-day average")
        elif pd.notna(r["sma50"]) and r["close"] < r["sma50"]:
            raise_to("CAUTION", f"{name} (Nasdaq-100) below its 50-day average")
            reasons.append(f"{name} (Nasdaq-100) is below its 50-day average")
        else:
            reasons.append(f"{name} (Nasdaq-100) is above its 50-day and 200-day averages")
    if vix_df is not None and not vix_df.empty:
        v = float(vix_df["Close"].iloc[-1])
        v5 = float(vix_df["Close"].iloc[-6]) if len(vix_df) > 5 else v
        jump = (v / v5 - 1) * 100 if v5 else 0.0
        comps.append(_band(v, [15, 20, 25, 30], [1.0, 0.5, 0.0, -0.5, -1.0]))
        if v >= rc["vix_risk_off"]:
            raise_to("RISK-OFF", f"VIX at {v:.0f} (high fear)")
            tag = " - high fear"
        elif v >= rc["vix_caution"] or jump >= rc["vix_jump_pct"]:
            raise_to("CAUTION", f"VIX at {v:.0f}, {jump:+.0f}% in 5 days (fear rising)")
            tag = " - fear rising"
        else:
            tag = " - calm" if v < 18 else ""
        reasons.append(f"VIX fear index {v:.1f} ({jump:+.0f}% in 5 days){tag}")
    if tnx_df is not None and len(tnx_df) > 21:
        y = tnx_df["Close"].copy()
        if y.median() > 20:            # some feeds quote 42.5 for 4.25%
            y = y / 10
        now, chg = float(y.iloc[-1]), float(y.iloc[-1] - y.iloc[-21])
        comps.append(_band(chg, [-0.20, 0.0, 0.20, 0.35], [0.5, 0.2, 0.0, -0.5, -1.0]))
        if chg >= rc["yield_jump_pts"]:
            raise_to("CAUTION", f"10-year yield up {chg:.2f} pts in a month")
            reasons.append(f"10-year yield {now:.2f}%, up {chg:.2f} pts in a month - pressure on growth stocks")
        else:
            reasons.append(f"10-year yield {now:.2f}% ({chg:+.2f} pts in a month)")
    score = float(np.mean(comps) * 100) if comps else 0.0
    why = [w for lvl, w in sorted(drivers, key=lambda x: -x[0])] or ["Nasdaq trend up, VIX and yields calm"]
    return {"label": label, "reasons": reasons, "score": score, "why": why}


def trend_word(row) -> str:
    c, s50, s200 = row["close"], row["sma50"], row["sma200"]
    if pd.notna(s50) and pd.notna(s200):
        if c > s50 and c > s200:
            return "uptrend"
        if c < s50 and c < s200:
            return "downtrend"
        return "pullback" if c > s200 else "weak bounce"
    return "up" if pd.notna(s50) and c > s50 else "down"


def sizing_advice(r: dict, value: float, cfg: dict) -> tuple[str, str]:
    """Short label for the table + a full sentence for the card."""
    sz, risk = cfg["sizing"], cfg["risk"]
    close, stop, atr_ = r["close"], r["stop"], r["atr"]
    pos = r["position"] or {}
    held = pos.get("shares", 0) or 0
    cur_pct = pos.get("weight", 0) or 0
    max_pct = min(risk["max_position_pct"], risk["max_leveraged_pct"]) if r["leveraged"] else risk["max_position_pct"]
    risk_ps = close - stop if close - stop > 0.5 * atr_ else 1.5 * atr_     # $ lost per share if the exit is hit
    risk_pct = sz["risk_per_trade_pct"] * (sz["leveraged_risk_factor"] if r["leveraged"] else 1)
    risk_pct *= {"RISK-OFF": 0.5, "CAUTION": 0.75}.get(r.get("regime", "RISK-ON"), 1.0)   # smaller buys in weak markets
    full_pct = min(risk_pct / (risk_ps / close), max_pct) if risk_ps > 0 else max_pct   # e.g. 1% risk / 10% to exit = 10% position
    sig = r["signal"]

    if sig in BUYS:
        add = full_pct - cur_pct
        exit_at = close - risk_ps
        if add < 0.5:
            return "At full size", f"Already about {cur_pct:.1f}% of the portfolio, which is its full size - no need to add"
        if value:
            n = int(add / 100 * value / close)
            if n < 1:
                return "", ""
            return (f"Buy ~{n}", f"Size: buy about {n} shares (~${n * close:,.0f}), taking it to about {cur_pct + add:.1f}% "
                                 f"of the portfolio. Exit if it closes below {exit_at:.2f} - that would cost about "
                                 f"{risk_pct:.1f}% of the portfolio.")
        return (f"~{add:.0f}% of portfolio", f"Size: put up to {add:.1f}% of your portfolio in it. Exit if it closes below {exit_at:.2f} "
                                   f"(risk about {risk_pct:.1f}% of the portfolio).")
    if sig == "TRIM":
        if held:
            n = max(1, int(round(held * sz["trim_fraction"])))
            return f"Sell ~{n}", f"Take some profit: sell about {n} shares ({sz['trim_fraction'] * 100:.0f}% of the position)"
        return "Trim ~25%", "Take some profit: sell about a quarter of the position"
    if sig in ("SELL", "STRONG SELL"):
        if held:
            if sig == "STRONG SELL":
                return f"Sell {held:g}", f"Exit: sell all {held:g} shares"
            half = max(1, int(round(held / 2)))
            return f"Sell {half}-{held:g}", f"Sell half ({half} shares) or all {held:g} shares"
        if value:   # holdings.csv is filled in and this one isn't held
            return "Avoid", "Not held - don't buy for now"
        return "Reduce", "Reduce or exit the position; don't add"
    if cur_pct > max_pct and value:
        n = int((cur_pct - max_pct) / 100 * value / close)
        if n >= 1:
            return f"Sell ~{n}", (f"Hold, but it's {cur_pct:.0f}% of the portfolio (limit {max_pct:.0f}%) - "
                                  f"selling about {n} shares brings it back to the limit")
    return "", ""


def run_signals(cfg: dict, holdings: dict, use_news: bool, use_finbert: bool,
                use_street: bool = True, refresh: bool = False) -> tuple[list[dict], dict]:
    tickers, profiles, mine = build_universe(cfg, refresh)
    print(f"Analyzing {len(tickers)} stocks. The first run of the day takes 10-15 minutes.")
    bench = cfg["benchmark"]
    rc = cfg["regime"]
    lev_map = {k.upper(): v for k, v in cfg.get("leveraged", {}).items()}
    leaders = {k.upper(): v for k, v in cfg.get("leaders", {}).items()}
    extra = {bench, rc["index"]} | {v["underlying"].upper() for v in lev_map.values()} | set(leaders)

    print(f"Downloading prices for {len(tickers)} tickers + {', '.join(sorted(extra))} ...")
    prices = {t: fetch_history(t, "2y") for t in list(dict.fromkeys(tickers + sorted(extra)))}
    vix_df = fetch_history(rc["vix"], "6mo")
    tnx_df = fetch_history(rc["yield"], "6mo")
    bench_df = prices.get(bench, pd.DataFrame())
    bench_close = bench_df["Close"] if not bench_df.empty else None

    frames = {}
    for t, df in prices.items():
        if df.empty or len(df) < 20:
            continue
        frames[t] = technical_frame(df, None if t == bench else bench_close, cfg["technical_weights"])

    scorer = SentimentScorer(use_finbert) if use_news else None
    ncfg = cfg["news"]
    today = pd.Timestamp.today().normalize()

    # ---- Market: regime + semis + AI leaders + sector news
    regime = compute_regime(frames.get(rc["index"]), vix_df, tnx_df, rc)
    market = {"tech": 0.0, "news": 0.0, "count": 0, "items": [], "regime": regime,
              "leaders": [], "leader_events": []}
    if bench in frames:
        market["tech"] = float(frames[bench]["tech"].iloc[-1])
        market["bench_row"] = frames[bench].iloc[-1]
        market["asof"] = frames[bench].index[-1]
    lscores = []
    for lt, lname in leaders.items():
        if lt in frames:
            lr = frames[lt].iloc[-1]
            lscores.append(float(lr["tech"]))
            market["leaders"].append({"ticker": lt, "name": lname, "trend": trend_word(lr),
                                      "ret20": float(lr["ret20"]) * 100 if pd.notna(lr["ret20"]) else None,
                                      "score": float(lr["tech"])})
        ed = fetch_earnings_date(lt)
        if ed is not None and 0 <= (ed - today).days <= cfg["risk"]["leader_earnings_warning_days"]:
            market["leader_events"].append(f"{lname} ({lt}) reports earnings {ed:%b %d} - "
                                           f"in {(ed - today).days} day(s). Big day for the whole AI group")
    market["leaders_score"] = float(np.mean(lscores)) if lscores else None
    if scorer:
        sector_items = []
        for q in ncfg["sector_queries"]:
            sector_items += fetch_news(None, q, ncfg["lookback_days"], ncfg["max_headlines"])
        seen, uniq = set(), []
        for it in sector_items:
            k = _norm_title(it["title"])
            if k not in seen:
                seen.add(k)
                uniq.append(it)
        ns = news_score(uniq, scorer, ncfg["half_life_days"])
        market.update({"news": ns["score"], "count": ns["count"], "items": ns["items"]})
    mw = cfg["market_weights"]
    mparts = [(mw["regime"], regime["score"])]
    if bench in frames:
        mparts.append((mw["semis"], market["tech"]))
    if market["leaders_score"] is not None:
        mparts.append((mw["leaders"], market["leaders_score"]))
    if scorer and market["count"]:
        mparts.append((mw["sector_news"], market["news"]))
    market["score"] = sum(w * v for w, v in mparts) / sum(w for w, _ in mparts)

    # In CAUTION it takes a higher score to get a BUY
    th = dict(cfg["thresholds"])
    if regime["label"] == "CAUTION":
        th["buy"] += rc["caution_buy_threshold_add"]
        th["strong_buy"] += rc["caution_buy_threshold_add"]

    # Street data cache (analysts/holders change slowly - reuse today's pull on reruns)
    cache_path = REPORTS / "cache" / f"street_{datetime.now():%Y-%m-%d}.json"
    street_cache = {} if refresh else load_street_cache(cache_path)

    W = cfg["weights"]
    results = []
    for t in tickers:
        if t not in frames:
            print(f"  ! skipping {t}: no price data")
            continue
        f = frames[t]
        row = f.iloc[-1]
        prev_close = f["close"].iloc[-2] if len(f) > 1 else row["close"]
        lev = lev_map.get(t)
        stop = row["high_22"] - cfg["risk"]["atr_stop_multiple"] * row["atr"]

        news = {"score": 0.0, "count": 0, "items": []}
        if scorer:
            query = cfg["news_queries"].get(t) or (profiles.get(t) or {}).get("name") or f"{t} stock"
            news_ticker = lev["underlying"] if lev else t
            print(f"  news: {t} ({query})")
            items = fetch_news(news_ticker, query, ncfg["lookback_days"], ncfg["max_headlines"])
            news = news_score(items, scorer, ncfg["half_life_days"])

        street = {"score": None, "parts": {}, "notes": []}
        st_t = lev["underlying"].upper() if lev else t
        if use_street:
            st_price = float(frames[st_t]["close"].iloc[-1]) if st_t in frames else float(row["close"])
            if st_t not in street_cache:
                print(f"  analysts/earnings/options/holders: {st_t}")
                try:
                    street_cache[st_t] = fetch_street_data(st_t, st_price)
                except Exception as e:
                    street_cache[st_t] = {"error": str(e)[:200]}
                time.sleep(0.5)
                if not _has_street_data(street_cache[st_t]):
                    err = street_cache[st_t].get("error") or "Yahoo returned nothing"
                    print(f"  ! no analyst data for {st_t}: {err}")
            street = street_score(street_cache[st_t], st_price, cfg["street_weights"])
            if lev and street["notes"]:
                street["notes"].insert(0, f"(Figures below are for {st_t}, the stock this {lev['leverage']}x ETF tracks)")
        sdata = (street_cache.get(st_t) or {}) if use_street else {}

        # Blend: any part with no data has its weight shared out to the others
        parts = [(W["technical"], row["tech"]), (W["market"], market["score"])]
        if news["count"]:
            parts.append((W["news"], news["score"]))
        if street["score"] is not None:
            parts.append((W.get("street", 0), street["score"]))
        composite = sum(w * v for w, v in parts) / sum(w for w, _ in parts)

        sig = base_signal(composite, th)
        ctx = {"row": row, "stop": stop, "lev": lev, "regime": regime["label"],
               "held": bool(holdings.get(t, {}).get("shares")) or not any(h.get("shares") for h in holdings.values()),
               "leader_events": market["leader_events"],
               "underlying_row": frames[st_t].iloc[-1] if lev and st_t in frames else None,
               "earnings": None if lev or (profiles.get(t) or {}).get("type") == "ETF" or t in ("DRAM",)
               else fetch_earnings_date(t)}
        final, notes = apply_risk_rules(sig, ctx, cfg)
        up = street["parts"].get("target_upside")
        if up is not None and up < -5 and final in BUYS and not lev:
            notes.append(f"Price is already {abs(up):.0f}% above the average analyst target")

        h = holdings.get(t)
        pos = {}
        if h and h["shares"]:
            mv = h["shares"] * row["close"]
            pos = {"shares": h["shares"], "avg_cost": h["avg_cost"], "value": mv,
                   "pl_pct": (row["close"] / h["avg_cost"] - 1) * 100 if h["avg_cost"] == h["avg_cost"] and h["avg_cost"] else None}

        results.append({
            "ticker": t, "close": float(row["close"]), "chg_1d": float((row["close"] / prev_close - 1) * 100),
            "signal": final, "raw_signal": sig, "composite": float(composite),
            "tech": float(row["tech"]), "news": float(news["score"]), "news_count": news["count"],
            "market": float(market["score"]), "rsi": float(row["rsi"]), "stop": float(stop), "atr": float(row["atr"]),
            "leveraged": bool(lev), "lev_x": lev["leverage"] if lev else None, "reasons": tech_reasons(row), "risk_notes": notes,
            "headlines": sorted(news["items"], key=lambda x: x["time"], reverse=True)[:8],
            "earnings": ctx["earnings"], "position": pos,
            "street": street["score"], "street_notes": street["notes"], "target_upside": up,
            "fwd_pe": sdata.get("forwardPE"), "eps_rev": sdata.get("eps_+1y_chg90", sdata.get("eps_0y_chg90")),
            "recent_actions": sdata.get("recent_actions", []), "regime": regime["label"],
            "spark": [round(float(x), 2) for x in f["close"].tail(63)],
            "volume": float(prices[t]["Volume"].iloc[-1]) if t in prices and not prices[t].empty else 0.0,
            "street_error": None if street["score"] is not None else sdata.get("error"),
            "mine": t in mine, "name": (profiles.get(t) or {}).get("name", ""),
            "tv_symbol": tv_symbol(t, profiles.get(t)),
        })

    if use_street:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(street_cache, indent=1), encoding="utf-8")

    # Portfolio checks + position sizing
    port_notes = []
    total = sum(r["position"].get("value", 0) for r in results)
    value = cfg["sizing"].get("portfolio_value") or (total + (cfg["sizing"].get("cash") or 0) if total > 0 else 0)
    if value > 0:
        for r in results:
            if r["position"]:
                r["position"]["weight"] = r["position"]["value"] / value * 100
                if r["position"]["weight"] > cfg["risk"]["max_position_pct"]:
                    port_notes.append(f"{r['ticker']} is {r['position']['weight']:.0f}% of the portfolio "
                                      f"(limit {cfg['risk']['max_position_pct']}%)")
        lev_w = sum(r["position"].get("weight", 0) for r in results if r["leveraged"])
        if lev_w > cfg["risk"]["max_leveraged_pct"]:
            port_notes.append(f"Leveraged ETFs are {lev_w:.0f}% of the portfolio (limit {cfg['risk']['max_leveraged_pct']}%)")
    sells = sum(r["signal"] in ("SELL", "STRONG SELL") for r in results)
    if results and sells / len(results) >= 0.5:
        port_notes.append(f"{sells} of {len(results)} names are SELL - the whole AI/semis group is weak, not just one stock")

    for r in results:
        r["action"], r["action_note"] = sizing_advice(r, value, cfg)

    market["portfolio_notes"] = port_notes
    market["total_value"] = total
    market["sizing_value"] = value
    return results, market


# --------------------------------------------------------------------------------------
# Backtest (price/volume rules + market switch - old headlines/analyst data aren't free)
# --------------------------------------------------------------------------------------

def run_backtest(cfg: dict) -> pd.DataFrame:
    bt, rc = cfg["backtest"], cfg["regime"]
    period = f"{int(bt['years'])}y"
    bench = cfg["benchmark"]
    print(f"Backtest: {period}, enter when trend score >= {bt['enter_score']}, exit when <= {bt['exit_score']}")
    bdf = fetch_history(bench, period)
    bclose = bdf["Close"] if not bdf.empty else None

    # Risk-off days: Nasdaq-100 below its 200-day average, or VIX at/above the risk-off level
    idx = fetch_history(rc["index"], period)
    vix = fetch_history(rc["vix"], period)
    risk_off = None
    if not idx.empty:
        ic = idx["Close"]
        risk_off = ic < sma(ic, 200)
        if not vix.empty:
            risk_off = risk_off | (vix["Close"].reindex(ic.index).ffill() >= rc["vix_risk_off"])

    def mdd(x):
        return float((x / x.cummax() - 1).min() * 100)

    rows = []
    tickers, _, _ = build_universe(cfg)
    for t in tickers:
        df = fetch_history(t, period)
        if df.empty or len(df) < 80:
            print(f"  ! {t}: not enough history")
            continue
        f = technical_frame(df, bclose, cfg["technical_weights"]).iloc[50:]   # warm-up
        score, ret = f["tech"], f["close"].pct_change().fillna(0)
        pos = pd.Series(np.nan, index=f.index)
        pos[score >= bt["enter_score"]] = 1.0
        pos[score <= bt["exit_score"]] = 0.0
        pos = pos.ffill().fillna(0)
        years = max(len(f) / 252, 1e-9)

        def run(p):
            held = p.shift(1).fillna(0)
            trades = held.diff().abs().fillna(held.iloc[0])
            eq = (1 + held * ret - trades * bt["cost_bps"] / 10000).cumprod()
            return eq, held, trades

        eq, held, trades = run(pos)
        bh = (1 + ret).cumprod()
        row = {
            "ticker": t, "days": len(f),
            "bot_return_%": round((eq.iloc[-1] - 1) * 100, 1),
            "buy_hold_return_%": round((bh.iloc[-1] - 1) * 100, 1),
            "bot_cagr_%": round((eq.iloc[-1] ** (1 / years) - 1) * 100, 1),
            "buy_hold_cagr_%": round((bh.iloc[-1] ** (1 / years) - 1) * 100, 1),
            "bot_max_drawdown_%": round(mdd(eq), 1),
            "buy_hold_max_drawdown_%": round(mdd(bh), 1),
            "round_trips": int(trades.sum() // 2), "time_in_market_%": round(held.mean() * 100, 0),
        }
        if risk_off is not None:
            ro = risk_off.reindex(f.index).ffill().fillna(False).astype(bool)
            eq2, _, _ = run(pos.where(~ro, 0.0))
            row["bot+switch_return_%"] = round((eq2.iloc[-1] - 1) * 100, 1)
            row["bot+switch_max_drawdown_%"] = round(mdd(eq2), 1)
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Output
# --------------------------------------------------------------------------------------

BADGE = {"STRONG BUY": "#0b7a3e", "BUY": "#2e9e5b", "HOLD": "#8a8f98", "TRIM": "#d08a00",
         "SELL": "#d4483b", "STRONG SELL": "#9b1c12"}


def _esc(x) -> str:
    return html.escape(str(x))


def _score_cell(v: float) -> str:
    color = "#0b7a3e" if v >= 25 else "#d4483b" if v <= -25 else "#555"
    return f'<td class="num" style="color:{color}">{v:+.0f}</td>'


SECTIONS = [("Strong buy", "sb", ("STRONG BUY",)), ("Buy", "b", ("BUY",)), ("Hold", "h", ("HOLD",)),
            ("Sell", "s", ("STRONG SELL", "SELL", "TRIM"))]
SEVERITY = {"STRONG SELL": 0, "SELL": 1, "TRIM": 2}
FLAP_CLASS = {"STRONG BUY": "sb", "BUY": "b", "HOLD": "h", "TRIM": "t", "SELL": "s", "STRONG SELL": "ss"}
BUTTON_WORD = {"STRONG BUY": "BUY", "BUY": "BUY", "HOLD": "HOLD", "TRIM": "SELL", "SELL": "SELL", "STRONG SELL": "SELL"}
REGIME_WORDS = {"RISK-ON": ("Risk-on", "on"), "CAUTION": ("Caution", "caution"), "RISK-OFF": ("Risk-off", "off")}

BOARD_CSS = """
:root{--board:#1b1e23;--panel:#23272e;--rule:#343a43;--flap:#2c3138;--paper:#ede8dc;--muted:#9ca3ab;
--amber:#f0b43c;--up:#45c483;--down:#ee5a4f;--sb:#1f7a4d;--b:#2e9b62;--h:#3a4049;--t:#b9812a;--s:#c2443b;--ss:#8e2a24}
*{box-sizing:border-box}
html{background:var(--board)}
body{margin:0;background:var(--board);color:var(--paper);font:400 15px/1.5 Barlow,"Segoe UI",system-ui,sans-serif;
-webkit-font-smoothing:antialiased}
a{color:var(--paper)}
:focus-visible{outline:2px solid var(--amber);outline-offset:2px}
.tape{border-bottom:1px solid var(--rule);min-height:46px}
.news{position:relative;overflow:hidden;border-bottom:1px solid var(--rule);background:var(--panel)}
.news::before{content:"News";position:absolute;left:0;top:0;bottom:0;z-index:2;display:flex;align-items:center;
padding:0 14px;background:var(--amber);color:#2a1d02;font:700 14px/1 "Barlow Condensed",sans-serif}
.news-track{display:flex;width:max-content;padding-left:76px;animation:news var(--news-dur,120s) linear infinite}
.news:hover .news-track,.news:focus-within .news-track{animation-play-state:paused}
.news-list{display:flex;list-style:none;margin:0;padding:0}
.news-list li{white-space:nowrap;padding:9px 22px 9px 0}
.news-list a{text-decoration:none;font-size:14px}
.news-list a:hover span.hl{text-decoration:underline}
.news .tag{font:700 13px/1 "Barlow Condensed",sans-serif;margin-right:7px;padding:2px 5px;border-radius:3px;background:var(--flap)}
.news .tag.pos{color:var(--up)} .news .tag.neg{color:var(--down)}
.news .src{color:var(--muted);font-size:12px;margin-left:6px}
@keyframes news{from{transform:translateX(0)}to{transform:translateX(-50%)}}
.wrap{max-width:980px;margin:0 auto;padding:22px 18px 48px}
.top{display:flex;justify-content:space-between;align-items:flex-end;gap:16px;flex-wrap:wrap}
h1{font:700 40px/1 "Barlow Condensed",sans-serif;letter-spacing:.01em;margin:0}
.asof{color:var(--muted);margin:6px 0 0;font-size:14px}
.by{margin:8px 0 0;font:600 17px/1.2 "Barlow Condensed",sans-serif;letter-spacing:.02em;color:var(--amber)}
.note{margin:14px 0 0;max-width:62ch;font-size:15px;color:var(--paper)}
.mkt{font:600 15px/1 "Barlow Condensed",sans-serif;letter-spacing:.03em;border:1px solid currentColor;background:transparent;
border-radius:4px;padding:9px 14px;cursor:pointer}
.mkt.on{color:var(--up)} .mkt.caution{color:var(--amber)} .mkt.off{color:var(--down)}
.panel{background:var(--panel);border:1px solid var(--rule);border-radius:6px;padding:14px 18px;margin-top:14px}
.live{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:10px;margin:18px 0 6px}
.live .card{border:1px solid var(--rule);border-radius:6px;height:128px;overflow:hidden}
.changes{margin:16px 0 0;padding:10px 14px;border-left:3px solid var(--amber);background:var(--panel);font-size:14px}
.changes b{font-weight:600} .changes summary{cursor:pointer}
.changes ul{display:flex;flex-wrap:wrap;gap:6px 18px;list-style:none;margin:6px 0 0;padding:0}
.grp{margin-top:30px}
.grp h2{display:flex;align-items:baseline;gap:10px;margin:0 0 4px;padding-bottom:8px;border-bottom:2px solid var(--rule);
font:700 24px/1 "Barlow Condensed",sans-serif}
.grp-sb h2{border-color:var(--sb)} .grp-b h2{border-color:var(--b)} .grp-s h2{border-color:var(--s)}
.count{color:var(--muted);font:500 16px/1 Barlow,sans-serif}
.none{color:var(--muted);padding:12px 0;margin:0}
.row{display:grid;grid-template-columns:minmax(140px,1fr) 296px 76px 112px;
grid-template-areas:"id lv vol flap";align-items:center;gap:12px;padding:10px 2px;border-bottom:1px solid var(--rule)}
.lv{grid-area:lv;display:grid;grid-template-columns:104px 96px 72px;gap:12px;align-items:center;min-width:0}
.lv.on{display:block;height:72px;--tv-widget-font-family:Barlow,"Segoe UI",system-ui,sans-serif;
--tv-widget-background-color:transparent;--tv-widget-text-color:var(--paper);--tv-widget-price-text-color:var(--paper);
--tv-widget-positive-color:var(--up);--tv-widget-negative-color:var(--down);--tv-widget-scales-font-color:transparent}
.lv.on tv-mini-chart{display:block;width:100%;height:100%}
.lvl,.if-live{display:none} .tv-on .row.head .lv{display:block} .tv-on .row.head .lv>span{display:none}
.tv-on .row.head .lv>.lvl{display:inline} .tv-on .if-live{display:inline}
.id{grid-area:id;min-width:0;display:flex;flex-direction:column}
.tk{font:700 21px/1.05 "Barlow Condensed",sans-serif;letter-spacing:.02em}
.nm{color:var(--muted);font-size:12.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.lev{font:600 11px/1 Barlow,sans-serif;color:var(--amber);margin-left:6px;vertical-align:3px}
.mine{color:var(--amber);margin-left:5px;font-size:14px}
.spark{display:block}
.spark polyline{fill:none;stroke-width:1.6;stroke-linejoin:round;stroke-linecap:round}
.spark.up polyline{stroke:var(--up)} .spark.down polyline{stroke:var(--down)}
.px{text-align:right;font-variant-numeric:tabular-nums;font-size:16px}
.chg{text-align:right;font-variant-numeric:tabular-nums;font-size:14px}
.vol{grid-area:vol;text-align:right;font-variant-numeric:tabular-nums;font-size:14px;color:var(--muted)}
.row.head{padding:6px 2px;border-bottom:2px solid var(--rule);color:var(--muted);font-size:12.5px}
.row.head span{font-size:12.5px;color:var(--muted)} .row.head .id{grid-area:id} .row.head .flapcol{grid-area:flap;text-align:center}
.filters{display:flex;flex-wrap:wrap;gap:8px;margin:28px 0 10px}
.fb{font:600 15px/1 "Barlow Condensed",sans-serif;letter-spacing:.03em;color:var(--paper);background:transparent;
border:1px solid var(--rule);border-radius:4px;padding:8px 14px;cursor:pointer}
.fb span{color:var(--muted);font-weight:500;margin-left:4px}
.fb[aria-pressed="true"]{background:var(--paper);color:var(--board);border-color:var(--paper)}
.fb[aria-pressed="true"] span{color:var(--board)}
.fb-buy[aria-pressed="true"]{background:var(--b);border-color:var(--b);color:#fff} .fb-buy[aria-pressed="true"] span{color:#fff}
.fb-hold[aria-pressed="true"]{background:var(--h);border-color:var(--h);color:#fff} .fb-hold[aria-pressed="true"] span{color:#fff}
.fb-sell[aria-pressed="true"]{background:var(--s);border-color:var(--s);color:#fff} .fb-sell[aria-pressed="true"] span{color:#fff}
.up{color:var(--up)} .down{color:var(--down)}
.flap{grid-area:flap;position:relative;width:100%;border:0;border-radius:4px;padding:10px 0 9px;cursor:pointer;color:var(--paper);
font:700 15px/1 "Barlow Condensed",sans-serif;letter-spacing:.08em;background:var(--flap);perspective:300px}
.flap span{display:inline-block}
.flap.flip span{animation:flip .32s ease-in-out}
@keyframes flip{0%{transform:rotateX(0)}50%{transform:rotateX(88deg)}100%{transform:rotateX(0)}}
.flap-sb{background:var(--sb)} .flap-b{background:var(--b)} .flap-h{background:var(--h);color:#d2d5d9}
.flap-t{background:var(--t)} .flap-s{background:var(--s)} .flap-ss{background:var(--ss)}
.detail{background:var(--panel);border:1px solid var(--rule);border-top:0;border-radius:0 0 6px 6px;padding:14px 18px 16px;margin-bottom:6px}
.detail h3,.panel h3{font:600 16px/1.2 "Barlow Condensed",sans-serif;color:var(--amber);margin:14px 0 4px}
.detail ul,.panel ul{margin:4px 0;padding-left:18px} .detail li,.panel li{margin:3px 0}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(92px,1fr));gap:8px 14px;margin:0 0 8px}
.stats div{display:flex;flex-direction:column}
.stats dt{color:var(--muted);font-size:12px} .stats dd{margin:0;font:600 18px/1.2 "Barlow Condensed",sans-serif}
.name{font-weight:600;margin:0 0 10px}
.live-one{height:150px;margin:0 0 14px;border:1px solid var(--rule);border-radius:6px;overflow:hidden}
.act{font-weight:600} .warn{color:var(--amber)} .muted{color:var(--muted);font-size:13px}
.heads li{font-size:14px} .heads a{text-decoration:none} .heads a:hover{text-decoration:underline}
.sn{font-variant-numeric:tabular-nums;font-size:12px;margin-right:4px} .sn.pos{color:var(--up)} .sn.neg{color:var(--down)} .sn.neu{color:var(--muted)}
.foot{color:var(--muted);font-size:12.5px;margin-top:34px;line-height:1.6}
.foot a{color:var(--muted)} .by a{color:inherit}
@media (max-width:700px){
 .wrap{padding:16px 12px 40px} h1{font-size:32px}
 .live{grid-template-columns:repeat(2,minmax(0,1fr))} .live .card{height:108px}
 .row{grid-template-columns:1fr 64px 96px;grid-template-areas:"id vol flap" "lv lv lv";row-gap:6px}
 .lv{grid-template-columns:96px 1fr 72px} .lv.on{height:64px}
 .vol{font-size:12.5px} .row.head{display:none}
 .spark{width:96px}
}
@media (prefers-reduced-motion:reduce){
 .news-track{animation:none;padding-left:76px} .news{overflow-x:auto} .news-list[aria-hidden]{display:none}
 .flap.flip span{animation:none}
}
"""

BOARD_JS = """
document.querySelectorAll('.fb').forEach(function (b) {
  b.addEventListener('click', function () {
    var f = b.getAttribute('data-f');
    document.querySelectorAll('.fb').forEach(function (x) { x.setAttribute('aria-pressed', x === b ? 'true' : 'false'); });
    document.querySelectorAll('.item').forEach(function (it) {
      it.hidden = !(f === 'all' || it.getAttribute('data-sig') === f);
    });
  });
});
function loadLive(panel) {
  var box = panel.querySelector('.live-one');
  if (!box || box.getAttribute('data-loaded')) return;
  box.setAttribute('data-loaded', '1');
  var w = document.createElement('div'); w.className = 'tradingview-widget-container__widget'; box.appendChild(w);
  var s = document.createElement('script'); s.async = true;
  s.src = 'https://s3.tradingview.com/external-embedding/embed-widget-mini-symbol-overview.js';
  s.text = JSON.stringify({symbol: box.getAttribute('data-symbol'), width: '100%', height: '100%', locale: 'en',
    dateRange: '3M', colorTheme: 'dark', isTransparent: true, autosize: true, noTimeScale: true, largeChartUrl: ''});
  box.appendChild(s);
}
// Live prices in the list: TradingView mini charts, made only when a row comes near the screen.
// If TradingView can't load, the prices from the last run stay as they are.
(function () {
  var cells = [].slice.call(document.querySelectorAll('.lv[data-tv]'));
  if (!cells.length || !window.customElements || !window.IntersectionObserver) return;
  var urls = ['https://widgets.tradingview-widget.com/w/en/tv-mini-chart.js',
              'https://www.tradingview-widget.com/w/en/tv-mini-chart.js'];
  (function load(i) {
    if (i >= urls.length) return;
    var s = document.createElement('script'); s.type = 'module'; s.src = urls[i];
    s.onerror = function () { s.remove(); load(i + 1); };
    document.head.appendChild(s);
  })(0);
  customElements.whenDefined('tv-mini-chart').then(function () {
    document.documentElement.classList.add('tv-on');
    var io = new IntersectionObserver(function (es) {
      es.forEach(function (e) {
        if (!e.isIntersecting) return;
        io.unobserve(e.target);
        var c = e.target, w = document.createElement('tv-mini-chart');
        w.setAttribute('symbol', c.getAttribute('data-tv'));
        w.setAttribute('theme', 'dark');
        w.setAttribute('transparent', '');
        c.textContent = ''; c.classList.add('on'); c.appendChild(w);
      });
    }, {rootMargin: '400px 0px'});
    cells.forEach(function (c) { io.observe(c); });
  });
})();
// Volume: the website gets fresh numbers about every 15 minutes in market hours (live.json); check every 3 minutes.
(function () {
  if (!/^https?:$/.test(location.protocol) || !window.fetch) return;
  var cells = {}, note = document.getElementById('volt');
  document.querySelectorAll('.vol[data-t]').forEach(function (v) { cells[v.getAttribute('data-t')] = v; });
  function fmt(v) {
    var u = [[1e9, 'B'], [1e6, 'M'], [1e3, 'K']];
    if (!v) return '-';
    for (var i = 0; i < u.length; i++) if (v >= u[i][0]) return (v / u[i][0]).toFixed(1) + u[i][1];
    return String(Math.round(v));
  }
  function get() {
    fetch('live.json?t=' + Date.now(), {cache: 'no-store'})
      .then(function (r) { return r.ok ? r.json() : null; })
      .then(function (d) {
        if (!d || !d.volume) return;
        Object.keys(d.volume).forEach(function (t) { if (cells[t]) cells[t].textContent = fmt(d.volume[t]); });
        if (note && d.time) note.textContent = ' Volume updated ' + d.time + '.';
      }).catch(function () {});
  }
  get();
  setInterval(function () { if (!document.hidden) get(); }, 180000);
})();
document.querySelectorAll('.flap').forEach(function (b) {
  b.addEventListener('click', function () {
    var d = document.getElementById(b.getAttribute('aria-controls'));
    var open = d.hidden; d.hidden = !open; b.setAttribute('aria-expanded', open ? 'true' : 'false');
    if (open) loadLive(d);
    if (b.classList.contains('flap')) { b.classList.remove('flip'); void b.offsetWidth; b.classList.add('flip'); }
  });
});
"""


def _spark_svg(vals, w: int = 100, h: int = 30) -> str:
    vals = [v for v in (vals or []) if v == v]
    if len(vals) < 2:
        return '<span class="spark"></span>'
    lo, hi = min(vals), max(vals)
    span = (hi - lo) or 1.0
    pts = " ".join(f"{1 + i * (w - 2) / (len(vals) - 1):.1f},{h - 2 - (v - lo) / span * (h - 4):.1f}" for i, v in enumerate(vals))
    trend = "up" if vals[-1] >= vals[0] else "down"
    return (f'<svg class="spark {trend}" viewBox="0 0 {w} {h}" width="{w}" height="{h}" role="img" '
            f'aria-label="3-month price line, {"up" if trend == "up" else "down"} {abs(vals[-1] / vals[0] - 1) * 100:.0f}%">'
            f'<polyline points="{pts}"/></svg>')


def _tv_widget(script: str, config: dict, cls: str = "") -> str:
    """A TradingView embed (live, slightly delayed prices). Needs internet in the viewer's browser."""
    return (f'<div class="tradingview-widget-container {cls}"><div class="tradingview-widget-container__widget"></div>'
            f'<script type="text/javascript" src="https://s3.tradingview.com/external-embedding/{script}" async>'
            + json.dumps(config) + "</script></div>")


def _fmt_volume(v: float) -> str:
    if not v:
        return "-"
    for div, unit in ((1e9, "B"), (1e6, "M"), (1e3, "K")):
        if v >= div:
            return f"{v / div:.1f}{unit}"
    return f"{v:.0f}"


def _when(age_days: float) -> str:
    return f"{age_days * 24:.0f}h ago" if age_days < 1 else f"{age_days:.0f}d ago"


def _detail_html(r: dict, used_news: bool) -> str:
    """Everything behind a click on the status tile."""
    out = []
    if r.get("name"):
        out.append(f"<p class='name'>{_esc(r['name'])}</p>")
    if r.get("tv_symbol"):
        out.append(f"<div class='tradingview-widget-container live-one' data-symbol='{_esc(r['tv_symbol'])}' "
                   f"aria-label='Live price and 3-month chart'></div>")
    st = "n/a" if r.get("street") is None else f"{r['street']:+.0f}"
    stats = [("Score", f"{r['composite']:+.0f}"), ("Trend", f"{r['tech']:+.0f}")]
    if used_news:
        stats.append(("News", f"{r['news']:+.0f}"))
    stats += [("Analysts", st), ("Market", f"{r['market']:+.0f}"), ("RSI", f"{r['rsi']:.0f}"), ("Stop", f"{r['stop']:,.2f}")]
    if r.get("earnings") is not None:
        stats.append(("Earnings", f"{r['earnings']:%b %d}"))
    out.append("<dl class='stats'>" + "".join(f"<div><dt>{k}</dt><dd>{v}</dd></div>" for k, v in stats) + "</dl>")
    lis = []
    if r.get("action_note"):
        lis.append(f"<li class='act'>{_esc(r['action_note'])}</li>")
    lis += [f"<li class='warn'>{_esc(n)}</li>" for n in r["risk_notes"] if not n.startswith("Market ")]
    p = r.get("position") or {}
    if p:
        bits = [f"{p['shares']:g} shares"]
        if p.get("avg_cost") == p.get("avg_cost") and p.get("avg_cost"):
            bits.append(f"average cost {p['avg_cost']:.2f}")
        if p.get("pl_pct") is not None:
            bits.append(f"profit/loss {p['pl_pct']:+.1f}%")
        if p.get("weight"):
            bits.append(f"{p['weight']:.1f}% of portfolio")
        lis.append("<li>You hold " + ", ".join(bits) + "</li>")
    if lis:
        out.append("<ul>" + "".join(lis) + "</ul>")
    out.append("<h3>Price and trend</h3><ul>" + "".join(f"<li>{_esc(x)}</li>" for x in r["reasons"]) + "</ul>")
    if r.get("street_notes"):
        out.append("<h3>Analysts and earnings</h3><ul>" + "".join(f"<li>{_esc(x)}</li>" for x in r["street_notes"]) + "</ul>")
    elif r.get("street_error"):
        out.append(f"<h3>Analysts and earnings</h3><p class='muted'>Not available today ({_esc(r['street_error'])})</p>")
    if r.get("recent_actions"):
        acts = []
        for a in r["recent_actions"]:
            pt = ""
            if a.get("pt"):
                pt = (f", target {a['prior_pt']:.0f} to {a['pt']:.0f}" if a.get("prior_pt") and a["prior_pt"] != a["pt"]
                      else f", target {a['pt']:.0f}")
            verb = {"up": "upgraded to", "down": "downgraded to", "init": "started at", "main": "kept at",
                    "reit": "reiterated"}.get(a["action"], a["action"])
            acts.append(f"<li>{_esc(a['date'])}: {_esc(a['firm'])} {_esc(verb)} {_esc(a['to'])}{pt}</li>")
        out.append("<h3>Latest analyst calls</h3><ul>" + "".join(acts) + "</ul>")
    if r["headlines"]:
        hl = []
        for h in r["headlines"]:
            s = h["sentiment"]
            cls = "pos" if s > 0.15 else "neg" if s < -0.15 else "neu"
            hl.append(f'<li><span class="sn {cls}">{s:+.2f}</span><a href="{_esc(h["link"])}" target="_blank" rel="noopener">'
                      f'{_esc(h["title"])}</a> <span class="muted">{_esc(h["source"])}, {_when(h["age_days"])}</span></li>')
        out.append("<h3>Headlines</h3><ul class='heads'>" + "".join(hl) + "</ul>")
    return "".join(out)


def _news_bar(results: list[dict], market: dict) -> str:
    pool = [("AI", h) for h in market.get("items", [])]
    for r in results:
        pool += [(r["ticker"], h) for h in r["headlines"][:2]]
    pool.sort(key=lambda x: x[1]["time"], reverse=True)
    seen, items = set(), []
    for tag, h in pool:
        k = _norm_title(h["title"])
        if k in seen:
            continue
        seen.add(k)
        s = h.get("sentiment", 0)
        cls = "pos" if s > 0.15 else "neg" if s < -0.15 else ""
        items.append(f'<li><a href="{_esc(h["link"])}" target="_blank" rel="noopener"><span class="tag {cls}">{_esc(tag)}</span>'
                     f'<span class="hl">{_esc(h["title"])}</span><span class="src">{_esc(h["source"])}, {_when(h["age_days"])}</span></a></li>')
        if len(items) >= 24:
            break
    if not items:
        return ""
    lst = "".join(items)
    dur = max(80, len(items) * 10)
    return (f'<div class="news" role="region" aria-label="Latest headlines" style="--news-dur:{dur}s"><div class="news-track">'
            f'<ul class="news-list">{lst}</ul><ul class="news-list" aria-hidden="true">{lst}</ul></div></div>')


def _now_eastern() -> tuple[datetime, str]:
    """Current time in New York (market time) and its label: EST in winter, EDT in summer."""
    try:
        from zoneinfo import ZoneInfo
        t = datetime.now(ZoneInfo("America/New_York"))
        return t, t.strftime("%Z") or "ET"
    except Exception:
        try:
            t = pd.Timestamp.now(tz="America/New_York").to_pydatetime()
            return t, t.strftime("%Z") or "ET"
        except Exception:
            return datetime.now(), ""


def write_html(results: list[dict], market: dict, path: Path, used_news: bool, cfg: dict, changes: list[str]):
    now, zone = _now_eastern()
    live = cfg.get("live") or {}

    # live market (TradingView) - ticker bar + four mini charts
    tape = cards = ""
    if live.get("enabled", True):
        tape = '<div class="tape">' + _tv_widget("embed-widget-ticker-tape.js", {
            "symbols": [{"proName": s, "title": t} for s, t in live.get("cards", [])]
                       + [{"proName": r["tv_symbol"], "title": r["ticker"]}
                          for r in sorted(results, key=lambda r: -r.get("volume", 0)) if r.get("tv_symbol")],
            "showSymbolLogo": False, "isTransparent": True, "displayMode": "adaptive",
            "colorTheme": "dark", "locale": "en"}) + "</div>"
        cards = '<section class="live" aria-label="Live market">' + "".join(
            _tv_widget("embed-widget-mini-symbol-overview.js", {
                "symbol": s, "width": "100%", "height": "100%", "locale": "en", "dateRange": "1D",
                "colorTheme": "dark", "isTransparent": True, "autosize": True, "noTimeScale": True, "largeChartUrl": ""}, "card")
            for s, _ in live.get("cards", [])) + "</section>"

    # what changed since the last run (short form)
    chg_html = ""
    changes = [c for c in changes if not c.startswith("Market:")]   # market mood isn't shown on the page
    if changes:
        short = [_esc(c.split(" (")[0]).replace("-&gt;", "&rarr;") for c in changes[:14]]
        more = f"<li class='muted'>and {len(changes) - 14} more</li>" if len(changes) > 14 else ""
        n = len(changes)
        chg_html = (f"<details class='changes'><summary><b>{n} change{'s' if n != 1 else ''} since the last run</b></summary><ul>"
                    + "".join(f"<li>{c}</li>" for c in short) + more + "</ul></details>")

    # the board: one list, most traded first, with Buy / Hold / Sell filters
    rows = sorted(results, key=lambda r: -r.get("volume", 0))
    counts = {w: sum(BUTTON_WORD[r["signal"]] == w for r in rows) for w in ("BUY", "HOLD", "SELL")}
    body = []
    for r in rows:
        t = _esc(r["ticker"])
        word = BUTTON_WORD[r["signal"]]
        extra = f'<span class="lev">{r.get("lev_x") or 2}x fund</span>' if r["leveraged"] else ""
        if r.get("mine"):
            extra += '<span class="mine" title="On your list">&#9733;</span>'
        chg = "up" if r["chg_1d"] >= 0 else "down"
        body.append(
            f'<div class="item" data-sig="{word.lower()}"><div class="row"><div class="id"><span class="tk">{t}{extra}</span>'
            f'<span class="nm">{_esc(r.get("name") or "")}</span></div>'
            + (f'<div class="lv" data-tv="{_esc(r["tv_symbol"])}">' if r.get("tv_symbol") else '<div class="lv">')
            + f'{_spark_svg(r.get("spark"))}'
            f'<span class="px">{r["close"]:,.2f}</span><span class="chg {chg}">{r["chg_1d"]:+.1f}%</span></div>'
            f'<span class="vol" data-t="{t}" title="Shares traded today">{_fmt_volume(r.get("volume", 0))}</span>'
            f'<button class="flap flap-{FLAP_CLASS[r["signal"]]}" aria-expanded="false" aria-controls="d-{t}" '
            f'aria-label="{t}: {word.title()}. Show details"><span>{word}</span></button></div>'
            f'<div class="detail" id="d-{t}" hidden>{_detail_html(r, used_news)}</div></div>')
    filters = ('<div class="filters" role="group" aria-label="Show">'
               f'<button class="fb" aria-pressed="true" data-f="all">All <span>{len(rows)}</span></button>'
               + "".join(f'<button class="fb fb-{w.lower()}" aria-pressed="false" data-f="{w.lower()}">{w.title()} <span>{n}</span></button>'
                         for w, n in counts.items()) + "</div>")
    head = ('<div class="row head" aria-hidden="true"><span class="id">Stock</span><span class="lv"><span class="spark">3 months</span>'
            '<span class="px">Price</span><span class="chg">Day</span><span class="lvl">Live price</span></span>'
            '<span class="vol">Volume</span><span class="flapcol">Signal</span></div>')
    board = (f'<section class="grp" aria-label="All stocks, most traded first">{filters}{head}'
             + "".join(body) + "</section>")

    made = now.strftime("%I:%M %p").lstrip("0").lower()
    has_mine = any(r.get("mine") for r in results)
    about = cfg.get("about") or {}
    who, note, link = (about.get("made_by") or "").strip(), (about.get("note") or "").strip(), (about.get("link") or "").strip()
    who_html = (f"<a href='{_esc(link)}' target='_blank' rel='noopener'>{_esc(who)}</a>" if link else _esc(who)) if who else ""
    doc = ("<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'>"
           f"<title>AI stock board, {now:%b %d}</title>"
           "<meta name='viewport' content='width=device-width, initial-scale=1'>"
           "<meta name='robots' content='noindex, nofollow'><meta name='theme-color' content='#1b1e23'>"
           "<link rel='preconnect' href='https://fonts.googleapis.com'><link rel='preconnect' href='https://fonts.gstatic.com' crossorigin>"
           "<link rel='stylesheet' href='https://fonts.googleapis.com/css2?family=Barlow:wght@400;500;600&family=Barlow+Condensed:wght@600;700&display=swap'>"
           "<style>" + BOARD_CSS + "</style></head><body>"
           + tape + _news_bar(results, market)
           + "<main class='wrap'><div class='top'><div><h1>AI stock board</h1>"
           + (f"<p class='by'>Made by {who_html}</p>" if who else "")
           + f"<p class='asof'>Updated {now:%a %b %d} at {made}{' ' + zone if zone else ''}.<span class='if-live'> Prices in the list update live.</span><span id='volt'></span></p></div>"
           "</div>"
           + (f"<p class='note'>{_esc(note)}</p>" if note else "")
           + cards + chg_html + board
           + "<p class='foot'>" + (f"Made by {who_html}. " if who else "") + "Tap a status to see why. Top AI companies by size, picked automatically each week."
           + (" &#9733; marks your own list." if has_mine else "")
           + " Live prices and charts by <a href='https://www.tradingview.com/' target='_blank' rel='noopener'>TradingView</a>,"
           " slightly delayed. " + _esc(DISCLAIMER) + "</p></main>"
           "<script>" + BOARD_JS + "</script></body></html>")
    path.write_text(doc, encoding="utf-8")


def last_signals(path: Path) -> tuple[dict, str | None]:
    """Signal per ticker (and market regime) from the previous run."""
    if not path.exists():
        return {}, None
    try:
        h = pd.read_csv(path)
        last = h.groupby("ticker").tail(1)
        sigs = dict(zip(last["ticker"], last["signal"]))
        reg = None
        if "regime" in h.columns and h["regime"].notna().any():
            reg = str(h["regime"].dropna().iloc[-1])
        return sigs, reg
    except Exception:
        return {}, None


def find_changes(results: list[dict], market: dict, prev: dict, prev_reg: str | None) -> list[str]:
    out = []
    now_reg = market.get("regime", {}).get("label")
    if prev_reg and now_reg and prev_reg != now_reg:
        out.append(f"Market: {prev_reg} -> {now_reg} ({'; '.join(market['regime']['why'])})")
    for r in sorted(results, key=lambda r: -r["composite"]):
        p = prev.get(r["ticker"])
        if p and p != r["signal"]:
            extra = f" - {r['action_note']}" if r.get("action_note") else ""
            out.append(f"{r['ticker']}: {p} -> {r['signal']} (score {r['composite']:+.0f}){extra}")
    return out


TOAST_PS = r"""
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$x = [Windows.UI.Notifications.ToastNotificationManager]::GetTemplateContent([Windows.UI.Notifications.ToastTemplateType]::ToastText02)
$t = $x.GetElementsByTagName('text')
$null = $t.Item(0).AppendChild($x.CreateTextNode($env:AI_BOT_TITLE))
$null = $t.Item(1).AppendChild($x.CreateTextNode($env:AI_BOT_MSG))
if ($env:AI_BOT_LINK) {
  $x.DocumentElement.SetAttribute('activationType', 'protocol')
  $x.DocumentElement.SetAttribute('launch', $env:AI_BOT_LINK)
}
$n = [Windows.UI.Notifications.ToastNotification]::new($x)
$app = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($app).Show($n)
"""


def desktop_popup(title: str, lines: list[str], link: Path | None = None) -> None:
    """Windows notification in the corner of the screen. Nothing leaves the laptop."""
    import os
    if os.name != "nt":
        return
    import base64
    import subprocess
    body = "\n".join(lines[:3]) + (f"\n...and {len(lines) - 3} more" if len(lines) > 3 else "")
    env = dict(os.environ, AI_BOT_TITLE=title, AI_BOT_MSG=body,
               AI_BOT_LINK=link.resolve().as_uri() if link and link.exists() else "")
    enc = base64.b64encode(TOAST_PS.encode("utf-16-le")).decode()
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc],
                           env=env, capture_output=True, timeout=30,
                           creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        if r.returncode != 0:
            print("  ! desktop pop-up didn't work on this PC (the report is still saved)")
    except Exception:
        print("  ! desktop pop-up didn't work on this PC (the report is still saved)")


def run_check() -> int:
    """Used by setup.bat: are the add-ons installed and can we reach the data?"""
    ok = True
    print("Checking add-ons ...")
    for mod in ("pandas", "numpy", "yfinance", "requests", "feedparser", "vaderSentiment"):
        try:
            __import__(mod)
            print(f"  OK       {mod}")
        except Exception as e:
            print(f"  PROBLEM  {mod}: {e}")
            ok = False
    if not ok:
        print("Some add-ons are missing. Run setup.bat again.")
        return 1
    print("Checking Yahoo Finance prices ...")
    df = fetch_history("MU", "1mo")
    if df.empty:
        print("  PROBLEM  could not download prices. Check the internet connection, or try again in a few minutes.")
        ok = False
    else:
        print(f"  OK       Micron last close {df['Close'].iloc[-1]:.2f} on {df.index[-1]:%b %d}")
    print("Checking news ...")
    items = fetch_news("MU", "Micron Technology", 7, 5)
    print(f"  OK       {len(items)} recent Micron headlines" if items else
          "  WARNING  no headlines found (the bot still works on prices)")
    REPORTS.mkdir(exist_ok=True)
    latest = REPORTS / "latest.html"
    if not latest.exists():
        latest.write_text("<!DOCTYPE html><html><head><meta charset='utf-8'><title>AI Stock Signals</title></head>"
                          "<body style='font-family:Segoe UI,Arial,sans-serif;margin:40px'><h2>No report yet</h2>"
                          "<p>Double-click <b>AI Stock Bot</b> on your desktop to make the first one.</p></body></html>",
                          encoding="utf-8")
    print("All good." if ok else "Finished with problems (see above).")
    return 0 if ok else 1


def send_alerts(lines: list[str], cfg: dict, report: Path | None, subject: str) -> None:
    """Optional email and/or phone push (ntfy app). Both are off until set up in config.json,
    and both send the message over the internet - leave them off to keep everything on this laptop."""
    ac = cfg["alerts"]
    link = str(report) if report else ""
    body = "\n".join(lines) + (f"\n\nFull report: {link}" if link else "") + f"\n\n{DISCLAIMER}"
    em = ac.get("email", {})
    if em.get("enabled"):
        try:
            import os
            import smtplib
            from email.message import EmailMessage
            msg = EmailMessage()
            msg["Subject"], msg["From"], msg["To"] = subject, em["from"], em["to"]
            msg.set_content(body)
            if report and report.exists():
                msg.add_attachment(report.read_bytes(), maintype="text", subtype="html", filename=report.name)
            pw = em.get("password") or os.environ.get("AI_BOT_EMAIL_PASSWORD", "")
            with smtplib.SMTP(em.get("smtp_server", "smtp.gmail.com"), int(em.get("smtp_port", 587)), timeout=30) as srv:
                srv.starttls()
                srv.login(em["from"], pw)
                srv.send_message(msg)
            print(f"  alert emailed to {em['to']}")
        except Exception as e:
            print(f"  ! email alert failed: {e}")
    nt = ac.get("ntfy", {})
    if nt.get("enabled") and nt.get("topic"):
        try:
            import requests
            url = f"{nt.get('server', 'https://ntfy.sh').rstrip('/')}/{nt['topic']}"
            urgent = any(("SELL" in l.split("->")[-1]) or "RISK-OFF" in l for l in lines if "->" in l)
            hdrs = {"Title": subject.encode("ascii", "ignore").decode(), "Priority": "high" if urgent else "default"}
            requests.post(url, data="\n".join(lines).encode("utf-8"), timeout=15, headers=hdrs)
            print("  phone alert sent (ntfy)")
        except Exception as e:
            print(f"  ! phone alert failed: {e}")


def append_history(results: list[dict], path: Path, regime: str = ""):
    new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date", "ticker", "close", "signal", "composite", "tech", "news", "news_count", "street",
                        "target_upside_pct", "fwd_pe", "rsi", "stop", "regime", "action"])
        d = datetime.now().strftime("%Y-%m-%d")
        for r in results:
            w.writerow([d, r["ticker"], f"{r['close']:.2f}", r["signal"], f"{r['composite']:.1f}",
                        f"{r['tech']:.1f}", f"{r['news']:.1f}", r["news_count"],
                        "" if r.get("street") is None else f"{r['street']:.1f}",
                        "" if r.get("target_upside") is None else f"{r['target_upside']:.1f}",
                        "" if not r.get("fwd_pe") else f"{r['fwd_pe']:.1f}", f"{r['rsi']:.1f}", f"{r['stop']:.2f}",
                        regime, r.get("action", "")])


def print_table(results: list[dict], market: dict):
    reg = market.get("regime", {})
    print(f"\nMARKET: {reg.get('label', '?')}  |  mood {market['score']:+.0f}")
    for x in reg.get("reasons", []):
        print("  - " + x)
    if market.get("leaders"):
        print("  AI leaders: " + ", ".join(f"{l['ticker']} {l['trend']}" for l in market["leaders"]))
    for n in market.get("leader_events", []) + market.get("portfolio_notes", []):
        print("  ! " + n)
    print(f"\n{'TICKER':<7}{'SIGNAL':<13}{'PRICE':>10}{'1D%':>7}{'SCORE':>7}{'TREND':>7}{'NEWS':>6}{'STREET':>7}{'TARGET':>8}{'RSI':>5}{'STOP':>10}  ACTION")
    for r in sorted(results, key=lambda r: -r["composite"]):
        print(f"{r['ticker']:<7}{r['signal']:<13}{r['close']:>10.2f}{r['chg_1d']:>+7.1f}{r['composite']:>+7.0f}"
              f"{r['tech']:>+7.0f}{r['news']:>+6.0f}{(format(r['street'], '+.0f') if r.get('street') is not None else 'n/a'):>7}"
              f"{(format(r['target_upside'], '+.0f') + '%' if r.get('target_upside') is not None else '-'):>8}"
              f"{r['rsi']:>5.0f}{r['stop']:>10.2f}  {r.get('action', '')}")
        for n in r["risk_notes"]:
            print(f"{'':7}- {n}")


def main(argv=None):
    ap = argparse.ArgumentParser(description="AI stock signal bot (signals only, no trading)")
    ap.add_argument("--config", default=str(BASE / "config.json"))
    ap.add_argument("--holdings", default=str(BASE / "holdings.csv"))
    ap.add_argument("--tickers", nargs="*", help="override the watchlist")
    ap.add_argument("--no-news", action="store_true", help="skip news (price signals only)")
    ap.add_argument("--finbert", action="store_true", help="use FinBERT for news sentiment (needs transformers + torch)")
    ap.add_argument("--backtest", action="store_true", help="backtest the price rules")
    ap.add_argument("--no-street", action="store_true", help="skip analysts / P/E / institutions / options data")
    ap.add_argument("--refresh", action="store_true", help="re-download analyst/holder/options data even if pulled today")
    ap.add_argument("--test-alert", action="store_true", help="send a test alert to check email / phone setup")
    ap.add_argument("--web", metavar="FOLDER", help="also write the page for a website into FOLDER (no stars, not indexed)")
    ap.add_argument("--check", action="store_true", help="check Python packages and the connection to Yahoo / Google News")
    ap.add_argument("--no-open", action="store_true", help="don't open the report in a browser")
    ap.add_argument("--volume-only", action="store_true",
                    help="with --web: only refresh the volume numbers on the last website page (quick)")
    args = ap.parse_args(argv)
    use_windows_certificates(verbose=args.check)
    if args.volume_only and args.web:
        done = refresh_volume_only(Path(args.web))
        if done is not None:
            return done

    cfg = load_config(Path(args.config))
    if args.tickers:
        cfg["universe"] = {"auto_top": 0, "always_include": [t.upper() for t in args.tickers], "pool": []}
    REPORTS.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y-%m-%d")

    if args.test_alert:
        ac = cfg["alerts"]
        msg = ["Test alert from your AI stock bot - alerts are working."]
        if ac.get("desktop_popup", True):
            desktop_popup("AI stock bot: test alert", msg, REPORTS / "latest.html")
        if ac["email"].get("enabled") or ac["ntfy"].get("enabled"):
            send_alerts(msg, cfg, None, "AI stock bot: test alert")
        elif not ac.get("desktop_popup", True):
            print("No alerts are turned on in config.json.")
            return 1
        return 0

    if args.check:
        return run_check()

    if args.backtest:
        df = run_backtest(cfg)
        if df.empty:
            print("No backtest results (no data?)")
            return 1
        out = REPORTS / f"backtest_{stamp}.csv"
        df.to_csv(out, index=False)
        with pd.option_context("display.width", 200, "display.max_columns", 20):
            print("\n" + df.to_string(index=False))
        beat = (df["bot_return_%"] > df["buy_hold_return_%"]).sum()
        shallower = (df["bot_max_drawdown_%"] > df["buy_hold_max_drawdown_%"]).sum()
        print(f"\nBot beat buy-and-hold on return for {beat}/{len(df)} tickers, "
              f"and had a smaller worst drop for {shallower}/{len(df)}.")
        if "bot+switch_max_drawdown_%" in df:
            better = (df["bot+switch_max_drawdown_%"] > df["bot_max_drawdown_%"]).sum()
            print(f"Adding the market switch (out when Nasdaq < 200-day avg or VIX >= {cfg['regime']['vix_risk_off']}) "
                  f"made the worst drop smaller for {better}/{len(df)} tickers; "
                  f"median return {df['bot+switch_return_%'].median():+.0f}% vs {df['bot_return_%'].median():+.0f}% without it.")
        print(f"Saved {out}")
        return 0

    prune_cache()
    holdings = load_holdings(Path(args.holdings))
    results, market = run_signals(cfg, holdings, use_news=not args.no_news, use_finbert=args.finbert,
                                  use_street=not args.no_street, refresh=args.refresh)
    if not results:
        print("No results - check your internet connection and tickers.")
        return 1
    hist = REPORTS / "signals_history.csv"
    prev, prev_reg = last_signals(hist)
    changes = find_changes(results, market, prev, prev_reg)
    print_table(results, market)
    report = REPORTS / f"report_{stamp}.html"
    write_html(results, market, report, used_news=not args.no_news, cfg=cfg, changes=changes)
    append_history(results, hist, market["regime"]["label"])
    if changes:
        print("\nChanged since last run:")
        for c in changes:
            print("  * " + c)
    elif prev:
        print("\nNo signal changes since last run.")
    if args.web:                              # website copy: same report, minus your stars
        site = Path(args.web)
        site.mkdir(parents=True, exist_ok=True)
        public = [dict(r, mine=False) for r in results]
        write_html(public, market, site / "index.html", used_news=not args.no_news, cfg=cfg, changes=changes)
        (site / "robots.txt").write_text("User-agent: *\nDisallow: /\n", encoding="utf-8")
        (site / "live.json").write_text(_live_json({r["ticker"]: r.get("volume", 0) for r in results}), encoding="utf-8")
        try:                                  # kept so the 15-minute volume refresh can re-publish this page
            import shutil
            saved = REPORTS / "cache" / "web"
            saved.mkdir(parents=True, exist_ok=True)
            for name in ("index.html", "robots.txt", "live.json"):
                shutil.copy(site / name, saved / name)
        except Exception as e:
            print(f"  ! could not keep a copy of the page: {e}")
        print(f"Website page: {site / 'index.html'}")
    latest = REPORTS / "latest.html"          # the desktop shortcut always opens this one
    try:
        import shutil
        shutil.copy(report, latest)
    except Exception:
        latest = report
    reg = market["regime"]["label"]
    always = cfg["alerts"].get("send_when") == "always"
    if changes or always:
        lines = changes or ["No signal changes today."]
        if always:
            lines = [f"Market: {reg}"] + lines
        subject = f"AI stock bot: {len(changes)} change(s) - market {reg}"
        if cfg["alerts"].get("desktop_popup", True):
            desktop_popup(subject, lines, latest)
        send_alerts(lines, cfg, report, subject)
    print(f"\nReport: {report}")
    if not args.no_open:
        try:
            import webbrowser
            webbrowser.open(latest.as_uri())
        except Exception:
            pass
    return 0


if __name__ == "__main__":
    sys.exit(main())

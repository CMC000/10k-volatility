"""
data_prep.py: build the modeling dataset for the 10-K volatility project.

Question: does the *text* of a tech company's 10-K Risk Factors section help
predict how volatile its stock will be over the following year, beyond what
the stock's own past volatility already tells us?

Pipeline (each stage caches its output in data/, so re-runs are fast):
  1. tech_companies   SEC company lists for tech SIC codes ∩ currently listed tickers
  2. filings          exact 10-K filing dates for those companies (SEC submissions API)
  3. texts            Risk Factors (Item 1A) text from the EDGAR-CORPUS dataset
  4. prices           daily adjusted closes from Yahoo Finance
  5. dataset          join everything, compute past/future volatility, save parquet

Run:  python data_prep.py            (first run streams ~5 GB; expect 20–40 min)
      python data_prep.py --refresh  (ignore caches and rebuild everything)

WHY THESE CHOICES (see LEARNING_GUIDE.md for more):
  * Exact filing dates, not fiscal-year guesses: the text becomes public on the
    filing date, so that is the earliest moment a model could use it. Anchoring
    both volatility windows on that date is what prevents look-ahead leakage.
  * Volatility, not returns: returns are close to unpredictable; volatility is
    persistent and has real, learnable structure. A good first project picks a
    target where signal plausibly exists.
  * Every stage logs row counts so you can see where data gets lost. Reviewers
    love seeing this ("we started with N filings and ended with M because...").
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

DATA = Path(__file__).parent / "data"
DATA.mkdir(exist_ok=True)

# The SEC asks automated clients to identify themselves and to stay under
# 10 requests/second. This is a generic identifier; change it if the SEC
# ever starts rejecting requests (you would get HTTP 403).
SEC_HEADERS = {"User-Agent": "10k-volatility-learning-project research@example.org"}
SEC_PAUSE = 0.15  # seconds between SEC requests (~7/s, under the limit)

# Tech-sector Standard Industrial Classification codes:
# 357x computers & office equipment, 367x electronic components/semiconductors,
# 737x computer programming, software, data processing.
TECH_SIC = [*range(3570, 3580), *range(3670, 3680), *range(7370, 7380)]

FIRST_YEAR, LAST_YEAR = 2008, 2020  # corpus years we use (filing years)
TRADING_DAYS = 252                  # ≈ one year of trading days
MIN_OBS = 200                       # require most of each window to be present
PRICE_END = "2022-12-31"           # covers the year after the last 2020 filing
MIN_TEXT_CHARS = 2000               # drop "Not required for smaller reporting companies"


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sec_get(url, **kw):
    """GET from the SEC with polite pacing and a couple of retries."""
    for attempt in range(4):
        time.sleep(SEC_PAUSE)
        r = requests.get(url, headers=SEC_HEADERS, timeout=30, **kw)
        if r.status_code == 200:
            return r
        if r.status_code == 404:
            return None
        time.sleep(2 ** attempt)
    r.raise_for_status()


# ---------------------------------------------------------------------------
# Stage 1: which companies are "tech", and what are their tickers?
# ---------------------------------------------------------------------------
def build_tech_companies():
    rows = []
    for sic in TECH_SIC:
        start = 0
        while True:
            url = ("https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany"
                   f"&SIC={sic}&type=10-K&owner=include&count=100&start={start}&output=atom")
            r = sec_get(url)
            if r is None:
                break
            ciks = re.findall(r"<cik>(\d+)</cik>", r.text)
            names = re.findall(r"<name>([^<]*)</name>", r.text)[1:]  # first <name> is the feed author
            for c, n in zip(ciks, names):
                rows.append({"cik": int(c), "name": n, "sic": sic})
            if len(ciks) < 100:
                break
            start += 100
    sic_df = pd.DataFrame(rows).drop_duplicates("cik")
    log(f"  companies ever filed under tech SIC codes: {len(sic_df):,}")

    # Only companies that still trade have a ticker here. This is a
    # SURVIVORSHIP BIAS: firms that went bankrupt or were acquired drop out,
    # and those are disproportionately the volatile ones. We keep it simple
    # and document the limitation instead of hiding it.
    tick = sec_get("https://www.sec.gov/files/company_tickers.json").json()
    tick_df = (pd.DataFrame(tick.values())
                 .rename(columns={"cik_str": "cik"})
                 .drop_duplicates("cik")[["cik", "ticker"]])
    out = sic_df.merge(tick_df, on="cik", how="inner")
    log(f"  ...of which currently have a ticker: {len(out):,}")
    return out


# ---------------------------------------------------------------------------
# Stage 2: exact 10-K filing dates
# ---------------------------------------------------------------------------
def _filings_for(cik):
    base = "https://data.sec.gov/submissions/"
    r = sec_get(f"{base}CIK{cik:010d}.json")
    if r is None:
        return []
    d = r.json()
    blocks = [d["filings"]["recent"]]
    for f in d["filings"].get("files", []):  # older filings live in extra pages
        if f["filingTo"] >= f"{FIRST_YEAR}-01-01":
            extra = sec_get(base + f["name"])
            if extra is not None:
                blocks.append(extra.json())
    out = []
    for b in blocks:
        for form, fdate, rdate in zip(b["form"], b["filingDate"], b["reportDate"]):
            # "10-K" only: amendments (10-K/A) repeat old text at a later date.
            # Filter on the REPORTING PERIOD year (see build_filings for why).
            if form == "10-K" and rdate and str(FIRST_YEAR) <= rdate[:4] <= str(LAST_YEAR):
                out.append({"cik": cik, "filing_date": fdate, "report_date": rdate})
    return out


def build_filings(companies):
    rows = []
    for i, cik in enumerate(companies["cik"]):
        rows.extend(_filings_for(int(cik)))
        if (i + 1) % 100 == 0:
            log(f"  submissions fetched: {i + 1}/{len(companies)}")
    f = pd.DataFrame(rows)
    f["filing_date"] = pd.to_datetime(f["filing_date"])
    # KEY DETAIL (and a bug caught during this project): EDGAR-CORPUS labels
    # each document by the year of its REPORTING PERIOD, not the year it was
    # filed. Meta's fiscal-2012 report was filed in Feb 2013 but is labelled
    # 2012. Joining on filing year silently paired each filing date with the
    # NEXT year's text: look-ahead leakage. We verified the convention on the
    # 56 companies whose first 10-K falls in our window: 55 match the
    # reporting-period year, 0 match the filing year.
    f["year"] = pd.to_datetime(f["report_date"]).dt.year
    # A handful of companies file two 10-Ks for one period year (e.g. after a
    # fiscal-year change). Keep the first so (cik, year) is a unique key that
    # matches the corpus, which stores one document per company per year.
    f = f.sort_values("filing_date").drop_duplicates(["cik", "year"])
    log(f"  10-K filings for fiscal years {FIRST_YEAR}-{LAST_YEAR}: {len(f):,}")
    return f


# ---------------------------------------------------------------------------
# Stage 3: Risk Factors text from EDGAR-CORPUS
# ---------------------------------------------------------------------------
# The Hugging Face dataset is ~2 GB of JSON per year. We use its
# auto-converted Parquet copy (5 files of ~300 MB per year). Each file is
# downloaded with a plain streamed HTTP request (timeouts + resume), only the
# columns we need are read, and the file is deleted, so disk use stays small.
#
# Lesson learned the hard way: an earlier version streamed columns with 4
# parallel readers. The Hub rate-limited it and one read hung for hours with
# no error. Simple, sequential, with explicit timeouts is slower but finishes.
CORPUS_URL = ("https://huggingface.co/datasets/eloukas/edgar-corpus/resolve/"
              "refs%2Fconvert%2Fparquet/{}")


def _download(url, dest):
    """Stream url to dest, resuming a partial file after a dropped connection."""
    for attempt in range(8):
        have = dest.stat().st_size if dest.exists() else 0
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(15, 60)) as r:
                if r.status_code == 416:      # we already have the whole file
                    return
                if r.status_code == 429:      # rate limited: wait as asked
                    wait = int(r.headers.get("Retry-After", 60))
                    log(f"    rate limited, waiting {wait}s"); time.sleep(wait); continue
                r.raise_for_status()
                if have and r.status_code == 200:  # server ignored Range: restart
                    have = 0
                with open(dest, "ab" if have else "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        fh.write(chunk)
                return
        except requests.RequestException as e:
            log(f"    retry {attempt + 1}: {type(e).__name__}")
            time.sleep(10 * (attempt + 1))
    raise RuntimeError(f"could not download {url}")


def _read_corpus_file(filename, wanted):
    import pyarrow.parquet as pq
    tmp = DATA / "tmp_download.parquet"
    # A dropped connection can end a download early WITHOUT raising an error,
    # leaving a truncated file. So we verify: if the file doesn't open as
    # Parquet, delete it and download again. Never trust a download unchecked.
    for attempt in range(4):
        tmp.unlink(missing_ok=True)
        _download(CORPUS_URL.format(filename), tmp)
        try:
            t = pq.read_table(tmp, columns=["cik", "year", "section_1A"]).to_pandas()
            break
        except Exception as e:
            log(f"    corrupt download ({e.__class__.__name__}), retrying {filename}")
            time.sleep(20)
    else:
        raise RuntimeError(f"could not get a valid copy of {filename}")
    tmp.unlink()
    t["cik"] = t["cik"].astype(int)
    t["year"] = t["year"].astype(int)
    return t[t["cik"].isin(wanted)]


def build_texts(companies, last_year):
    from huggingface_hub import HfApi
    files = HfApi().list_repo_files("eloukas/edgar-corpus", repo_type="dataset",
                                    revision="refs/convert/parquet")
    wanted = set(companies["cik"].astype(int))
    cache = DATA / "text_parts"   # one file per year: safe to interrupt and resume
    cache.mkdir(exist_ok=True)
    parts = []
    for year in range(FIRST_YEAR, last_year + 1):
        part = cache / f"{year}.parquet"
        if not part.exists():
            year_files = sorted(f for f in files if f.startswith(f"year_{year}/") and f.endswith(".parquet"))
            log(f"  {year}: downloading {len(year_files)} parquet files")
            dfs = []
            for f in year_files:
                dfs.append(_read_corpus_file(f, wanted))
                log(f"    done {f}")
            pd.concat(dfs).to_parquet(part)
        parts.append(pd.read_parquet(part))
    t = pd.concat(parts, ignore_index=True)
    t = t.rename(columns={"section_1A": "text"}).drop_duplicates(["cik", "year"])
    log(f"  corpus documents for our companies: {len(t):,}")
    return t


# ---------------------------------------------------------------------------
# Stage 4: prices
# ---------------------------------------------------------------------------
def build_prices(tickers):
    import yfinance as yf
    # Yahoo uses "-" where SEC uses "." for share classes (BRK.B -> BRK-B).
    yahoo = sorted({t.replace(".", "-") for t in tickers})
    frames = []
    for i in range(0, len(yahoo), 100):
        chunk = yahoo[i:i + 100]
        px = yf.download(chunk, start=f"{FIRST_YEAR - 1}-01-01", end=PRICE_END,
                         auto_adjust=True, progress=False, threads=True)["Close"]
        frames.append(px)
        log(f"  prices: {min(i + 100, len(yahoo))}/{len(yahoo)} tickers")
    prices = pd.concat(frames, axis=1)
    prices = prices.loc[:, prices.notna().sum() > 0]
    log(f"  tickers with any price history: {prices.shape[1]:,}")
    return prices


# ---------------------------------------------------------------------------
# Stage 5: volatility and the final dataset
# ---------------------------------------------------------------------------
def annualized_vol(log_returns):
    """Standard deviation of daily log returns, scaled to a yearly number.
    sqrt(252) because variance adds across independent days."""
    return float(np.std(log_returns, ddof=1) * np.sqrt(TRADING_DAYS))


def build_dataset(companies, filings, texts, prices):
    df = (filings.merge(texts, on=["cik", "year"], how="inner")
                 .merge(companies, on="cik", how="inner"))
    log(f"  filings with text: {len(df):,}")

    df = df[df["text"].fillna("").str.len() >= MIN_TEXT_CHARS]
    log(f"  ...with a substantive Risk Factors section: {len(df):,}")

    rets = np.log(prices).diff()
    past, future, future_end = [], [], []
    for _, row in df.iterrows():
        col = row["ticker"].replace(".", "-")
        if col not in rets.columns:
            past.append(np.nan); future.append(np.nan); future_end.append(pd.NaT); continue
        r = rets[col].dropna()
        # LEAKAGE GUARD: "past" ends the day BEFORE filing; "future" starts the
        # day AFTER filing. The filing date itself belongs to neither window.
        before = r[r.index < row["filing_date"]].tail(TRADING_DAYS)
        after = r[r.index > row["filing_date"]].head(TRADING_DAYS)
        past.append(annualized_vol(before) if len(before) >= MIN_OBS else np.nan)
        future.append(annualized_vol(after) if len(after) >= MIN_OBS else np.nan)
        future_end.append(after.index.max() if len(after) else pd.NaT)
    df["past_vol"], df["future_vol"], df["future_end"] = past, future, future_end
    df = df.dropna(subset=["past_vol", "future_vol"])
    log(f"  ...with a full year of prices on both sides: {len(df):,}")

    # Drop zero / absurd values (data errors, e.g. stale prices for a halted stock).
    df = df[(df["past_vol"] > 0.02) & (df["future_vol"] > 0.02) &
            (df["past_vol"] < 5) & (df["future_vol"] < 5)]
    log(f"  ...after removing implausible volatilities: {len(df):,}")

    # year = fiscal (reporting-period) year; future_end = last day of the target window
    cols = ["cik", "ticker", "name", "sic", "year", "filing_date", "report_date",
            "future_end", "past_vol", "future_vol", "text"]
    return df[cols].sort_values(["filing_date", "ticker"]).reset_index(drop=True)


# ---------------------------------------------------------------------------
def cached(name, builder, refresh, reader=pd.read_parquet, writer=None):
    path = DATA / name
    if path.exists() and not refresh:
        log(f"{name}: using cache")
        return reader(path)
    log(f"{name}: building")
    obj = builder()
    (writer or (lambda o, p: o.to_parquet(p)))(obj, path)
    return obj


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--refresh", action="store_true", help="rebuild all cached stages")
    ap.add_argument("--last-year", type=int, default=LAST_YEAR,
                    help="last filing year to include (default %(default)s)")
    a = ap.parse_args()

    companies = cached("tech_companies.parquet", build_tech_companies, a.refresh)
    filings = cached("filings.parquet", lambda: build_filings(companies), a.refresh)
    log("texts: assembling (per-year cache in data/text_parts/)")
    texts = build_texts(companies, a.last_year)
    prices = cached("prices.parquet", lambda: build_prices(companies["ticker"]), a.refresh)
    filings = filings[filings["year"] <= a.last_year]
    df = build_dataset(companies, filings, texts, prices)
    df.to_parquet(DATA / "dataset.parquet")

    summary = df.groupby("year").agg(n=("cik", "size"),
                                     median_future_vol=("future_vol", "median"))
    log("final dataset by fiscal year:\n" + summary.round(3).to_string())
    json.dump({"rows": len(df), "companies": int(df["cik"].nunique())},
              open(DATA / "dataset_summary.json", "w"), indent=2)
    log(f"saved data/dataset.parquet ({len(df):,} rows, {df['cik'].nunique():,} companies)")


if __name__ == "__main__":
    main()

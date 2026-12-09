# -*- coding: utf-8 -*-
"""
================================================================
THE ECONOMIC AND HEALTH BURDEN OF POOR LIFESTYLE, ECONOMIC
INEQUALITY AND DECLINING POPULATION PRODUCTIVITY
Can Artificial Intelligence reverse the trend?
================================================================
Data  : CDC BRFSS (data.cdc.gov), FRED, US Census ACS 1-year
Design: Ecological US state-year panel (50 states + DC), 2011-latest
Run   : Spyder / Windows 11 (or any Python 3.9+)

Setup (once):
    pip install pandas numpy requests matplotlib statsmodels scipy openpyxl pillow

Optional Census key (NOT needed for ~14 requests/year-set).
Set it as an environment variable, never inside the script:
    Windows (cmd):  setx CENSUS_API_KEY "your_new_key"   (restart Spyder)

Outputs (in the working directory):
    population_health_economic_analysis.xlsx
    population_health_project/raw/      cached downloads (CSV)
    population_health_project/figures/  300-dpi PNG figures

IMPORTANT FOR THE PAPER
  * Ecological associations, NOT causal effects.
  * AI scenarios are conditional "what-if" calculations that use
    the estimated associations plus assumptions YOU must justify
    with cited intervention evidence. The data cannot show that AI
    reverses anything.
  * Check CDC_Indicator_Audit before using any number.
================================================================
"""

import os
import time
import warnings
from io import StringIO

import numpy as np
import pandas as pd
import requests
import matplotlib.pyplot as plt
import statsmodels.api as sm
import statsmodels.formula.api as smf

from scipy.stats import pearsonr, spearmanr
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.stattools import jarque_bera
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill, Alignment
from openpyxl.drawing.image import Image as XLImage

warnings.filterwarnings("ignore")

# ================================================================
# 1. CONFIGURATION
# ================================================================
START_YEAR = 2011
END_YEAR = 2025                      # trimmed automatically to available data
FORCE_REDOWNLOAD = False             # True = ignore cached CSVs in raw/

CENSUS_API_KEY = os.environ.get("CENSUS_API_KEY", "").strip()

OUTPUT_FILE = "population_health_economic_analysis.xlsx"
PROJECT_DIR = "population_health_project"
RAW_DIR = os.path.join(PROJECT_DIR, "raw")
FIG_DIR = os.path.join(PROJECT_DIR, "figures")

HEADERS = {"User-Agent": "Mozilla/5.0 (academic research script)"}
FRED_URL = "https://fred.stlouisfed.org/graph/fredgraph.csv"

CDC_SOURCES = {
    "brfss": "d2rk-yvas",    # BRFSS Prevalence Data (2011 to present)
    "nccd": "hn4x-zwk7",     # Nutrition, Physical Activity, and Obesity (BRFSS)
}

# National FRED series (used only for CPI deflation and context analysis)
FRED_NATIONAL = {
    "OPHNFB": "Nonfarm business labour productivity (index)",
    "UNRATE": "National unemployment rate",
    "CPIAUCSL": "Consumer Price Index (all urban)",
    "GDPC1": "Real GDP",
    "CIVPART": "Labour force participation rate",
}

STATES = [
    "AL", "AK", "AZ", "AR", "CA", "CO", "CT", "DE", "DC", "FL",
    "GA", "HI", "ID", "IL", "IN", "IA", "KS", "KY", "LA", "ME",
    "MD", "MA", "MI", "MN", "MS", "MO", "MT", "NE", "NV", "NH",
    "NJ", "NM", "NY", "NC", "ND", "OH", "OK", "OR", "PA", "RI",
    "SC", "SD", "TN", "TX", "UT", "VT", "VA", "WA", "WV", "WI", "WY",
]

STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas",
    "CA": "California", "CO": "Colorado", "CT": "Connecticut",
    "DE": "Delaware", "DC": "District of Columbia", "FL": "Florida",
    "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky",
    "LA": "Louisiana", "ME": "Maine", "MD": "Maryland",
    "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana",
    "NE": "Nebraska", "NV": "Nevada", "NH": "New Hampshire",
    "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio",
    "OK": "Oklahoma", "OR": "Oregon", "PA": "Pennsylvania",
    "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont",
    "VA": "Virginia", "WA": "Washington", "WV": "West Virginia",
    "WI": "Wisconsin", "WY": "Wyoming",
}

FIPS_TO_STATE = {
    "01": "AL", "02": "AK", "04": "AZ", "05": "AR", "06": "CA",
    "08": "CO", "09": "CT", "10": "DE", "11": "DC", "12": "FL",
    "13": "GA", "15": "HI", "16": "ID", "17": "IL", "18": "IN",
    "19": "IA", "20": "KS", "21": "KY", "22": "LA", "23": "ME",
    "24": "MD", "25": "MA", "26": "MI", "27": "MN", "28": "MS",
    "29": "MO", "30": "MT", "31": "NE", "32": "NV", "33": "NH",
    "34": "NJ", "35": "NM", "36": "NY", "37": "NC", "38": "ND",
    "39": "OH", "40": "OK", "41": "OR", "42": "PA", "44": "RI",
    "45": "SC", "46": "SD", "47": "TN", "48": "TX", "49": "UT",
    "50": "VT", "51": "VA", "53": "WA", "54": "WV", "55": "WI",
    "56": "WY",
}

# ----------------------------------------------------------------
# CDC indicator definitions. Candidates are tried in order; the first
# that gives adequate coverage is used. The chosen question text is
# written to CDC_Indicator_Audit; CDC_Catalog lists everything
# available so you can adjust the patterns if needed.
#   agg = "mean" : single response row per state-year
#   agg = "sum"  : several response rows that must be added
# ----------------------------------------------------------------
INDICATOR_SPECS = {
    "obesity_pct": [
        dict(source="nccd", question=r"who have obesity",
             response=None, agg="mean"),
        dict(source="brfss", question=r"bmi|body mass|obes",
             response=r"^obese", agg="mean"),
    ],
    "physical_inactivity_pct": [
        dict(source="nccd", question=r"no leisure-time physical activity",
             response=None, agg="mean"),
        dict(source="brfss", question=r"physical activit|exercise",
             response=r"^no$", agg="mean"),
    ],
    "diabetes_pct": [
        dict(source="brfss", question=r"diabetes",
             exclude=r"pre-?diab|gestational|pregnan",
             response=r"^yes$", agg="mean"),
    ],
    "current_smoking_pct": [
        dict(source="brfss", question=r"smok",
             exclude=r"former|never|e-?cig|smokeless",
             response=r"^(yes|current)", agg="sum"),
    ],
    "poor_general_health_pct": [
        dict(source="brfss", question=r"general health|health is",
             response=r"^(fair|poor)", agg="sum"),
    ],
}

LIFESTYLE_VARS = ["obesity_pct", "physical_inactivity_pct",
                  "current_smoking_pct"]

# ACS 1-year variables
ACS_VARS = {
    "B19013_001E": "income_nominal",     # median household income
    "B19083_001E": "gini",               # Gini index of income inequality
    "B17001_001E": "pov_universe",
    "B17001_002E": "pov_below",
}

# AI/intervention scenarios: assumed absolute reduction in prevalence
# (percentage points). THESE ARE ASSUMPTIONS. Replace them with values
# you can cite from intervention trials / meta-analyses.
SCENARIO_REDUCTION_PP = {
    "Conservative": 0.5,
    "Base case": 1.0,
    "Optimistic": 2.0,
}

for _d in (RAW_DIR, FIG_DIR):
    os.makedirs(_d, exist_ok=True)


# ================================================================
# 2. GENERAL HELPERS
# ================================================================
def cached_csv(filename, builder):
    path = os.path.join(RAW_DIR, filename)
    if os.path.exists(path) and not FORCE_REDOWNLOAD:
        print("  [cache] loading", filename)
        return pd.read_csv(path, low_memory=False)
    df = builder()
    df.to_csv(path, index=False)
    return df


def http_get(url, params=None, retries=3, timeout=120):
    last = None
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, headers=HEADERS,
                             timeout=timeout)
            if r.status_code == 200:
                return r
            last = RuntimeError(f"HTTP {r.status_code}: {r.text[:150]!r}")
            if r.status_code in (400, 401, 403, 404):
                break
        except requests.RequestException as e:
            last = e
        time.sleep(1.5 * (attempt + 1))
    raise last


def annual_complete_mean(df):
    """Annual mean using only complete years (drops a partial last year)."""
    d = df.dropna(subset=["value"])
    if d.empty:
        return pd.DataFrame(columns=["year", "value"])
    g = d.groupby("year")["value"].agg(["mean", "count"])
    g = g[g["count"] == g["count"].max()]
    return g["mean"].rename("value").reset_index()


def stars(p):
    if pd.isna(p):
        return ""
    return "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else ""


def add_fdr(df, pcol, qcol=None):
    if df is None or df.empty or pcol not in df.columns:
        return df
    qcol = qcol or pcol.replace("p_value", "fdr_q").replace("_p", "_fdr_q")
    if qcol == pcol:
        qcol = pcol + "_fdr_q"
    p = df[pcol].fillna(1.0).clip(0, 1)
    df[qcol] = multipletests(p, method="fdr_bh")[1]
    return df


# ================================================================
# 3. FRED DOWNLOADS
# ================================================================
def download_fred(series_id):
    r = http_get(FRED_URL, {
        "id": series_id,
        "cosd": f"{START_YEAR}-01-01",
        "coed": f"{END_YEAR}-12-31",
    })
    df = pd.read_csv(StringIO(r.text))
    if str(df.columns[0]).strip().lower() not in ("date", "observation_date"):
        raise RuntimeError("Unexpected FRED response (series may not exist)")
    df = df.iloc[:, :2].copy()
    df.columns = ["date", "value"]
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df.dropna(subset=["date"])
    df["year"] = df["date"].dt.year
    return df


def get_national_fred():
    def build():
        frames = []
        for sid, desc in FRED_NATIONAL.items():
            try:
                print("  FRED national:", sid)
                d = download_fred(sid)
                d["series_id"] = sid
                d["description"] = desc
                frames.append(d)
            except Exception as e:
                print("  FRED error:", sid, e)
        if not frames:
            raise RuntimeError("No FRED national data downloaded.")
        return pd.concat(frames, ignore_index=True)

    raw = cached_csv("fred_national_raw.csv", build)
    annual = None
    for sid in raw["series_id"].unique():
        s = raw[raw["series_id"] == sid][["year", "value"]]
        a = annual_complete_mean(s).rename(columns={"value": sid})
        annual = a if annual is None else annual.merge(a, on="year",
                                                       how="outer")
    annual = annual.sort_values("year").reset_index(drop=True)
    return raw, annual


def get_state_fred(suffix, value_name, filename):
    """State series named <ST><suffix> on FRED, e.g. ALUR, ALRGSP, ALNA."""
    def build():
        frames, failed = [], []
        for st in STATES:
            try:
                d = download_fred(st + suffix)
                a = annual_complete_mean(d)
                a["state"] = st
                frames.append(a)
            except Exception as e:
                failed.append(st)
        if failed:
            print(f"  {suffix}: failed for {failed}")
        if not frames:
            raise RuntimeError(f"No state data for suffix {suffix}")
        out = pd.concat(frames, ignore_index=True)
        return out.rename(columns={"value": value_name})

    print("  FRED state series:", suffix)
    return cached_csv(filename, build)


# ================================================================
# 4. CDC DOWNLOADS AND INDICATOR EXTRACTION
# ================================================================
def download_socrata(dataset):
    url = f"https://data.cdc.gov/resource/{dataset}.json"
    rows, offset, limit = [], 0, 50000
    while True:
        batch = http_get(url, {"$limit": limit, "$offset": offset,
                               "$order": ":id"}).json()
        if not batch:
            break
        rows.extend(batch)
        print(f"  {dataset}: {len(rows)} rows")
        if len(batch) < limit:
            break
        offset += limit
        time.sleep(0.2)
    if not rows:
        raise RuntimeError(f"CDC dataset {dataset} returned no rows.")
    return pd.DataFrame(rows)


def standardise_cdc(df, source):
    def pick(cols):
        for c in cols:
            if c in df.columns:
                return df[c]
        return pd.Series(np.nan, index=df.index)

    strat_cols = [c for c in ("break_out", "stratification1")
                  if c in df.columns]
    out = pd.DataFrame({
        "year": pd.to_numeric(pick(["year", "yearstart"]), errors="coerce"),
        "state": pick(["locationabbr"]).astype(str).str.upper(),
        "topic": pick(["topic"]).fillna("").astype(str),
        "question": pick(["question"]).fillna("").astype(str),
        "response": pick(["response"]).fillna("").astype(str),
        "value": pd.to_numeric(pick(["data_value"]), errors="coerce"),
        "sample_size": pd.to_numeric(pick(["sample_size"]),
                                     errors="coerce"),
        "strat": pick(["break_out", "stratification1"]).fillna("")
        .astype(str),
        "source": source,
    })
    if strat_cols:
        out = out[out["strat"].str.lower().isin(["overall", "total"])]
    else:
        print(f"  WARNING: {source}: no stratification column; "
              "subgroup rows may be mixed in")
    out = out[out["state"].isin(STATES)
              & out["year"].between(START_YEAR, END_YEAR)
              & out["value"].between(0, 100)]
    return out.reset_index(drop=True)


def select_indicator(name, candidates, data):
    notes = []
    for cand in candidates:
        d = data.get(cand["source"])
        if d is None or d.empty:
            notes.append(f"{cand['source']}: dataset unavailable")
            continue
        text = d["topic"] + " | " + d["question"]
        m = d[text.str.contains(cand["question"], case=False,
                                regex=True, na=False)]
        if cand.get("exclude"):
            ex = (m["topic"] + " | " + m["question"]).str.contains(
                cand["exclude"], case=False, regex=True, na=False)
            m = m[~ex]
        if cand.get("response"):
            m = m[m["response"].str.contains(
                cand["response"], case=False, regex=True, na=False)]
        if m.empty:
            notes.append(f"{cand['source']}: no matching rows")
            continue

        fn = "sum" if cand["agg"] == "sum" else "mean"
        g = (m.groupby(["year", "state", "question"])
             .agg(value=("value", fn), n_resp=("value", "size"),
                  sample=("sample_size", "max"))
             .reset_index())
        # keep only complete response sets (mode count) per question
        mode_n = g.groupby("question")["n_resp"].agg(
            lambda s: s.mode().iloc[0])
        g = g[g["n_resp"] == g["question"].map(mode_n)]
        g = g[g["value"].between(0, 100)]
        if g.empty:
            notes.append(f"{cand['source']}: no complete rows")
            continue

        # use ONE question only, to keep the definition consistent
        counts = g.groupby("question").size()
        best_q = counts.idxmax()
        res = g[g["question"] == best_q][["year", "state", "value"]]
        res = res.drop_duplicates(["year", "state"])
        n_states, n_years = res["state"].nunique(), res["year"].nunique()
        if n_states < 40 or n_years < 5:
            notes.append(f"{cand['source']}: coverage too low "
                         f"({n_states} states, {n_years} years)")
            continue

        audit = dict(
            indicator=name, status="OK", source=cand["source"],
            dataset=CDC_SOURCES[cand["source"]], question_used=best_q,
            response_filter=cand.get("response") or "(none)",
            aggregation=cand["agg"], state_year_rows=len(res),
            states=n_states, year_min=int(res["year"].min()),
            year_max=int(res["year"].max()),
            other_questions_matched=" | ".join(
                q for q in counts.index if q != best_q)[:1500],
            notes="; ".join(notes))
        return res.rename(columns={"value": name}), audit

    return None, dict(indicator=name, status="NOT FOUND",
                      notes="; ".join(notes))


def get_cdc_health():
    data, catalogs = {}, []
    for src, dataset in CDC_SOURCES.items():
        try:
            print(f"  CDC {src} ({dataset})")
            raw = cached_csv(f"cdc_{src}_raw.csv",
                             lambda d=dataset: download_socrata(d))
            std = standardise_cdc(raw, src)
            data[src] = std
            cat = (std.groupby(["source", "topic", "question", "response"])
                   .size().reset_index(name="rows"))
            catalogs.append(cat)
        except Exception as e:
            print(f"  CDC {src} failed:", e)

    if not data:
        raise RuntimeError("No CDC data available.")

    parts, audit = [], []
    for name, cands in INDICATOR_SPECS.items():
        res, a = select_indicator(name, cands, data)
        audit.append(a)
        if res is None:
            print("  WARNING: indicator not found:", name, "-", a["notes"])
        else:
            parts.append(res)

    if not parts:
        raise RuntimeError("No CDC indicators matched; see CDC_Catalog.")

    wide = parts[0]
    for p in parts[1:]:
        wide = wide.merge(p, on=["year", "state"], how="outer")
    wide["year"] = wide["year"].astype(int)
    catalog = pd.concat(catalogs, ignore_index=True) if catalogs \
        else pd.DataFrame()
    return wide, pd.DataFrame(audit), catalog


# ================================================================
# 5. CENSUS ACS (median income, Gini, poverty)
# ================================================================
def fetch_acs_year(year):
    url = f"https://api.census.gov/data/{year}/acs/acs1"
    params = {"get": "NAME," + ",".join(ACS_VARS), "for": "state:*"}
    attempts = [("no key", params)]
    if CENSUS_API_KEY:
        attempts.append(("with key", {**params, "key": CENSUS_API_KEY}))
    for label, p in attempts:
        try:
            r = requests.get(url, params=p, headers=HEADERS, timeout=90)
        except requests.RequestException as e:
            print(f"  {year} ({label}): network error {e}")
            continue
        if r.status_code != 200:
            print(f"  {year} ({label}): HTTP {r.status_code} "
                  f"{r.text[:100].strip()!r}")
            continue
        try:
            data = r.json()
        except ValueError:
            print(f"  {year} ({label}): non-JSON reply "
                  f"{r.text[:100].strip()!r}")
            continue
        return pd.DataFrame(data[1:], columns=data[0])
    return None


INCOME_SOURCE = "not loaded"
STATE_TO_FIPS = {v: k for k, v in FIPS_TO_STATE.items()}


def get_income_fred():
    """Keyless fallback: state median household income (nominal),
    Gini and poverty rate republished on FRED. Series IDs are
    best-effort; any that fail are left missing."""
    def build():
        frames = []
        for st in STATES:
            fips = STATE_TO_FIPS[st]
            specs = {
                "income_nominal": f"MEHOINUS{st}A646N",
                "gini": f"SIPOVGINI{st}",
                "poverty_pct": f"PPAA{st}{fips}000A156NCEN",
            }
            parts = []
            for col, sid in specs.items():
                try:
                    d = download_fred(sid)
                    a = annual_complete_mean(d).rename(
                        columns={"value": col})
                    parts.append(a.set_index("year"))
                except Exception:
                    pass
            if parts:
                m = pd.concat(parts, axis=1).reset_index()
                m["state"] = st
                frames.append(m)
        if not frames:
            raise RuntimeError("FRED income fallback returned no data.")
        out = pd.concat(frames, ignore_index=True)
        for col in ("income_nominal", "gini", "poverty_pct"):
            if col not in out.columns:
                out[col] = np.nan
        return out[["year", "state", "income_nominal", "gini",
                    "poverty_pct"]]

    print("  FRED fallback for income / Gini / poverty")
    return cached_csv("fred_state_income_gini_poverty.csv", build)


def get_census():
    global INCOME_SOURCE

    def build():
        frames = []
        for year in range(START_YEAR, END_YEAR + 1):
            if year == 2020:
                print("  ACS 1-year 2020 not published on the standard "
                      "API; skipped (treated as missing)")
                continue
            print("  Census ACS:", year)
            df = fetch_acs_year(year)
            if df is None:
                continue
            df["state"] = df["state"].map(FIPS_TO_STATE)
            df = df[df["state"].isin(STATES)].copy()
            for code, name in ACS_VARS.items():
                v = pd.to_numeric(df[code], errors="coerce")
                v[v < 0] = np.nan          # ACS missing-value sentinels
                df[name] = v
            df["poverty_pct"] = 100 * df["pov_below"] / df["pov_universe"]
            df["year"] = year
            frames.append(df[["year", "state", "income_nominal",
                              "gini", "poverty_pct"]])
        if not frames:
            raise RuntimeError("Census ACS download failed for all years.")
        return pd.concat(frames, ignore_index=True)

    acs_cache = os.path.join(RAW_DIR, "census_acs_state.csv")
    if CENSUS_API_KEY or os.path.exists(acs_cache):
        try:
            out = cached_csv("census_acs_state.csv", build)
            INCOME_SOURCE = "US Census ACS 1-year (API)"
            return out
        except Exception as e:
            print("  Census ACS failed:", e)
    else:
        print("  No CENSUS_API_KEY set; skipping Census API.")
    out = get_income_fred()
    INCOME_SOURCE = "FRED republication of Census series (fallback)"
    return out


# ================================================================
# 6. PANEL CONSTRUCTION
# ================================================================
def add_lags(df, cols, prefix_lag="lag1", prefix_diff="d_"):
    """Strict 1-year lags/differences (merge on year+1, not row shift)."""
    cols = [c for c in cols if c in df.columns]
    lag = df[["state", "year"] + cols].copy()
    lag["year"] += 1
    lag = lag.rename(columns={c: f"{c}_{prefix_lag}" for c in cols})
    df = df.merge(lag, on=["state", "year"], how="left")
    for c in cols:
        df[f"{prefix_diff}{c}"] = df[c] - df[f"{c}_{prefix_lag}"]
    return df


def build_panel(health, unemp, acs, gdp, jobs, fred_annual):
    panel = health.merge(unemp, on=["year", "state"], how="left")
    panel = panel.merge(acs, on=["year", "state"], how="left")
    for c in ("income_nominal", "gini", "poverty_pct"):
        if c not in panel.columns:
            panel[c] = np.nan
    panel = panel.merge(gdp, on=["year", "state"], how="left")
    panel = panel.merge(jobs, on=["year", "state"], how="left")

    cpi = fred_annual[["year", "CPIAUCSL"]].dropna()
    base_year = int(cpi["year"].max())
    base_cpi = float(cpi.loc[cpi["year"] == base_year, "CPIAUCSL"].iloc[0])
    panel = panel.merge(cpi, on="year", how="left")
    panel["income_real_usd"] = (panel["income_nominal"] * base_cpi
                                / panel["CPIAUCSL"])
    panel["income_real_10k"] = panel["income_real_usd"] / 10000.0
    panel.attrs["cpi_base_year"] = base_year

    # State productivity: real GDP (millions of chained USD) per job
    panel["real_gdp_per_job_usd"] = (panel["real_gdp_musd"] * 1e6
                                     / (panel["jobs_thousands"] * 1e3))
    panel["ln_productivity"] = np.log(panel["real_gdp_per_job_usd"])

    # Composite lifestyle-risk index (mean z-score, all components needed)
    comps = [c for c in LIFESTYLE_VARS if c in panel.columns]
    if len(comps) >= 2:
        z = panel[comps].apply(lambda s: (s - s.mean()) / s.std())
        panel["lifestyle_risk_index"] = z.mean(axis=1, skipna=False)

    panel["state_name"] = panel["state"].map(STATE_NAMES)
    panel = panel.sort_values(["state", "year"]).reset_index(drop=True)

    lag_cols = (list(INDICATOR_SPECS) + ["lifestyle_risk_index",
                "state_unemployment_pct", "income_real_10k", "gini",
                "ln_productivity", "poverty_pct"])
    panel = add_lags(panel, lag_cols)
    return panel


# ================================================================
# 7. DESCRIPTIVES, TRENDS, CORRELATIONS
# ================================================================
def descriptive_statistics(panel, variables):
    rows = []
    for v in variables:
        s = panel[["state", "year", v]].dropna()
        if s.empty:
            continue
        within = (s[v] - s.groupby("state")[v].transform("mean")).std()
        rows.append(dict(
            variable=v, n=len(s), states=s["state"].nunique(),
            years=s["year"].nunique(), mean=s[v].mean(), sd=s[v].std(),
            min=s[v].min(), p25=s[v].quantile(.25), median=s[v].median(),
            p75=s[v].quantile(.75), max=s[v].max(),
            between_state_sd=s.groupby("state")[v].mean().std(),
            within_state_sd=within))
    return pd.DataFrame(rows)


def trend_analysis(panel, variables):
    rows = []
    annual = panel.groupby("year")[variables].mean()
    for v in variables:
        y = annual[v].dropna()
        if len(y) < 5:
            continue
        X = sm.add_constant(y.index.values.astype(float))
        m = sm.OLS(y.values, X).fit()
        rho, p_rho = spearmanr(y.index, y.values)
        rows.append(dict(
            variable=v, first_year=int(y.index.min()),
            last_year=int(y.index.max()), first_value=y.iloc[0],
            last_value=y.iloc[-1], absolute_change=y.iloc[-1] - y.iloc[0],
            pct_change=100 * (y.iloc[-1] / y.iloc[0] - 1),
            slope_per_year=m.params[1], slope_p=m.pvalues[1],
            spearman_rho=rho, spearman_p=p_rho, n_years=len(y)))
    out = pd.DataFrame(rows)
    return add_fdr(out, "slope_p", "slope_fdr_q")


def within_demean(d, col):
    return (d[col] - d.groupby("state")[col].transform("mean")
            - d.groupby("year")[col].transform("mean") + d[col].mean())


def correlation_analysis(panel, variables):
    rows = []
    for i, v1 in enumerate(variables):
        for v2 in variables[i + 1:]:
            t = panel[["state", "year", v1, v2]].dropna()
            if len(t) < 30 or t[v1].nunique() < 2 or t[v2].nunique() < 2:
                continue
            pr, pp = pearsonr(t[v1], t[v2])
            sr, sp = spearmanr(t[v1], t[v2])
            wr, wp = pearsonr(within_demean(t, v1), within_demean(t, v2))
            rows.append(dict(
                variable_1=v1, variable_2=v2, n=len(t),
                pearson_r=pr, pearson_p=pp, spearman_rho=sr, spearman_p=sp,
                within_r_two_way=wr, within_p=wp))
    out = pd.DataFrame(rows)
    for c in ("pearson_p", "spearman_p", "within_p"):
        out = add_fdr(out, c, c.replace("_p", "_fdr_q"))
    return out


# ================================================================
# 8. REGRESSION MODELS
# ================================================================
def fit_cluster(df, formula):
    groups = pd.factorize(df["state"])[0]
    return smf.ols(formula, data=df).fit(
        cov_type="cluster", cov_kwds={"groups": groups})


def tidy(fit, terms, **meta):
    ci = fit.conf_int()
    rows = []
    for t in terms:
        if t in fit.params.index:
            rows.append(dict(
                meta, term=t, coef=fit.params[t], se=fit.bse[t],
                p_value=fit.pvalues[t], ci_low=ci.loc[t, 0],
                ci_high=ci.loc[t, 1], n=int(fit.nobs),
                r_squared=fit.rsquared))
    return rows


def available(panel, cols, min_n=100):
    """Keep only columns with enough observations (e.g. drop Gini if
    the income source did not provide it)."""
    keep = [c for c in cols if c in panel.columns
            and panel[c].notna().sum() >= min_n]
    dropped = [c for c in cols if c not in keep]
    if dropped:
        print("  NOTE: omitted from models (insufficient data):", dropped)
    return keep


def enough(df, min_n=100):
    return (len(df) >= min_n and df["state"].nunique() >= 10
            and df["year"].nunique() >= 4)


def determinants_models(panel, health_vars, lagged=False):
    """Health outcome ~ unemployment + real income + Gini, two-way FE."""
    if lagged:
        terms = ["state_unemployment_pct_lag1", "income_real_10k_lag1",
                 "gini_lag1"]
        label = "Lagged (t-1) predictors"
    else:
        terms = ["state_unemployment_pct", "income_real_10k", "gini"]
        label = "Contemporaneous predictors"
    terms = available(panel, terms)
    rows, status = [], []
    for y in health_vars:
        d = panel[[y, "state", "year"] + terms].dropna()
        if not enough(d):
            status.append(dict(model=label, outcome=y,
                               status="Insufficient data", n=len(d)))
            continue
        f = f"{y} ~ {' + '.join(terms)} + C(state) + C(year)"
        try:
            m = fit_cluster(d, f)
            rows += tidy(m, terms, model=label, outcome=y)
            status.append(dict(model=label, outcome=y, status="OK",
                               n=int(m.nobs)))
        except Exception as e:
            status.append(dict(model=label, outcome=y, status=str(e),
                               n=len(d)))
    res = add_fdr(pd.DataFrame(rows), "p_value", "fdr_q")
    return res, pd.DataFrame(status)


def productivity_models(panel, exposures):
    """ln(real GDP per job) ~ health exposure + unemployment + Gini."""
    ctrl = available(panel, ["state_unemployment_pct", "gini"])
    ctrl_fd = ["d_" + c for c in ctrl]
    rows, status = [], []

    for x in exposures:
        variants = [
            ("Primary: contemporaneous", x, ctrl, panel, "level"),
            ("Lagged exposure (t-1)", f"{x}_lag1", ctrl, panel, "level"),
            ("Excluding 2020", x, ctrl,
             panel[panel["year"] != 2020], "level"),
            ("Excluding DC", x, ctrl,
             panel[panel["state"] != "DC"], "level"),
            ("First difference", f"d_{x}", ctrl_fd, panel, "fd"),
        ]
        for label, xcol, controls, data, kind in variants:
            if xcol not in data.columns:
                continue
            y = "d_ln_productivity" if kind == "fd" else "ln_productivity"
            cols = [y, xcol] + controls + ["state", "year"]
            d = data[cols].dropna()
            if not enough(d):
                status.append(dict(model=label, exposure=x,
                                   status="Insufficient data", n=len(d)))
                continue
            rhs = " + ".join([xcol] + controls)
            f = (f"{y} ~ {rhs} + C(year)" if kind == "fd"
                 else f"{y} ~ {rhs} + C(state) + C(year)")
            try:
                m = fit_cluster(d, f)
                r = tidy(m, [xcol], model=label, exposure=x,
                         outcome=y, states=d["state"].nunique(),
                         years=d["year"].nunique())
                for row in r:
                    row["pct_change_productivity_per_unit"] = \
                        100 * (np.exp(row["coef"]) - 1)
                    row["pct_ci_low"] = 100 * (np.exp(row["ci_low"]) - 1)
                    row["pct_ci_high"] = 100 * (np.exp(row["ci_high"]) - 1)
                rows += r
                status.append(dict(model=label, exposure=x, status="OK",
                                   n=int(m.nobs)))
            except Exception as e:
                status.append(dict(model=label, exposure=x,
                                   status=str(e), n=len(d)))
    res = pd.DataFrame(rows)
    if not res.empty:
        res = add_fdr(res, "p_value", "fdr_q_all_models")
        prim = res["model"] == "Primary: contemporaneous"
        res.loc[prim, "fdr_q_primary"] = multipletests(
            res.loc[prim, "p_value"].fillna(1).clip(0, 1),
            method="fdr_bh")[1]
    return res, pd.DataFrame(status)


def vif_table(panel, cols):
    d = panel[cols].dropna()
    if len(d) < 30:
        return pd.DataFrame()
    X = sm.add_constant(d)
    return pd.DataFrame([dict(variable=c,
                              VIF=variance_inflation_factor(X.values, i))
                         for i, c in enumerate(X.columns) if c != "const"])


def diagnostics_table(panel, exposures):
    rows = []
    ctrl = available(panel, ["state_unemployment_pct", "gini"])
    for x in exposures:
        d = panel[["ln_productivity", x] + ctrl + ["state", "year"]].dropna()
        if not enough(d):
            continue
        try:
            m = smf.ols(f"ln_productivity ~ {x} + {' + '.join(ctrl)} "
                        "+ C(state) + C(year)", data=d).fit()
            bp = het_breuschpagan(m.resid, m.model.exog)
            jb = jarque_bera(m.resid)
            rows.append(dict(
                exposure=x, n=int(m.nobs), r_squared=m.rsquared,
                breusch_pagan_p=bp[1], jarque_bera_p=jb[1],
                resid_skew=jb[2], resid_kurtosis=jb[3],
                note="Heteroskedasticity handled via state-clustered SE"))
        except Exception as e:
            print("  diagnostics error:", x, e)
    return pd.DataFrame(rows)


def national_context(fred_annual, panel, health_vars):
    """Exploratory national time series in first differences (n is small)."""
    nat_h = panel.groupby("year")[health_vars].mean().reset_index()
    d = fred_annual.merge(nat_h, on="year", how="inner").sort_values("year")
    d["OPHNFB_pct_change"] = 100 * d["OPHNFB"].pct_change()
    for c in health_vars + ["UNRATE"]:
        d[f"d_{c}"] = d[c].diff()
    rows = []
    for h in health_vars:
        t = d[["OPHNFB_pct_change", f"d_{h}", "d_UNRATE"]].dropna()
        if len(t) < 8:
            continue
        m = sm.OLS(t["OPHNFB_pct_change"],
                   sm.add_constant(t[[f"d_{h}", "d_UNRATE"]])).fit(
            cov_type="HC1")
        rho, p_rho = spearmanr(t["OPHNFB_pct_change"], t[f"d_{h}"])
        rows.append(dict(health_variable=h, n_years=int(m.nobs),
                         coef_on_change_in_health=m.params[f"d_{h}"],
                         se=m.bse[f"d_{h}"], p_value=m.pvalues[f"d_{h}"],
                         spearman_rho=rho, spearman_p=p_rho,
                         note="Exploratory; tiny n; not causal"))
    return d, pd.DataFrame(rows)


# ================================================================
# 9. AI / INTERVENTION SCENARIO MODEL
# ================================================================
def build_scenarios(panel, prod_res, health_vars):
    cols = ["indicator", "scenario", "assumed_reduction_pp",
            "baseline_prevalence_pct", "baseline_year",
            "coef_log_points_per_pp", "productivity_change_pct",
            "productivity_change_pct_low95", "productivity_change_pct_high95",
            "gdp_year", "total_real_gdp_bn_2017usd", "gdp_effect_bn",
            "gdp_effect_bn_low95", "gdp_effect_bn_high95",
            "programme_cost_bn_usd", "net_benefit_bn_usd",
            "benefit_cost_ratio", "note"]
    if prod_res is None or prod_res.empty or "real_gdp_musd" not in panel:
        return pd.DataFrame(columns=cols)
    g = panel.dropna(subset=["real_gdp_musd"])
    if g.empty:
        return pd.DataFrame(columns=cols)
    gdp_year = int(g["year"].max())
    gdp_total_bn = g.loc[g["year"] == gdp_year, "real_gdp_musd"].sum() / 1e3

    prim = prod_res[(prod_res["model"] == "Primary: contemporaneous")
                    & prod_res["exposure"].isin(health_vars)]
    rows = []
    for r in prim.itertuples():
        x = r.exposure
        by = int(panel.loc[panel[x].notna(), "year"].max())
        base = panel.loc[panel["year"] == by, x].mean()
        for scen, dpp in SCENARIO_REDUCTION_PP.items():
            eff = lambda c: 100 * (np.exp(-c * dpp) - 1)
            pts = eff(r.coef)
            lo, hi = sorted([eff(r.ci_low), eff(r.ci_high)])
            rows.append({
                "indicator": x, "scenario": scen,
                "assumed_reduction_pp": dpp,
                "baseline_prevalence_pct": base, "baseline_year": by,
                "coef_log_points_per_pp": r.coef,
                "productivity_change_pct": pts,
                "productivity_change_pct_low95": lo,
                "productivity_change_pct_high95": hi,
                "gdp_year": gdp_year,
                "total_real_gdp_bn_2017usd": gdp_total_bn,
                "gdp_effect_bn": pts / 100 * gdp_total_bn,
                "gdp_effect_bn_low95": lo / 100 * gdp_total_bn,
                "gdp_effect_bn_high95": hi / 100 * gdp_total_bn,
                "programme_cost_bn_usd": np.nan,
                "net_benefit_bn_usd": np.nan,
                "benefit_cost_ratio": np.nan,
                "note": ("ASSUMPTION-DRIVEN and associational. Enter "
                         "programme cost (blue cells) from cited "
                         "evidence; net benefit and ratio are formulas.")})
    return pd.DataFrame(rows, columns=cols)


# ================================================================
# 10. PAPER-READY TABLES
# ================================================================
def fmt(coef, se, p, digits=3):
    return f"{coef:.{digits}f}{stars(p)} ({se:.{digits}f})"


def table_determinants(res):
    if res is None or res.empty:
        return pd.DataFrame()
    t = res.copy()
    t["cell"] = [fmt(c, s, p) for c, s, p in
                 zip(t["coef"], t["se"], t["p_value"])]
    wide = t.pivot_table(index="outcome", columns="term", values="cell",
                         aggfunc="first").reset_index()
    n = t.groupby("outcome")["n"].first().reset_index()
    return wide.merge(n, on="outcome")


def table_productivity(res):
    if res is None or res.empty:
        return pd.DataFrame()
    t = res.copy()
    t["cell"] = [fmt(c, s, p) for c, s, p in
                 zip(t["coef"], t["se"], t["p_value"])]
    t["pct_per_unit"] = [f"{v:.2f}% [{lo:.2f}, {hi:.2f}]" for v, lo, hi in
                         zip(t["pct_change_productivity_per_unit"],
                             t["pct_ci_low"], t["pct_ci_high"])]
    return t.pivot_table(index="exposure", columns="model",
                         values="cell", aggfunc="first").reset_index()


# ================================================================
# 11. FIGURES
# ================================================================
def save_fig(name):
    path = os.path.join(FIG_DIR, name)
    plt.tight_layout()
    plt.savefig(path, dpi=300)
    plt.close()
    return path


def generate_figures(panel, prod_res, scen, health_vars):
    paths = []
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False,
                         "axes.spines.right": False})

    # Fig 1: health indicator trends with inter-state IQR
    hv = [v for v in health_vars if panel[v].notna().sum() > 0]
    if hv:
        n = len(hv)
        fig, axes = plt.subplots(1, n, figsize=(3.6 * n, 3.6),
                                 squeeze=False)
        for ax, v in zip(axes[0], hv):
            g = panel.groupby("year")[v]
            mean, q1, q3 = g.mean(), g.quantile(.25), g.quantile(.75)
            ax.plot(mean.index, mean.values, marker="o", ms=3)
            ax.fill_between(mean.index, q1, q3, alpha=0.2)
            ax.set_title(v.replace("_pct", "").replace("_", " "))
            ax.set_xlabel("Year")
            ax.set_ylabel("Prevalence (%)")
        paths.append(save_fig("fig1_health_trends.png"))

    # Fig 2: productivity and inequality
    if panel["real_gdp_per_job_usd"].notna().any():
        fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
        p = panel.groupby("year")["real_gdp_per_job_usd"].mean().dropna()
        axes[0].plot(p.index, p.values / 1000, marker="o", ms=3)
        axes[0].set_title("Real GDP per job (mean of states)")
        axes[0].set_ylabel("Thousand chained 2017 USD")
        axes[0].set_xlabel("Year")
        gi = panel.groupby("year")["gini"].mean().dropna()
        axes[1].plot(gi.index, gi.values, marker="o", ms=3, color="C3")
        axes[1].set_title("Income inequality (Gini, mean of states)")
        axes[1].set_xlabel("Year")
        paths.append(save_fig("fig2_productivity_inequality.png"))

    # Fig 3: forest plot, % productivity change per 1-unit increase
    if prod_res is not None and not prod_res.empty:
        pr = prod_res[prod_res["model"] == "Primary: contemporaneous"]
        pr = pr.sort_values("pct_change_productivity_per_unit")
        if not pr.empty:
            fig, ax = plt.subplots(figsize=(6.5, 0.7 * len(pr) + 1.8))
            yy = np.arange(len(pr))
            x = pr["pct_change_productivity_per_unit"].values
            ax.errorbar(x, yy, xerr=[x - pr["pct_ci_low"].values,
                                     pr["pct_ci_high"].values - x],
                        fmt="o", capsize=3)
            ax.axvline(0, color="k", lw=0.8, ls="--")
            ax.set_yticks(yy)
            ax.set_yticklabels(pr["exposure"].str.replace("_", " "))
            ax.set_xlabel("% change in real GDP per job per 1-unit "
                          "increase (95% CI)")
            ax.set_title("State and year fixed effects")
            paths.append(save_fig("fig3_forest_productivity.png"))

    # Fig 4: scenario bars (base case)
    if scen is not None and not scen.empty:
        b = scen[scen["scenario"] == "Base case"].dropna(
            subset=["gdp_effect_bn"])
        if not b.empty:
            fig, ax = plt.subplots(figsize=(6.5, 3.6))
            ax.bar(b["indicator"].str.replace("_pct", "")
                   .str.replace("_", " "), b["gdp_effect_bn"])
            ax.axhline(0, color="k", lw=0.8)
            ax.set_ylabel("Illustrative GDP effect (bn 2017 USD)")
            ax.set_title("Base-case scenario (assumption-driven)")
            plt.xticks(rotation=25, ha="right")
            paths.append(save_fig("fig4_scenarios.png"))

    # Fig 5: lifestyle risk vs productivity (pooled; descriptive)
    x = "lifestyle_risk_index" if "lifestyle_risk_index" in panel else None
    if x and panel[[x, "ln_productivity"]].dropna().shape[0] > 30:
        d = panel[[x, "ln_productivity", "year"]].dropna()
        fig, ax = plt.subplots(figsize=(6, 4.5))
        sc = ax.scatter(d[x], d["ln_productivity"], c=d["year"],
                        cmap="viridis", s=12, alpha=0.7)
        b = np.polyfit(d[x], d["ln_productivity"], 1)
        xs = np.linspace(d[x].min(), d[x].max(), 50)
        ax.plot(xs, np.polyval(b, xs), color="k", lw=1)
        plt.colorbar(sc, label="Year")
        ax.set_xlabel("Lifestyle risk index (z-score)")
        ax.set_ylabel("ln(real GDP per job)")
        ax.set_title("Pooled association (descriptive only)")
        paths.append(save_fig("fig5_lifestyle_vs_productivity.png"))
    return paths


# ================================================================
# 12. EXCEL EXPORT
# ================================================================
def export_excel(sheets, figure_paths, base_year):
    with pd.ExcelWriter(OUTPUT_FILE, engine="openpyxl") as writer:
        for name, df in sheets.items():
            if df is None:
                continue
            if not isinstance(df, pd.DataFrame):
                df = pd.DataFrame(df)
            if df.empty and len(df.columns) == 0:
                continue
            df.to_excel(writer, sheet_name=name[:31], index=False)

    wb = load_workbook(OUTPUT_FILE)

    # Scenario formulas: net benefit and benefit-cost ratio
    if "AI_Scenarios" in wb.sheetnames:
        ws = wb["AI_Scenarios"]
        hdr = {c.value: c.column_letter for c in ws[1]}
        need = ["gdp_effect_bn", "programme_cost_bn_usd",
                "net_benefit_bn_usd", "benefit_cost_ratio"]
        if all(k in hdr for k in need):
            for r in range(2, ws.max_row + 1):
                g, c = hdr["gdp_effect_bn"], hdr["programme_cost_bn_usd"]
                ws[f"{hdr['net_benefit_bn_usd']}{r}"] = \
                    f'=IF(ISNUMBER({c}{r}),{g}{r}-{c}{r},"")'
                ws[f"{hdr['benefit_cost_ratio']}{r}"] = \
                    f'=IF(AND(ISNUMBER({c}{r}),{c}{r}<>0),{g}{r}/{c}{r},"")'
                ws[f"{c}{r}"].fill = PatternFill("solid",
                                                 fgColor="DDEBF7")

    if figure_paths:
        ws = wb.create_sheet("Research_Figures")
        ws["A1"] = "Research figures (300 dpi originals in figures folder)"
        ws["A1"].font = Font(bold=True, size=14)
        row = 3
        for p in figure_paths:
            ws.cell(row=row, column=1, value=os.path.basename(p))
            img = XLImage(p)
            ratio = img.height / img.width
            img.width, img.height = 720, int(720 * ratio)
            ws.add_image(img, f"A{row + 1}")
            row += int(img.height / 20) + 4

    rd = wb.create_sheet("Read_Me")
    notes = [
        ["Item", "Explanation"],
        ["Design", "Ecological state-year panel (50 states + DC)"],
        ["Health data", "CDC BRFSS state prevalence (overall population). "
                        "Questions used are listed in CDC_Indicator_Audit."],
        ["Economic data", "FRED state unemployment, state real GDP and "
                          "nonfarm jobs"],
        ["Income/inequality source", INCOME_SOURCE + ". Gini and poverty "
                          "are missing if the source did not provide them "
                          "(see Data_Coverage)."],
        ["Productivity", "Real GDP (chained 2017 USD) per nonfarm job, "
                         "in natural logs"],
        ["Income deflation", f"Real income in {base_year} dollars using "
                             "annual CPI-U"],
        ["Missing 2020", "ACS 1-year 2020 not available on the standard "
                         "API; 2020 income/Gini/poverty are missing"],
        ["Models", "OLS with state and year fixed effects; standard errors "
                   "clustered by state"],
        ["Productivity models", "ln(productivity) ~ health exposure + "
                                "unemployment + Gini. Robustness: lag, "
                                "excl. 2020, excl. DC, first difference"],
        ["Multiple testing", "Benjamini-Hochberg FDR (q-value columns)"],
        ["Scenarios", "Conditional what-ifs: assumed prevalence reduction "
                      "x estimated association x state GDP. Not causal "
                      "and not evidence that AI delivers the reduction."],
        ["Limitations", "Ecological fallacy; BRFSS methodology changes "
                        "(2011 weighting; 2020 pandemic data collection); "
                        "reverse causation; omitted variables; few "
                        "within-state changes in some indicators"],
        ["Verify before use", "CDC_Indicator_Audit, Data_Coverage, "
                              "Model_Status"],
    ]
    for n in notes:
        rd.append(n)

    for ws in wb.worksheets:
        if ws.title == "Research_Figures":
            continue
        ws.freeze_panes = "A2"
        if ws.title != "Read_Me" and ws.max_row > 1:
            ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
            cell.alignment = Alignment(wrap_text=True, vertical="center")
        ws.row_dimensions[1].height = 32
        for col in ws.columns:
            width = 0
            for cell in col[:250]:
                if cell.value is not None:
                    width = max(width, len(str(cell.value)))
            ws.column_dimensions[col[0].column_letter].width = \
                min(max(width + 2, 12), 45)
    rd.column_dimensions["A"].width = 24
    rd.column_dimensions["B"].width = 110
    wb.save(OUTPUT_FILE)


# ================================================================
# 13. MAIN
# ================================================================
def main():
    print("\n" + "=" * 56)
    print("POPULATION HEALTH, INEQUALITY AND PRODUCTIVITY PIPELINE")
    print("=" * 56)

    print("\nSTEP 1: FRED national series")
    fred_raw, fred_annual = get_national_fred()

    print("\nSTEP 2: FRED state series (unemployment, GDP, jobs)")
    unemp = get_state_fred("UR", "state_unemployment_pct",
                           "fred_state_unemployment.csv")
    try:
        gdp = get_state_fred("RGSP", "real_gdp_musd",
                             "fred_state_real_gdp.csv")
        jobs = get_state_fred("NA", "jobs_thousands",
                              "fred_state_jobs.csv")
    except Exception as e:
        print("  State productivity series unavailable:", e)
        gdp = pd.DataFrame(columns=["year", "state", "real_gdp_musd"])
        jobs = pd.DataFrame(columns=["year", "state", "jobs_thousands"])

    print("\nSTEP 3: CDC BRFSS indicators")
    health, cdc_audit, cdc_catalog = get_cdc_health()
    health_vars = [c for c in INDICATOR_SPECS if c in health.columns]

    print("\nSTEP 4: Census ACS (income, Gini, poverty)")
    acs = get_census()

    print("\nSTEP 5: Building panel")
    panel = build_panel(health, unemp, acs, gdp, jobs, fred_annual)
    base_year = panel.attrs.get("cpi_base_year", "base year")
    panel.to_csv(os.path.join(RAW_DIR, "analysis_state_year_panel.csv"),
                 index=False)

    exposures = health_vars + (["lifestyle_risk_index"]
                               if "lifestyle_risk_index" in panel else [])
    core_vars = (health_vars + ["lifestyle_risk_index",
                 "state_unemployment_pct", "income_real_10k", "gini",
                 "poverty_pct", "real_gdp_per_job_usd", "ln_productivity"])
    core_vars = [v for v in core_vars if v in panel.columns
                 and panel[v].notna().any()]

    print("\nSTEP 6: Descriptives and trends")
    desc = descriptive_statistics(panel, core_vars)
    trends = trend_analysis(panel, core_vars)

    print("STEP 7: Correlations")
    corr = correlation_analysis(panel, core_vars)

    print("STEP 8: Determinants of health (fixed effects)")
    det, det_status = determinants_models(panel, health_vars)
    det_lag, det_lag_status = determinants_models(panel, health_vars,
                                                  lagged=True)

    print("STEP 9: Health -> productivity models")
    if panel["ln_productivity"].notna().any():
        prod, prod_status = productivity_models(panel, exposures)
        diag = diagnostics_table(panel, exposures)
    else:
        print("  No state productivity data; skipping")
        prod, prod_status, diag = pd.DataFrame(), pd.DataFrame(), \
            pd.DataFrame()

    vif = vif_table(panel, available(
        panel, ["state_unemployment_pct", "income_real_10k", "gini"]))

    print("STEP 10: National context (exploratory)")
    nat_data, nat_res = national_context(fred_annual, panel, health_vars)

    print("STEP 11: Scenario model")
    scen = build_scenarios(panel, prod, health_vars)

    print("STEP 12: Figures")
    figs = generate_figures(panel, prod, scen, health_vars)

    coverage_cols = [c for c in core_vars if c in panel.columns]
    coverage = (panel.groupby("year")[coverage_cols]
                .agg(lambda s: s.notna().sum()).reset_index())

    print("STEP 13: Excel export")
    t_det = table_determinants(det)
    t_prod = table_productivity(prod)
    sheets = {
        "Table1_Descriptives": desc,
        "Table2_Determinants": t_det,
        "Table3_Productivity": t_prod,
        "Trend_Analysis": trends,
        "Correlations": corr,
        "Determinants_Models": det,
        "Determinants_Lagged": det_lag,
        "Productivity_Models": prod,
        "National_Context": nat_res,
        "AI_Scenarios": scen,
        "VIF": vif,
        "Regression_Diagnostics": diag,
        "Model_Status": pd.concat([det_status, det_lag_status, prod_status],
                                  ignore_index=True),
        "CDC_Indicator_Audit": cdc_audit,
        "Data_Coverage": coverage,
        "Panel_Data": panel,
        "National_Annual": nat_data,
        "CDC_Catalog": cdc_catalog,
        "FRED_National_Raw": fred_raw,
    }
    export_excel(sheets, figs, base_year)

    print("\n" + "=" * 56)
    print("DONE:", os.path.abspath(OUTPUT_FILE))
    print("Figures:", os.path.abspath(FIG_DIR))
    print("=" * 56)
    print("Check first: CDC_Indicator_Audit, Data_Coverage, Model_Status")
    print("Indicators found:", health_vars)
    missing = [c for c in INDICATOR_SPECS if c not in health_vars]
    if missing:
        print("NOT FOUND (inspect CDC_Catalog, adjust INDICATOR_SPECS):",
              missing)
    print("Associations are ecological, not causal; scenario inputs are "
          "assumptions you must cite.")
    return panel


if __name__ == "__main__":
    main()

"""Download the two public cigarette datasets and build real (inflation-adjusted) variables.

1. Baltagi & Levin state panel, 46 US states, 1963-1992 (Baltagi, Econometric Analysis of Panel Data).
2. Stock & Watson state cross-sections, 48 US states, 1985 and 1995 (Introduction to Econometrics, ch. 12).
Both are mirrored in the open Rdatasets collection.
"""
from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
BASE = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master/csv"
SOURCES = {"baltagi_panel.csv": f"{BASE}/Ecdat/Cigar.csv",
           "stock_watson.csv": f"{BASE}/AER/CigarettesSW.csv"}


def fetch(force: bool = False) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    for name, url in SOURCES.items():
        if force or not (RAW / name).exists():
            urllib.request.urlretrieve(url, RAW / name)


def panel() -> pd.DataFrame:
    """Annual state panel, 1963-1992. Prices in cents per pack; sales in packs per person aged 16+."""
    fetch()
    d = pd.read_csv(RAW / "baltagi_panel.csv").drop(columns="rownames")
    d["year"] = 1900 + d["year"]
    deflate = 100 / d["cpi"]  # 1983 = 100
    d["real_price"] = d["price"] * deflate
    d["real_income"] = d["ndi"] * deflate
    d["real_neighbour_min"] = d["pimin"] * deflate
    d["ln_sales"] = np.log(d["sales"])
    d["ln_price"] = np.log(d["real_price"])
    d["ln_income"] = np.log(d["real_income"])
    d["ln_neighbour"] = np.log(d["real_neighbour_min"])
    return d


def cross_sections() -> pd.DataFrame:
    """Stock-Watson 1985 and 1995 cross-sections with real price, income and the two tax instruments."""
    fetch()
    d = pd.read_csv(RAW / "stock_watson.csv").drop(columns="rownames")
    d["real_price"] = d["price"] / d["cpi"]
    d["real_income"] = d["income"] / d["population"] / d["cpi"]
    d["sales_tax"] = (d["taxs"] - d["tax"]) / d["cpi"]   # general sales tax on cigarettes
    d["cig_tax"] = d["tax"] / d["cpi"]                   # cigarette-specific excise taxes
    d["ln_packs"] = np.log(d["packs"])
    d["ln_price"] = np.log(d["real_price"])
    d["ln_income"] = np.log(d["real_income"])
    return d


def long_differences() -> pd.DataFrame:
    """Change from 1985 to 1995 within each state (removes anything fixed about a state)."""
    d = cross_sections().set_index(["state", "year"])
    cols = ["ln_packs", "ln_price", "ln_income", "sales_tax", "cig_tax"]
    diff = d.xs(1995, level="year")[cols] - d.xs(1985, level="year")[cols]
    return diff.add_prefix("d_").reset_index()

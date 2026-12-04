"""Run once for each new WRDS export: python prepare_data.py export.csv"""
import sys
from pathlib import Path

import pandas as pd

DATA = Path(__file__).parent / "data"

# Match product descriptions before falling back to a classification code.
# These shared rules can be reviewed and extended without an API subscription.
PRODUCT_GROUPS = {
    "Gold mining": r"gold mining|exploration.{0,30}gold properties",
    "Oil and gas exploration": r"exploration.{0,35}production of (?:crude )?oil",
    "Semiconductor equipment": r"semiconductor manufacturing equipment",
    "Clinical-stage biotechnology": r"clinical.stage bio(?:pharmaceutical|technology)",
    "Electric utilities": r"generation, transmission.{0,10}distribution of electricity",
    "Grocery retail": r"operates.{0,30}(?:grocery stores|supermarkets)",
    "Passenger airlines": r"passenger air transportation|scheduled air transportation",
    "IT consulting and services": r"information technology consulting|software, consulting, infrastructure",
}


def prepare(source):
    raw = pd.read_csv(source, dtype={k: str for k in ["gvkey", "sic", "gsubind", "tic", "cik"]},
                      low_memory=False)
    # Retain the latest fiscal close when Compustat supplies two in one fiscal year.
    raw = raw.sort_values("datadate").drop_duplicates(["gvkey", "fyear"], keep="last")
    raw = raw.loc[raw.costat.eq("A")].copy()
    if "busdesc" not in raw:
        previous = pd.read_csv(DATA / "companies.csv.gz", dtype=str).set_index("gvkey")
        raw["busdesc"] = raw.gvkey.map(previous.busdesc)
    fields = ["gvkey", "tic", "conm", "busdesc", "gsubind", "sic"]
    companies = raw.groupby("gvkey")[fields[1:]].last().reset_index().fillna("")
    banks = companies.sic.str.match(r"60|63") | companies.gsubind.str.startswith(("4010", "4030"))
    companies = companies.loc[~banks].copy()
    companies["peer_group"] = ""
    for field, prefix in [("sic", "SIC "), ("gsubind", "GICS ")]:
        known = companies[field].ne("")
        companies.loc[known, "peer_group"] = prefix + companies.loc[known, field]
    for category, pattern in PRODUCT_GROUPS.items():
        matches = companies.busdesc.str.contains(pattern, case=False, regex=True)
        companies.loc[matches, "peer_group"] = category
    # Shared enterprise IT services businesses, including IBM's consulting peers.
    it_services = {"IBM", "ACN", "CTSH", "DXC", "KD", "GIB.A", "GIB"}
    companies.loc[companies.tic.isin(it_services), "peer_group"] = "IT consulting and services"

    annual = raw.loc[raw.gvkey.isin(companies.gvkey)].drop(columns=fields[1:])
    DATA.mkdir(exist_ok=True)
    companies.to_csv(DATA / "companies.csv.gz", index=False)
    annual.to_csv(DATA / "fundamentals.csv.gz", index=False)
    print(f"Prepared {len(companies):,} companies and {len(annual):,} annual observations.")


if __name__ == "__main__":
    prepare(sys.argv[1])

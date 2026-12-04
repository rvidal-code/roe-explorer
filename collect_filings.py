"""Run with SEC_CONTACT set locally. Pass tickers for a pilot or --all for full coverage.
Requires pandas and lxml. Completed filings are cached locally for resumable runs.
Use --refresh with tickers or --all to check for newer reports.
"""
import json
import os
import re
import sys
import time
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import pandas as pd
from lxml import html

DATA = Path(__file__).parent / "data"
CACHE = Path.home() / ".cache" / "roe-filings-v2"
gate = threading.Lock()
halt = threading.Event()


def fetch(url):
    with gate:
        if halt.is_set():
            raise RuntimeError("SEC collection paused")
        time.sleep(.18)
    request = Request(url, headers={"User-Agent": "BU ROE Explorer " + os.environ["SEC_CONTACT"]})
    with urlopen(request, timeout=35) as response:
        return response.read()


def business_section(content, form):
    doc = html.fromstring(content, parser=html.HTMLParser(encoding="utf-8"))
    for node in doc.xpath('//script|//style|//*[contains(@style,"display:none")]'):
        node.drop_tree()
    for node in doc.xpath('//div|//p|//tr|//br|//h1|//h2|//h3'):
        node.tail = "\n" + (node.tail or "")
    text = "\n".join(" ".join(t.split()) for t in doc.text_content().splitlines() if t.strip())
    if form == "10-K":
        start, end = r"item\s*1\s*[.:–—-]*\s*business\b", r"item\s*(?:1\s*a|2)\s*[.:–—-]*\s*(?:risk factors|properties)"
    elif form == "20-F":
        start, end = r"item\s*4\s*[.:–—-]*\s*information on the company", r"item\s*(?:4a|5)\s*[.:–—-]*\s*(?:unresolved|operating)"
    else:
        start, end = r"description of (?:the )?business", r"risk factors|dividends and distributions"
    # Ignore short table-of-contents entries and reject unbounded sections.
    candidates = []
    for match in re.finditer(start, text, re.I):
        tail = text[match.end():]
        stop = re.search(r"(?:^|\n)" + end, tail, re.I)
        if stop and 200 < len(tail[:stop.start()].split()) < 50000:
            candidates.append(tail[:stop.start()])
    if not candidates:
        return ""
    sentences = re.split(r"(?<=[.!?])\s+|\n", candidates[-1])
    relevant = [s for s in sentences if re.search(
        r"\b(products?|services?|customers?|segments?|markets?|sales|manufactur\w*|solutions?|platforms?|distribut\w*|operations)\b", s, re.I)
        and not re.search(r"forward.looking|litigation|risk factors|incorporated by reference|founded in|headquartered", s, re.I)]
    return " ".join(dict.fromkeys(relevant))


def latest(cik):
    filings = json.loads(fetch(f"https://data.sec.gov/submissions/CIK{cik:010d}.json"))["filings"]["recent"]
    for i, form in enumerate(filings["form"]):
        if form not in ("10-K", "20-F", "40-F"):
            continue
        accession = filings["accessionNumber"][i].replace("-", "")
        base = f"https://www.sec.gov/Archives/edgar/data/{cik}/{accession}/"
        urls = [base + filings["primaryDocument"][i]]
        if form == "40-F":
            files = json.loads(fetch(base + "index.json"))["directory"]["item"]
            urls += [base + f["name"] for f in files if re.search(r"(aif|ex.?99.?1).*html?$", f["name"], re.I)][:3]
        for url in urls:
            text = business_section(fetch(url), form)
            if len(text.split()) >= 120:
                return dict(source=form, filed=filings["filingDate"][i], url=url, description=text)
        break
    return None


if __name__ == "__main__":
    CACHE.mkdir(parents=True, exist_ok=True)
    companies = pd.read_csv(DATA / "companies.csv.gz", dtype=str)
    annual = pd.read_csv(DATA / "fundamentals.csv.gz", usecols=["gvkey", "cik", "datadate"], dtype=str)
    ids = annual.dropna().sort_values("datadate").drop_duplicates("gvkey", keep="last")
    def collect(row):
        if "--all" not in sys.argv and row.tic not in sys.argv[1:]:
            return
        path = CACHE / (row.gvkey + ".json")
        if not row.cik.isdigit() or not int(row.cik):
            return
        if path.exists() and "--refresh" not in sys.argv:
            return
        try:
            record = latest(int(row.cik))
        except HTTPError as error:
            if error.code in (403, 429):
                halt.set()
                raise
            print(row.tic, error, flush=True)
            return
        except (URLError, TimeoutError, ValueError, OSError) as error:
            print(row.tic, error, flush=True)
            return
        if record:
            temporary = path.with_suffix(".tmp")
            temporary.write_text(json.dumps(record), encoding="utf8")
            temporary.replace(path)
        print(row.tic, record["filed"] if record else "fallback", flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(collect, companies.merge(ids, on="gvkey").itertuples()))

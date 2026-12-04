from pathlib import Path
from runpy import run_path

import altair as alt
import pandas as pd
import streamlit as st

from metrics import UNITS, comparison

st.set_page_config(page_title="Return on Equity Explorer", layout="wide")
DATA = Path(__file__).parent / "data"
FORMULAS = Path(__file__).with_name("metrics.py")


@st.cache_resource
def load(formula_version, data_version):
    # Reuse read-only data across sessions. Viewer edits live in widget state.
    directory = pd.read_csv(DATA / "companies.csv.gz", dtype=str).fillna("").set_index("gvkey")
    profiles = pd.read_csv(DATA / "profiles.csv.gz", dtype=str).fillna("").set_index("gvkey")
    directory = directory.join(profiles)
    raw = pd.read_csv(DATA / "fundamentals.csv.gz", dtype={"gvkey": str})
    # A running Cloud session can retain the previous import after a deployment.
    calculate = run_path(str(FORMULAS))["calculate"]
    return directory.sort_values("conm"), calculate(raw)


st.title("Return on Equity Explorer")
# Include the imported formula code in Streamlit's cache key after deployments.
versions = [(DATA / file).stat().st_mtime_ns for file in ("fundamentals.csv.gz", "companies.csv.gz", "profiles.csv.gz")]
companies, financials = load(FORMULAS.read_bytes(), versions)
labels = {key: f"{name} · {ticker or key}" for key, name, ticker in
          zip(companies.index, companies.conm, companies.tic)}
duplicates = pd.Series(labels).duplicated(keep=False)
for key in duplicates[duplicates].index:
    labels[key] += f" ({key})"
by_label = {label: key for key, label in labels.items()}
ids = list(labels)
selection = st.selectbox("Company name or ticker", list(by_label),
                         index=ids.index("006066") if "006066" in labels else 0)
company = by_label[selection]
row = companies.loc[company]
if row.busdesc:
    st.caption(row.busdesc)


history = financials.loc[financials.gvkey.eq(company)]
first, last = int(history.fyear.min()), int(history.fyear.max())
if first == last:
    years = (first, last)
    st.write(f"Fiscal year {first}")
else:
    end = max(first, min(2025, last))
    years = st.slider("Fiscal years", first, last, (max(first, end - 5), end),
                         key=f"years_{company}")

# Only suggest peers that have at least one observation in the chosen period.
available = set(financials.loc[financials.fyear.between(*years), "gvkey"])
choices = [key for key in ids if key != company and key in available]
@st.cache_resource
def load_peers(version):
    return pd.read_csv(DATA / "competitors.csv.gz", dtype={"gvkey": str, "peer": str}).set_index("gvkey")


matches = load_peers((DATA / "competitors.csv.gz").stat().st_mtime_ns)
groups = {"GICS sub-industry": "gsubind", "SIC industry": "sic"}


def show_source(profile):
    if profile.url:
        st.caption(f"Matching source · [{profile.source} filed {profile.filed}]({profile.url}) "
                   f"· {int(profile.words):,} words analyzed")
    elif int(profile.words):
        st.caption(f"Matching source · Compustat summary · {profile.words} words analyzed")
    else:
        st.caption("No usable description for similarity matching.")


with st.expander("Competitor basket"):
    show_source(row)
    method = st.selectbox("Peer selection", ["Hybrid similarity", *groups, "Custom selection"])
    limit = None
    defaults = []
    ranked = matches.loc[matches.index == company].reset_index(drop=True)
    ranked.index += 1
    ranked.index.name = "Rank"
    ranked = ranked[ranked.peer.isin(choices)]
    if method == "Hybrid similarity":
        limit = st.slider("Number of suggested competitors", 3, 25, 5)
        defaults = ranked.peer.head(limit).tolist()
        st.caption("Review the source dates and product overlap below before using the peer median.")
        if not defaults:
            st.info("No ranked matches available for this period. Select peers manually or choose an industry group.")
    elif method in groups:
        field = groups[method]
        if row[field]:
            st.caption(f"{method} · {row[field]}")
            defaults = [k for k in choices if companies.at[k, field] == row[field]]
        else:
            st.info("This classification is unavailable. Select peers manually or choose another method.")
    key = f"basket_{company}_{years[0]}_{years[1]}_{method}_{limit}"
    if st.button("Reset to default peers"):
        st.session_state[key] = [labels[k] for k in defaults]
    chosen = st.multiselect("Edit competitors", [labels[k] for k in choices],
                            [labels[k] for k in defaults], key=key)
    peers = [by_label[label] for label in chosen]
    if not ranked.empty and st.checkbox("View competitor similarity scores"):
        details = ranked.rename(columns={"tfidf": "TF-IDF", "bert": "Sentence-BERT", "score": "Hybrid"}).copy()
        details.insert(0, "Company", details.peer.map(labels))
        details = details.join(companies[["source", "filed", "words", "url", "busdesc"]], on="peer")
        details["words"] = details.words.astype(int)
        details["url"] = details.url.replace("", None)
        details = details.rename(columns={"gics": "GICS", "source": "Source", "filed": "Filed",
                                          "words": "Words analyzed", "busdesc": "Compustat summary"})
        columns = ["Company", "Hybrid", "TF-IDF", "Sentence-BERT", "GICS", "Source",
                   "Filed", "Words analyzed", "url", "Compustat summary"]
        st.dataframe(details[columns], use_container_width=True,
                     column_config={"url": st.column_config.LinkColumn("Filing", display_text="Open")})
        candidate = st.selectbox("Review a ranked company", ranked.peer.tolist(), format_func=labels.get)
        show_source(companies.loc[candidate])
        st.write(companies.at[candidate, "busdesc"])

edited = " · edited" if set(peers) != set(defaults) else ""
st.caption(f"{method}{edited} · {len(peers)} selected peers")
if method == "Hybrid similarity" and peers:
    st.caption("Suggested peers share wording or business themes and may serve different markets. "
               "Open Competitor basket to review descriptions and edit the comparison.")

methodology, classic, extended, decomposition, analysis, source_tab, credits_tab = st.tabs([
    "Methodology", "3-step DuPont", "5-step DuPont", "Additive ROE (Nissim–Penman)", "Complementary analysis",
    "App Source Code", "Code Sources & Attribution"
])
with methodology:
    st.markdown("""
### What does return on equity tell you?
Return on common equity (ROE) measures how much a company earns on its common shareholders’ investment.
The app divides net income less preferred dividends by average common equity. A rising ROE can reflect
higher earnings, a smaller equity base, or both. The decompositions help identify what changed.

#### Three-step DuPont
**ROE = net profit margin × total asset turnover × equity multiplier**

Net profit margin measures the share of sales earned by common shareholders. Total asset turnover
measures sales relative to average assets. The equity multiplier shows how much in assets the company
supports with each dollar of common equity. Read the factors together. A higher multiplier can sustain
ROE even as margins narrow, while higher turnover can lift ROE through more productive use of assets.

#### Five-step DuPont
**Five-step return = (operating profit margin × total asset turnover − interest expense rate) × equity multiplier × tax retention rate**

The extended analysis explains how borrowing costs and taxes affect profitability. Operating profit margin
uses earnings before interest and taxes (EBIT) divided by sales. The app reconstructs EBIT by adding
interest expense to pretax income, so it includes nonoperating items already in pretax income.
Multiplying this margin by asset turnover gives the return on assets before interest and taxes.

The interest expense rate measures interest relative to average total assets. Subtracting it gives the
pretax return on assets. The equity multiplier expresses that return relative to common equity, and the
tax retention rate applies the share of pretax income left after income taxes. Higher interest expense
can offset the benefit of leverage. A tax benefit can also raise the return even when operating
profitability is unchanged.

The five-step calculation uses pretax income less income taxes. Reported common earnings can differ
because of preferred dividends or other items outside that calculation. The fiscal-year table shows
the difference in percentage points as the **common earnings adjustment**. Adding it to the five-step
return gives the app’s ROE.

#### Additive ROE (Nissim–Penman)
**ROE = return on net operating assets + financial leverage × spread**

Return on net operating assets (RNOA) measures operating profitability. The app adds after-tax net
interest expense back to common earnings and divides by average net operating assets. Net operating
assets equal common equity plus net debt. Here, net debt means current and long-term debt less cash
and short-term investments.

The spread is the difference between RNOA and the after-tax net borrowing cost. Financial leverage
is average net debt divided by average common equity. Multiplying leverage by the spread gives the
financing gain or loss. For a net borrower with positive equity, borrowing raises ROE when operations
earn more than borrowing costs. For a company with net cash and positive equity, leverage is negative,
so the same spread has the opposite effect.

#### How the app selects competitors
The model looks for business sections in SEC annual filings, including Form 10-K Item 1,
Form 20-F Item 4 and Canadian annual information forms filed with Form 40-F. It selects passages
about products, services, customers, markets and operations. When extraction fails or a filing
is unavailable, it uses the Compustat summary. Open Competitor basket to check each source.
The short descriptions displayed in the app come from Compustat.

TF-IDF compares distinctive words and phrases. Sentence-BERT splits longer descriptions into
passages of up to 256 tokens and combines their vectors before comparing firms. Each cosine
similarity contributes 40% of the score. The remaining 20% rewards shared GICS classifications,
with equal credit for sector, industry group, industry and sub-industry. Missing codes earn no
classification credit. These weights are modeling choices. The same rankings apply across years,
so historical comparisons can reflect information published later.

The app saves the closest 25 matches and suggests the highest-ranked firms with observations in the
selected period. Even the closest matches can be weak. Review descriptions in Competitor basket,
edit the selection, or switch to an industry classification. Companies without descriptions can still
be selected manually.

#### Reading the charts
Compare the company with its own history and with peers that sell similar products. Each peer median
requires at least three other companies with data for that metric. The peers contributing to a median
can change across years and factors, so their component medians need not reproduce median ROE.

The app averages opening and closing balances for consecutive years in the same currency. Nissim and
Penman present their identity using beginning balances. Missing interest income is treated as zero in
the additive model. A missing required input or a zero denominator leaves the affected metric blank.

#### Sources
[SEC EDGAR annual filings](https://www.sec.gov/edgar/search/). Individual filing links appear in the competitor basket.

[Sentence Transformers, all-MiniLM-L6-v2 model documentation](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)

Wayne Pinsent, Investopedia. [Decoding DuPont Analysis](https://www.investopedia.com/articles/fundamental-analysis/08/dupont-analysis.asp)

Doron Nissim and Stephen H. Penman, *Review of Accounting Studies*. [Ratio Analysis and Equity Valuation: From Research to Practice](https://business.columbia.edu/sites/default/files-efs/imce-uploads/dnissim/publications/Ratio_analysis_and_equity_valuation_From_research_to_practice.pdf#page=8)

Financial data come from WRDS Compustat North America annual fundamentals.
""")
with decomposition:
    st.markdown("**ROE = RNOA + financial leverage × spread**")
    metric = st.selectbox("Metric", list(UNITS))
    result = comparison(financials, company, peers, years, metric)
    benchmark = "Peer median" if set(peers) == set(defaults) else "Custom peer median"
    company_label = row.tic or row.conm
    bars = result.rename(columns={"Company": company_label, "Peer median": benchmark}).reset_index()
    bars = bars.melt(id_vars=["Fiscal year", "Peer count"], var_name="Series", value_name="Value")
    title = f"{metric} ({years[0]}–{years[1]})"
    chart = alt.Chart(bars).mark_bar().encode(
        x=alt.X("Fiscal year:O", axis=alt.Axis(labelAngle=0)), xOffset="Series:N",
        y=alt.Y("Value:Q", title=f"{metric} ({UNITS[metric]})"),
        color=alt.Color("Series:N", scale=alt.Scale(domain=[company_label, benchmark],
                        range=["#116466", "#ad7b40"]), legend=alt.Legend(title=None, orient="top")),
        tooltip=["Fiscal year:O", "Series:N", alt.Tooltip("Value:Q", format=".2f"), "Peer count:Q"],
    ).properties(height=330, title=alt.TitleParams(title, subtitle=row.conm,
                                                  subtitleColor="#FFFFFF", anchor="start"))
    st.altair_chart(chart, use_container_width=True)
    low = result.index[result["Peer count"] < 3]
    if len(low):
        st.warning("Industry Sample size low, not enough comparable companies. Fiscal years: "
                   + ", ".join(map(str, low)))
    missing = result.index[result.Company.isna()]
    selected = history.loc[history.fyear.between(*years)]
    without_expense = selected.loc[selected.missing_interest_expense]
    if not without_expense.empty:
        for income_missing, rows in without_expense.groupby("missing_interest_income"):
            items = "**interest expense** and **interest income**" if income_missing else "**interest expense**"
            periods = ", ".join(rows.fyear.astype(str))
            st.caption(f"Compustat has no separate {items} data for {company_label} in FY {periods}. "
                       "Without interest expense, the app cannot calculate interest after tax/net debt, "
                       "operating ROA (RNOA), spread, or gain (loss) on financial leverage.")
        if metric in {"Interest after tax/Net debt", "Operating ROA (RNOA)", "Spread",
                      "Gain (loss) on financial leverage"}:
            missing = missing.difference(without_expense.fyear)
    if len(missing):
        st.caption("Company metric unavailable for " + ", ".join(map(str, missing)) + ".")

    with st.expander("ROE decomposition by fiscal year", expanded=True):
        columns = ["Operating ROA (RNOA)", "Financial leverage", "Interest after tax/Net debt",
                   "Spread", "Gain (loss) on financial leverage", "ROE"]
        table = selected.set_index("fyear")[columns]
        table.index.name = "Fiscal year"
        st.dataframe(table.rename(columns={m: f"{m} ({UNITS[m]})" for m in columns}).round(2),
                     use_container_width=True)
    with st.expander("Calculation and peer definitions"):
        st.write("ROE uses common earnings divided by average common equity. The financing "
                 "contribution equals financial leverage × (operating ROA − after-tax net borrowing cost). "
                 "Net debt equals current debt plus long-term debt less cash and short-term investments. "
                 "Net operating assets equal common equity plus net debt in this common-shareholder model.")
        st.write("Operating ROA includes special items and discontinued operations. Its numerator is "
                 "common earnings plus after-tax net interest expense. NOPAT/Sales separately uses operating "
                 "income after depreciation times one minus the effective tax rate. The effective rate is "
                 "total taxes divided by pretax income, including tax benefits.")
        st.write("Returns use opening and closing balances in the same currency and consecutive fiscal years. "
                 "Working capital and net long-term operating assets use closing balances. For companies "
                 "and peers, missing interest income is assumed zero. Other missing required inputs "
                 "and zero denominators produce a blank. A negative net debt balance represents net cash.")
        st.write("The default basket combines business text similarity and GICS overlap. "
                 "Each year's median requires three other companies with that metric. Source: WRDS Compustat North America.")
def render_dupont(units, widget_key):
    factor = st.selectbox("Metric", list(units), key=widget_key)
    values = comparison(financials, company, peers, years, factor)
    plot = values.rename_axis("Fiscal year").reset_index().melt(
        id_vars=["Fiscal year", "Peer count"], var_name="Series", value_name="Value")
    plot["Series"] = plot.Series.replace({"Company": company_label, "Peer median": benchmark})
    st.altair_chart(alt.Chart(plot).mark_bar().encode(
        x=alt.X("Fiscal year:O", axis=alt.Axis(labelAngle=0)), xOffset="Series:N",
        y=alt.Y("Value:Q", title=f"{factor} ({units[factor]})"),
        color=alt.Color("Series:N", scale=alt.Scale(domain=[company_label, benchmark],
                        range=["#116466", "#ad7b40"]), legend=alt.Legend(title=None, orient="top")),
        tooltip=["Fiscal year:O", "Series:N", alt.Tooltip("Value:Q", format=".2f"), "Peer count:Q"]
    ).properties(height=330, title=alt.TitleParams(f"{factor} ({years[0]}–{years[1]})",
                 subtitle=row.conm, subtitleColor="#FFFFFF", anchor="start")), use_container_width=True)
    low = values.index[values["Peer count"] < 3]
    if len(low):
        st.warning("Industry Sample size low, not enough comparable companies. Fiscal years: "
                   + ", ".join(map(str, low)))
    factors = selected.set_index("fyear")[list(units)].rename_axis("Fiscal year")
    st.dataframe(factors.rename(columns={k: f"{k} ({v})" for k, v in units.items()}).round(3),
                 use_container_width=True)
with classic:
    st.markdown("**ROE = net profit margin × total asset turnover × equity multiplier**")
    render_dupont({"Net profit margin": "%", "Total asset turnover": "×", "Equity multiplier": "×", "ROE": "%"},
                  "classic_metric")
with extended:
    st.markdown("**Five-step return = (operating profit margin × total asset turnover − interest expense rate) "
                "× equity multiplier × tax retention rate**")
    st.caption("The common earnings adjustment reconciles the five-step return to reported common earnings "
               "divided by average common equity. Rates are shown as percentages.")
    render_dupont({"Operating profit margin": "%", "Total asset turnover": "×", "Interest expense rate": "%",
                   "Equity multiplier": "×", "Tax retention rate": "%", "Five-step return": "%",
                   "Common earnings adjustment": "pp", "ROE": "%"}, "extended_metric")
with analysis:
    render_analysis = run_path(str(Path(__file__).with_name("analysis_tab.py")))["render_analysis"]
    render_analysis(financials, company, years, row.conm, row.tic)

with source_tab:
    st.header("Full Application Source Code")
    st.markdown("[GitHub Repository](https://github.com/rvidal-code/roe-explorer) · Private repository")
    st.write("Browse the files running this version of ROE Explorer. Start with metrics.py to trace a financial ratio.")
    # Only display project code. Keep datasets and local settings out of the viewer.
    files = {
        "app.py": "Dashboard, company selection and peer comparisons",
        "metrics.py": "Financial ratios and ROE decompositions",
        "analysis_tab.py": "ROE bridge and complementary charts",
        "prepare_data.py": "Compustat data preparation",
        "collect_filings.py": "Business descriptions from SEC filings",
        "prepare_peers.py": "Competitor scoring and ranking",
        "requirements.txt": "Streamlit app dependencies",
    }
    filename = st.selectbox("Source file", list(files))
    st.caption(files[filename])
    code = Path(__file__).with_name(filename).read_text(encoding="utf-8")
    st.code(code, language="python" if filename.endswith(".py") else "text", line_numbers=True)

with credits_tab:
    st.header("Code Sources & Attribution")
    st.markdown("""
### 1. AI Assistance

**OpenAI ChatGPT and Codex** helped develop and debug the Python code, implement the ROE formulas, build the charts and prepare competitor rankings. The [AC420 example app](https://ac420example.streamlit.app/) provided the format for these two documentation tabs.

### 2. Open-Source Libraries & Documentation

- [Streamlit](https://docs.streamlit.io/) provides the tabs, filters and editable competitor basket.
- [pandas](https://pandas.pydata.org/docs/) organizes annual statements, aligns fiscal years and calculates ratios and peer medians.
- [Altair](https://altair-viz.github.io/) draws the comparison charts and ROE bridge.
- [lxml](https://lxml.de/) reads filing HTML. [scikit-learn](https://scikit-learn.org/stable/) and [NumPy](https://numpy.org/doc/) support TF-IDF and similarity calculations.
- [Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers/) and [ONNX Runtime](https://onnxruntime.ai/docs/) run the [Sentence Transformers all-MiniLM-L6-v2 model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) to compare business descriptions. The app loads rankings calculated in advance.

### 3. Mathematical & Financial References

- **Three-step and five-step DuPont.** Wayne Pinsent, [Decoding DuPont Analysis](https://www.investopedia.com/articles/fundamental-analysis/08/dupont-analysis.asp), Investopedia.
- **Additive ROE.** Doron Nissim and Stephen H. Penman, [Ratio Analysis and Equity Valuation: From Research to Practice](https://business.columbia.edu/sites/default/files-efs/imce-uploads/dnissim/publications/Ratio_analysis_and_equity_valuation_From_research_to_practice.pdf), *Review of Accounting Studies* (2001).

The Methodology tab explains how the app applies these frameworks to the available financial statement items.

### 4. Data Sources

- **S&P Global Compustat North America**, accessed through Boston University via [WRDS](https://wrds.wharton.upenn.edu/), supplies annual fundamentals, company summaries and industry classifications.
- **[SEC EDGAR](https://www.sec.gov/edgar/search/)** supplies business descriptions from annual filings. The competitor basket identifies the source used for each match.
""")

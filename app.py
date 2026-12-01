from pathlib import Path
from runpy import run_path

import altair as alt
import pandas as pd
import streamlit as st

from analysis_tab import render_analysis
from metrics import UNITS, comparison

st.set_page_config(page_title="Return on Equity Explorer", layout="wide")
DATA = Path(__file__).parent / "data"
FORMULAS = Path(__file__).with_name("metrics.py")


@st.cache_resource
def load(formula_version):
    # Reuse read-only data across sessions. Viewer edits live in widget state.
    directory = pd.read_csv(DATA / "companies.csv.gz", dtype=str).fillna("").set_index("gvkey")
    raw = pd.read_csv(DATA / "fundamentals.csv.gz", dtype={"gvkey": str})
    # A running Cloud session can retain the previous import after a deployment.
    calculate = run_path(str(FORMULAS))["calculate"]
    return directory.sort_values("conm"), calculate(raw)


st.title("Return on Equity Explorer")
# Include the imported formula code in Streamlit's cache key after deployments.
companies, financials = load(FORMULAS.read_bytes())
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
defaults = [key for key in choices if row.peer_group and companies.at[key, "peer_group"] == row.peer_group]
with st.expander(f"Competitor basket · {row.peer_group or 'Unclassified'}"):
    key = f"basket_{company}_{years[0]}_{years[1]}"
    if st.button("Reset to default peers"):
        st.session_state[key] = [labels[k] for k in defaults]
    chosen = st.multiselect("Edit competitors", [labels[k] for k in choices],
                            [labels[k] for k in defaults], key=key)
    peers = [by_label[label] for label in chosen]

methodology, decomposition, classic, extended, analysis = st.tabs([
    "Methodology", "Additive ROE (Nissim–Penman)", "3-step DuPont", "5-step DuPont", "Complementary analysis"
])
with methodology:
    st.markdown("""
### What does return on equity tell you?
Return on common equity (ROE) measures how much a company earns on its common shareholders’ investment.
The app divides net income less preferred dividends by average common equity. A rising ROE can reflect
higher earnings, a smaller equity base, or both. The decompositions help identify what changed.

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

#### Reading the charts
Compare the company with its own history and with peers that sell similar products. Each peer median
requires at least three other companies with data for that metric. The peers contributing to a median
can change across years and factors, so their component medians need not reproduce median ROE.

The app averages opening and closing balances for consecutive years in the same currency. Nissim and
Penman present their identity using beginning balances. Missing interest income is treated as zero in
the additive model. A missing required input or a zero denominator leaves the affected metric blank.

#### Sources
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
        st.write("Default groups use product-description rules, then GICS sub-industry or SIC. "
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
    render_analysis(financials, company, peers, years, row.conm)

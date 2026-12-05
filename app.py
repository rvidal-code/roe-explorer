from pathlib import Path
from runpy import run_path

import altair as alt
import pandas as pd
import streamlit as st

from metrics import comparison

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
        limit = st.slider("Number of suggested competitors", 1, 25, 5)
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

methodology, classic, extended, analysis, source_tab, credits_tab = st.tabs([
    "Methodology", "3-step DuPont", "5-step DuPont", "Complementary analysis",
    "App Source Code", "Code Sources & Attribution"
])
with methodology:
    st.header("Return on Equity (ROE)")
    st.latex(r"ROE = \frac{\text{Net Income} - \text{Preferred Dividends}}{\text{Average Book Value of Common Shareholders' Equity}}")
    st.write("ROE is a measure of a company's ability to generate returns from equity capital. "
             "An increase in ROE is typically seen as a good thing. However, there could be several factors influencing these results. "
             "To further understand this, we use ROE decomposition.")

    # Both methods use the same turnover and equity multiplier formulas.
    turnover = r"\text{Total Asset Turnover} = \frac{\text{Sales}}{\text{Average Total Assets}}"
    multiplier = r"\text{Equity Multiplier} = \frac{\text{Average Total Assets}}{\text{Average Common Shareholders' Equity}}"

    st.header("Three-Step DuPont")
    st.latex(r"ROE = \text{Net Profit Margin} \times \text{Total Asset Turnover} \times \text{Equity Multiplier}")
    st.write("Net profit margin measures the proportion of sales attributable to common shareholders as earnings.")
    st.latex(r"\text{Net Profit Margin} = \frac{\text{Net Income} - \text{Preferred Dividends}}{\text{Sales}}")
    st.write("Asset turnover measures the firm's ability to generate sales from its assets.")
    st.latex(turnover)
    st.write("The equity multiplier measures leverage by showing how much a firm holds in assets for every dollar of shareholders' equity.")
    st.latex(multiplier)
    st.write("Together, these allow an analyst to better visualize where movements in ROE are coming from.")

    st.header("Five-Step DuPont")
    st.latex(r"""
    \begin{aligned}
    \text{Five-Step Return} ={}& (\text{Operating Profit Margin} \times \text{Total Asset Turnover}\\
    &- \text{Interest Expense Rate})\\
    &\times \text{Equity Multiplier} \times \text{Tax Retention Rate}
    \end{aligned}
    """)
    st.write("Operating profit margin is simply EBIT divided by sales.")
    st.latex(r"\text{Operating Profit Margin} = \frac{\text{EBIT}}{\text{Sales}}")
    st.write("Asset turnover is calculated the same way as in the three-step decomposition.")
    st.latex(turnover)
    st.write("The interest expense rate measures interest expense relative to total assets. "
             "Subtracting it from EBIT relative to total assets gives us EBT relative to total assets.")
    st.latex(r"\text{Interest Expense Rate} = \frac{\text{Interest Expense}}{\text{Average Total Assets}}")
    st.write("The equity multiplier is also calculated the same way.")
    st.latex(multiplier)
    st.write("The tax retention rate accounts for the proportion of EBT left after taxes.")
    st.latex(r"\text{Tax Retention Rate} = 1 - \frac{\text{Income Tax Expense}}{\text{EBT}}")
    st.write("Since the five-step calculation uses pretax income less income taxes, reported common earnings can differ "
             "due to preferred dividends or other items outside that calculation. "
             "The calculation tables below the graphs show this adjustment difference.")

    st.header("Hybrid Similarity Competitor Selection")
    st.write("We scraped the business description sections in SEC annual filings. If a suitable filing was unavailable, "
             "we reverted to the Compustat summary (the short descriptions displayed above are from Compustat).")
    st.write("Once this information was gathered, TF-IDF was used to compare distinctive words and phrases. "
             "Sentence-BERT splits longer descriptions into passages of up to 256 tokens and combines their vectors before comparing firms.")
    st.write("Using the cosine similarity of both approaches and an additional weighting for the GICS classification, "
             "we give each competitor a score based on the following formula.")
    st.latex(r"""
    \boxed{\begin{aligned}
    \text{Similarity Score} ={}& 0.4 \times \text{TF-IDF Cosine Similarity}\\
    &+ 0.4 \times \text{Sentence-BERT Cosine Similarity}\\
    &+ 0.2 \times \text{GICS Similarity}
    \end{aligned}}
    """)
    st.write("GICS similarity is calculated by giving equal weight to each matching classification level "
             "(sector, industry group, industry and sub-industry).")
    st.write("The companies with the highest scores are then selected as competitors. "
             "However, since this method has its limitations, the viewer can manually edit the competitor basket.")

    st.subheader("References")
    st.markdown("""
- Wayne Pinsent, [Decoding DuPont Analysis](https://www.investopedia.com/articles/fundamental-analysis/08/dupont-analysis.asp), Investopedia.
- S&P Global Compustat North America annual fundamentals, accessed through [WRDS](https://wrds.wharton.upenn.edu/).
- [SEC EDGAR annual filings](https://www.sec.gov/edgar/search/).
- Sentence Transformers, [all-MiniLM-L6-v2 model documentation](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).
""")

company_label = row.tic or row.conm
benchmark = "Peer median" if set(peers) == set(defaults) else "Custom peer median"
selected = history.loc[history.fyear.between(*years)]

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
    render_analysis(financials, company, years, row.conm)

with source_tab:
    st.header("Full Application Source Code")
    st.markdown("[GitHub Repository](https://github.com/rvidal-code/roe-explorer) · Private repository")
    st.write("Browse the files running this version of ROE Explorer. Start with metrics.py to trace a financial ratio.")
    # Only display project code. Keep datasets and local settings out of the viewer.
    files = {
        "app.py": "Dashboard, company selection and peer comparisons",
        "metrics.py": "Financial ratios and ROE decompositions",
        "analysis_tab.py": "Capital structure, earnings and shareholder distributions",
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

**OpenAI ChatGPT and Codex** helped develop the Python code.

### 2. Open-Source Libraries & Documentation

- [Streamlit](https://docs.streamlit.io/) provides the tabs, filters and editable competitor basket.
- [pandas](https://pandas.pydata.org/docs/) organizes annual statements, aligns fiscal years and calculates ratios and peer medians.
- [Altair](https://altair-viz.github.io/) draws the DuPont and complementary analysis charts.
- [lxml](https://lxml.de/) reads filing HTML. [scikit-learn](https://scikit-learn.org/stable/) and [NumPy](https://numpy.org/doc/) support TF-IDF and similarity calculations.
- [Hugging Face Tokenizers](https://huggingface.co/docs/tokenizers/) and [ONNX Runtime](https://onnxruntime.ai/docs/) run the [Sentence Transformers all-MiniLM-L6-v2 model](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) to compare business descriptions. The app loads rankings calculated in advance.

### 3. Mathematical & Financial References

- **Three-step and five-step DuPont.** Wayne Pinsent, [Decoding DuPont Analysis](https://www.investopedia.com/articles/fundamental-analysis/08/dupont-analysis.asp), Investopedia.

### 4. Data Sources

- **S&P Global Compustat North America**, accessed through Boston University via [WRDS](https://wrds.wharton.upenn.edu/), supplies annual fundamentals, company summaries, and industry classifications.
- **[SEC EDGAR](https://www.sec.gov/edgar/search/)** supplies business descriptions from annual filings. The competitor basket identifies the source used for each match.
""")

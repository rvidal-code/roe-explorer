import altair as alt
import pandas as pd
import streamlit as st

from metrics import comparison


def render_analysis(data, company, peers, years, name):
    history = data.loc[data.gvkey.eq(company) & data.fyear.between(*years)].set_index("fyear")
    history = history.reindex(range(years[0], years[1] + 1))
    period = f"{years[0]}–{years[1]}"

    def bars(title, values, unit, actual=None):
        plot = values.rename_axis("FY").reset_index().melt("FY", var_name="Series", value_name="Value")
        tooltip = ["FY:O", "Series:N", alt.Tooltip("Value:Q", format=",.2f")]
        if actual is not None:
            amounts = actual.rename_axis("FY").reset_index().melt("FY", var_name="Series", value_name="Amount")
            plot = plot.merge(amounts, on=["FY", "Series"])
            tooltip.append(alt.Tooltip("Amount:Q", title="Reported amount (millions)", format=",.2f"))
        if plot.Value.notna().any():
            st.altair_chart(alt.Chart(plot).mark_bar().encode(
                x=alt.X("FY:O", axis=alt.Axis(labelAngle=0)), xOffset="Series:N",
                y=alt.Y("Value:Q", title=unit), color=alt.Color("Series:N", legend=alt.Legend(title=None)),
                tooltip=tooltip).properties(title=alt.TitleParams(f"{title} ({period})", subtitle=name, subtitleColor="#FFFFFF")),
                use_container_width=True)
        else:
            st.caption(f"{title} is unavailable for {period}.")

    st.subheader("What changed ROE?")
    components = ["ROE", "Operating ROA (RNOA)", "Gain (loss) on financial leverage"]
    start, end = history.iloc[0], history.iloc[-1]
    if years[0] < years[1] and history.iloc[[0, -1]][components].notna().all().all():
        change = end[components[1]] - start[components[1]]
        middle = start.ROE + change
        steps = [str(years[0]), "Change in RNOA", "Change in leverage gain", str(years[1])]
        bridge = pd.DataFrame({"Step": steps, "Start": [0, start.ROE, middle, 0],
                               "End": [start.ROE, middle, end.ROE, end.ROE]})
        bridge["Contribution"] = bridge.End - bridge.Start
        st.altair_chart(alt.Chart(bridge).mark_bar().encode(
            x=alt.X("Step:N", sort=steps, axis=alt.Axis(labelAngle=0, title=None)),
            y=alt.Y("Start:Q", title="ROE (%)"), y2="End:Q",
            color=alt.condition("datum.Contribution < 0", alt.value("#ad7b40"), alt.value("#116466")),
            tooltip=["Step", alt.Tooltip("Contribution:Q", format=".2f")]).properties(
                title=alt.TitleParams(f"ROE change ({period})", subtitle=name, subtitleColor="#FFFFFF")), use_container_width=True)
    else:
        st.caption("Choose two different endpoint years with complete ROE decompositions.")

    st.subheader("Operating margin and asset turnover")
    st.caption("Operating margin includes special items. Margin × turnover equals operating ROA.")
    for metric, unit in [("Operating margin (%)", "%"), ("Sales/Net operating assets", "×")]:
        compared = comparison(data, company, peers, years, metric)
        bars(metric, compared[["Company", "Peer median"]], unit)

    st.subheader("Buybacks and share count")
    bars("Split-adjusted shares outstanding", history[["Adjusted shares"]], "Million shares")
    # Keep monetary comparisons in a single reporting currency.
    for currency, rows in history.groupby("Currency"):
        unit = f"{currency} millions"
        bars("Common stock transactions", rows[["Common repurchases", "Common issuance"]], unit)
        bars("Common and preferred stock transactions", rows[["Total repurchases", "Total issuance"]], unit)
        st.subheader(f"Earnings and equity · {currency}")
        amounts = rows[["Common earnings", "Average common equity"]]
        if rows.index[0] == years[0] and amounts.iloc[0].gt(0).all():
            bars("Earnings and equity", 100 * amounts / amounts.iloc[0], "Starting year = 100", amounts)
        else:
            bars("Earnings and equity", amounts, unit)
        flagged = rows.index[rows["Average common equity"].le(0) | rows["Equity / assets"].between(0, .05)]
        if len(flagged):
            st.warning("Average common equity was nonpositive or at most 5% of average assets in "
                       + ", ".join(map(str, flagged)) + ". A small denominator can magnify ROE.")
        st.subheader(f"Cash generation and shareholder payouts · {currency}")
        bars("Free cash flow and shareholder payouts",
             rows[["Free cash flow", "Total repurchases", "Total dividends"]], unit)
    st.caption("Free cash flow is operating cash flow less capital expenditures. Dividends use "
               "Compustat total dividends (DVT). Blank observations indicate unavailable data.")

import altair as alt
import streamlit as st
import pandas as pd


def render_analysis(data, company, years, name, ticker=None):
    history = data.loc[data.gvkey.eq(company) & data.fyear.between(*years)].set_index("fyear")
    history = history.reindex(range(years[0], years[1] + 1))
    period = f"{years[0]}–{years[1]}"

    def bars(title, columns, explanation, unit=None, stacked=False):
        # Keep monetary amounts in their reporting currency.
        groups = [(unit, history)] if unit else history.groupby("Currency")
        for currency, rows in groups:
            values = rows[columns]
            if stacked:
                # A missing component would make the stack look like a smaller total.
                values = values.dropna()
            if not values.notna().any().any():
                st.caption(f"{title} is unavailable for {period} ({currency}).")
                continue
            axis = unit or f"{currency} millions"
            plot = values.rename_axis("Fiscal year").reset_index().melt(
                "Fiscal year", var_name="Series", value_name="Value")
            chart = alt.Chart(plot).mark_bar().encode(
                x=alt.X("Fiscal year:O", axis=alt.Axis(labelAngle=0),
                        scale=alt.Scale(domain=history.index.tolist())),
                y=alt.Y("Value:Q", title=axis, stack="zero" if stacked else None),
                color=alt.Color("Series:N", scale=alt.Scale(domain=columns,
                    range=["#168782", "#c58b45", "#718fc7"][:len(columns)]),
                    legend=alt.Legend(title=None, orient="top") if len(columns) > 1 else None),
                tooltip=["Fiscal year:O", "Series:N", alt.Tooltip("Value:Q", title=axis, format=",.2f")])
            if not stacked and len(columns) > 1:
                chart = chart.encode(xOffset=alt.XOffset("Series:N", sort=columns))
            heading = alt.TitleParams(f"{title} ({period})", subtitle=name, subtitleColor="#FFFFFF", anchor="start")
            st.altair_chart(chart.properties(title=heading, height=300), use_container_width=True)
        st.caption(explanation)

    with st.expander("What changed ROE?", expanded=True):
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
                x=alt.X("Step:N", sort=steps, axis=alt.Axis(
                    labelAngle=0, title=None, labelLimit=0, labelOverlap=False,
                    labelExpr="datum.label === 'Change in leverage gain' ? ['Change in', 'leverage gain'] : datum.label")),
                y=alt.Y("Start:Q", title="ROE (%)"), y2="End:Q",
                color=alt.condition("datum.Contribution < 0", alt.value("#ad7b40"), alt.value("#116466")),
                tooltip=["Step", alt.Tooltip("Contribution:Q", format=".2f")]).properties(
                    title=alt.TitleParams(f"ROE change ({period})", subtitle=name, subtitleColor="#FFFFFF")), use_container_width=True)
            st.caption("The middle bars show how much operating returns and the financing gain or loss "
                       "each contributed to the change in ROE, in percentage points.")
        elif years[0] == years[1]:
            st.caption("Choose two different years to see the ROE bridge.")
        else:
            # Only the first and last years are needed for the bridge.
            endpoints = history.iloc[[0, -1]]
            missing = endpoints.index[endpoints["missing_interest_expense"].eq(True).fillna(False)]
            if len(missing):
                dates = " and ".join(map(str, missing))
                reason = f"Compustat has no separate interest expense for {ticker or name} in {dates}."
            else:
                reason = f"{ticker or name} needs a complete additive ROE decomposition in both years."
            st.caption(f"Bridge data unavailable for the selected years. {reason}")

    with st.expander("Capital structure and financing"):
        bars("Debt and equity financing", ["Debt share", "Equity share"],
             "Each share uses year-end debt plus common book equity as the denominator. "
             "Years with negative equity or incomplete balances are omitted.", "% of book capital", True)
        bars("Debt, cash and common equity", ["Debt", "Cash and short-term investments", "Common equity"],
             "Subtract cash and short-term investments from debt to see how much net debt supports equity. "
             "These are closing balances. Additive ROE uses average balances.")
        bars("Debt maturity", ["Current debt", "Long-term debt"],
             "A larger current portion means more debt comes due in the near term.", stacked=True)
        bars("Estimated cost of debt", ["Cost of debt"],
             "Interest expense divided by average total debt estimates the pretax cost of borrowing. "
             "Large changes in borrowing during the year can affect the estimate.", "%")
        bars("Interest coverage", ["Interest coverage"],
             "Compustat EBIT divided by interest expense measures how many times earnings cover interest. "
             "Coverage below one means earnings fall short. The ratio requires positive interest expense.", "Times")

    with st.expander("Earnings and potential distortions"):
        bars("Net income and average common equity", ["Net income", "Average common equity"],
             "A shrinking equity base can lift ROE even when earnings are flat. ROE also deducts preferred dividends from net income.")
        flagged = history.index[history["Average common equity"].le(0) | history["Equity / assets"].between(0, .05)]
        if len(flagged):
            st.warning("Average common equity was nonpositive or at most 5% of average assets in "
                       + ", ".join(map(str, flagged)) + ". ROE can be unusually large or change sign.")
        bars("Special items / sales", ["Special items / sales"],
             "Positive values indicate net gains and negative values indicate net charges. Check whether these items recur.", "%")
        bars("Operating cash flow and net income", ["Operating cash flow", "Net income"],
             "Persistent differences can reflect working capital changes or noncash expenses. Review these before extrapolating earnings.")
        bars("Cash / total assets", ["Cash / total assets"],
             "Cash includes short-term investments. A large cash balance can lower total asset turnover even when operating efficiency is stable.", "%")

    with st.expander("Shareholder distributions"):
        bars("Split-adjusted shares outstanding", ["Adjusted shares"],
             "A falling share count can indicate net buybacks. Employee awards or new issuance can offset repurchases.", "Million shares")
        bars("Share repurchases and issuance", ["Total repurchases", "Total issuance"],
             "These cash flows include common and preferred stock. Compare them with the share count to assess dilution.")
        bars("Cash dividends, repurchases and free cash flow", ["Cash dividends", "Total repurchases", "Free cash flow"],
             "Compare dividends paid plus repurchases with operating cash flow less capital expenditures. "
             "If payouts exceed free cash flow, the company must draw on cash or other funding sources.")

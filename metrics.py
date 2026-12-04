import pandas as pd

UNITS = {
    "ROE": "%", "Gain (loss) on financial leverage": "pp", "Operating ROA (RNOA)": "%",
    "Spread": "pp", "NOPAT/Sales": "%", "Interest after tax/Net debt": "%",
    "NWC/Sales": "%", "NLTA/Sales": "%", "Financial leverage": "×",
    "Sales/Net operating assets": "×",
}


def calculate(frame):
    a = frame.sort_values(["gvkey", "fyear"]).copy()
    # Zero is a valid numerator. A zero or unavailable denominator gives a blank.
    def divide(numerator, denominator):
        # Monetary fields have four decimal places. Ignore floating-point dust at zero.
        return numerator / denominator.where(denominator.abs().gt(1e-9))

    groups = a.groupby("gvkey")
    gap = a.fyear - groups.fyear.shift()
    comparable = gap.eq(1) & a.curcd.eq(groups.curcd.shift())
    def average(balance):
        opening = balance.groupby(a.gvkey).shift()
        return ((opening + balance) / 2).where(comparable)

    net_debt = a.dlc + a.dltt - a.che
    nwc = a.act - a.che - a.lct + a.dlc
    assets = a.ceq + net_debt
    equity, debt, noa = average(a.ceq), average(net_debt), average(assets)
    # A reported zero preferred balance supports zero dividends when dividends are blank.
    dividends = a.dvp.fillna(a.pstk.where(a.pstk.eq(0)))
    earnings = a.ni - dividends
    after_tax = 1 - divide(a.txt, a.pi)
    # Assume zero only for missing interest income; preserve missing expense.
    cost = (a.xint - a.idit.fillna(0)) * after_tax
    # Residual operating earnings include special items and discontinued operations.
    roa = divide(earnings + cost, noa)
    nbc = divide(cost, debt)
    leverage = divide(debt, equity)
    spread = roa - nbc
    out = a[["gvkey", "fyear"]].copy()
    out["missing_interest_expense"] = a.xint.isna()
    out["missing_interest_income"] = a.idit.isna()
    out["ROE"] = 100 * divide(earnings, equity)
    # Use the same average balances in all three factors so their product equals ROE.
    total_assets = average(a["at"])
    out["Net profit margin"] = 100 * divide(earnings, a.sale)
    out["Total asset turnover"] = divide(a.sale, total_assets)
    out["Equity multiplier"] = divide(total_assets, equity)
    # Reconstruct EBIT on the same pretax basis as the interest and tax terms.
    out["Operating profit margin"] = 100 * divide(a.pi + a.xint, a.sale)
    out["Interest expense rate"] = 100 * divide(a.xint, total_assets)
    out["Tax retention rate"] = 100 * after_tax
    pretax_return = out["Operating profit margin"] * out["Total asset turnover"] - out["Interest expense rate"]
    out["Five-step return"] = pretax_return * out["Equity multiplier"] * after_tax
    out["Common earnings adjustment"] = out["ROE"] - out["Five-step return"]
    out["Gain (loss) on financial leverage"] = 100 * leverage * spread
    out["Operating ROA (RNOA)"] = 100 * roa
    out["Spread"] = 100 * spread
    out["NOPAT/Sales"] = 100 * divide(a.oiadp * after_tax, a.sale)
    out["Interest after tax/Net debt"] = 100 * nbc
    out["NWC/Sales"] = 100 * divide(nwc, a.sale)
    out["NLTA/Sales"] = 100 * divide(assets - nwc, a.sale)
    out["Financial leverage"] = leverage
    out["Sales/Net operating assets"] = divide(a.sale, noa)
    out["Operating margin (%)"] = 100 * divide(earnings + cost, a.sale)
    out["Common earnings"] = earnings
    out["Average common equity"] = equity
    out["Equity / assets"] = divide(equity, total_assets)
    out["Currency"] = a.curcd
    out["Adjusted shares"] = a.csho * a.ajex.where(a.ajex.gt(0))
    out["Common repurchases"] = a.prstkcc.fillna(a.prstkc - a.prstkpc)
    out["Common issuance"] = a.scstkc
    out["Total repurchases"] = a.prstkc.fillna(a.prstkcc + a.prstkpc)
    out["Total issuance"] = a.sstk
    out["Free cash flow"] = a.oancf - a.capx
    # Compare year-end book financing. Negative equity makes percentage shares misleading.
    gross = a.dlc + a.dltt
    capital = (gross + a.ceq).where(gross.ge(0) & a.ceq.ge(0))
    out["Debt share"] = 100 * divide(gross, capital)
    out["Equity share"] = 100 * divide(a.ceq, capital)
    out["Debt"] = gross
    out["Common equity"] = a.ceq
    out["Cash and short-term investments"] = a.che
    out["Current debt"] = a.dlc
    out["Long-term debt"] = a.dltt
    out["Cost of debt"] = 100 * divide(a.xint, average(gross))
    out["Interest coverage"] = divide(a.ebit, a.xint.where(a.xint.gt(0)))
    out["Net income"] = a.ni
    out["Operating cash flow"] = a.oancf
    out["Special items / sales"] = 100 * divide(a.spi, a.sale)
    out["Cash / total assets"] = 100 * divide(a.che, a["at"])
    out["Cash dividends"] = a.dv
    return out


def comparison(data, company, peers, years, metric):
    subset = data[data.fyear.between(*years)]
    result = pd.DataFrame(index=pd.Index(range(years[0], years[1] + 1), name="Fiscal year"))
    result["Company"] = subset.loc[subset.gvkey.eq(company)].set_index("fyear")[metric]
    peer_data = subset.loc[subset.gvkey.isin(set(peers) - {company})]
    stats = peer_data.groupby("fyear")[metric].agg(["count", "median"])
    result["Peer count"] = stats["count"].reindex(result.index, fill_value=0)
    result["Peer median"] = stats["median"].where(stats["count"].ge(3))
    return result

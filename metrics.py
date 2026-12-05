import pandas as pd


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

    equity = average(a.ceq)
    # A reported zero preferred balance supports zero dividends when dividends are blank.
    dividends = a.dvp.fillna(a.pstk.where(a.pstk.eq(0)))
    earnings = a.ni - dividends
    after_tax = 1 - divide(a.txt, a.pi)
    out = a[["gvkey", "fyear"]].copy()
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
    result["Peer median"] = stats["median"]
    return result

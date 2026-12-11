"""Conservative equity valuation of the two model's top improvement candidates."""

from statistics import mean, median

import pandas as pd

from cash_flow_valuation import ANNUAL_FIELDS, PARAMETERS, TAX_RATE, available_years, classification_reason, finite
from market_config import MARKET_EXCHANGES, cn_report_deadline
from stock_selection import HORIZONS, candidate_pool, ranked
from us_valuation import _quarter_key


MARGIN = 'margin_of_safety'
MARGIN_PARAMETERS = {
    'version': 'margin_of_safety_v1',
    'discount_rate': 0.10,
    'cash_reserve_months': {'conservative': 2, 'base': 1},
    'forecast_years': 5,
    'minimum_sales_growth': -0.05,
    'base_max_sales_growth': 0.03,
    'annual_history_years': 6,
}
BALANCE_FIELDS = (*ANNUAL_FIELDS['balance-sheet-statement'], 'netReceivables', 'inventory',
                  'accountPayables', 'propertyPlantEquipmentNet')


def two_shortlist(two_data, signal_date):
    same_day = two_data.loc[two_data['date'].eq(signal_date) & two_data['up_down'].map(finite)].dropna(subset=['symbol'])
    if same_day.empty or same_day['symbol'].duplicated().any():
        raise ValueError(f'{signal_date} 的 two 候选缺失或股票代码重复')
    return candidate_pool(same_day, 'improvement').reset_index(drop=True)


def local_history(data_dir, market, symbols):
    tables = {}
    for kind, fields in (('income', ('revenue',)), ('balance', BALANCE_FIELDS)):
        parts = []
        for exchange in MARKET_EXCHANGES[market]:
            path = data_dir / exchange / f'{kind}_{exchange.lower()}.csv'
            for chunk in pd.read_csv(path, usecols=['symbol', 'endDate', *fields], chunksize=100_000):
                parts.append(chunk.loc[chunk['symbol'].isin(symbols)])
        frames = pd.concat(parts, ignore_index=True).drop_duplicates(['symbol', 'endDate'])
        tables[kind] = {symbol: rows.set_index('endDate') for symbol, rows in frames.groupby('symbol')}
    return tables


def recent_revenue(income, cutoff, market, period_quarters):
    if income is None:
        return None
    rows = income.loc[income.index <= cutoff, 'revenue'].sort_index(ascending=False)
    if market == 'EU' and period_quarters not in (1, 2):
        return None
    width = 12 // (3 * period_quarters)
    recent = rows.iloc[:width + 1]
    periods = [int(day) // 10000 * 4 + (int(day) % 10000 // 100 - 1) // 3 for day in recent.index]
    if (len(recent) != width + 1 or recent.index[0] != cutoff
            or any(a - b != period_quarters for a, b in zip(periods, periods[1:]))
            or not all(finite(value) and value > 0 for value in recent)):
        return None
    return float(recent.iloc[:width].sum())


def cash_claims(balance, sales, months):
    debt, cash, minority, preferred = (balance[field] for field in ANNUAL_FIELDS['balance-sheet-statement'])
    if not all(finite(value) and value >= 0 for value in (debt, cash)):
        return None
    minority = max(0.0, minority) if finite(minority) else 0.0
    preferred = max(0.0, preferred) if finite(preferred) else 0.0
    excess_cash = max(0.0, cash - sales * months / 12)
    return debt + minority + preferred - excess_cash


def operating_value(sales, growth, margin, maintenance_ratio, working_capital_ratio, fixed_capital_ratio):
    rate = MARGIN_PARAMETERS['discount_rate']
    years = MARGIN_PARAMETERS['forecast_years']
    discounted = 0.0
    for year in range(1, years + 1):
        change = sales * growth
        sales += change
        ebit = sales * margin
        maintenance_cash_flow = ebit - max(0, ebit) * TAX_RATE - sales * maintenance_ratio
        # Declining sales can release working capital during the forecast, with no terminal release.
        investment = change * working_capital_ratio + max(0, change) * fixed_capital_ratio
        discounted += (maintenance_cash_flow - investment) / (1 + rate) ** year
    return discounted + maintenance_cash_flow / rate / (1 + rate) ** years


def value_candidate(row, entry, history, market, signal_date, verified):
    reason = classification_reason(entry.get('sector'), entry.get('industry'))
    if reason:
        return {'exclusion': reason}
    rate_field = {'US': 'usd_rate', 'EU': 'eur_rate'}.get(market)
    currency = 'CNY' if market == 'CN' else verified.get('reported_currency')
    fx = 1.0 if market == 'CN' else verified.get(rate_field)
    if not all(finite(value) and value > 0 for value in (fx, row.market_cap, row.close)):
        return {'exclusion': 'invalid_price_market_cap_or_fx'}

    income, cash, balance = (available_years(entry['statements'][kind], signal_date, market) for kind in ANNUAL_FIELDS)
    dates = sorted(income.keys() & cash.keys() & balance.keys(), reverse=True)[:MARGIN_PARAMETERS['annual_history_years']]
    if (len(dates) < 3 or max(max(table) for table in (income, cash, balance)) != dates[0]
            or (pd.Timestamp(str(signal_date)) - pd.Timestamp(str(dates[0]))).days > PARAMETERS['max_latest_fiscal_age_days']):
        return {'exclusion': 'insufficient_disclosed_annual_history'}
    for position, (newer, older) in enumerate(zip(dates, dates[1:]), 1):
        gap = (pd.Timestamp(str(newer)) - pd.Timestamp(str(older))).days
        if not 350 <= gap <= 380:
            dates = dates[:position]
            break
    if len(dates) < 3:
        return {'exclusion': 'nonconsecutive_annual_history'}
    years = []
    for day in dates:
        inc, flow, assets = (table[day][0] for table in (income, cash, balance))
        if any(report['reportedCurrency'] != currency for report in (inc, flow, assets)):
            return {'exclusion': 'reporting_currency_mismatch'}
        sales, ebit = inc['revenue'], inc['operatingIncome']
        da, capex = flow['depreciationAndAmortization'], flow['capitalExpenditure']
        if not all(finite(value) for value in (sales, ebit, da, capex)) or sales <= 0 or da < 0 or capex > 0:
            return {'exclusion': 'invalid_annual_operating_data'}
        years.append((sales, ebit / sales, da / sales, -capex / sales))

    local_balance = history['balance'].get(row.symbol)
    local_income = history['income'].get(row.symbol)
    last_annual_quarter = _quarter_key(dates[0])
    cutoff = verified.get('endDate', 0)
    if market == 'CN' and local_balance is not None:
        periods = local_balance.index.to_series()
        cutoff = max(periods.loc[cn_report_deadline(periods).lt(signal_date)], default=0)
    latest_balance = balance[dates[0]][0]
    balance_date = dates[0]
    if local_balance is not None and cutoff > last_annual_quarter and cutoff in local_balance.index:
        interim = local_balance.loc[cutoff].to_dict()
        if cash_claims(interim, years[0][0], 0) is not None:
            latest_balance, balance_date = interim, cutoff

    annual_sales, margins, da_ratios, capex_ratios = zip(*years)
    recent_sales = recent_revenue(local_income, cutoff, market, verified.get('latest_period_quarters', 1))
    sales = recent_sales if recent_sales is not None and cutoff >= last_annual_quarter else annual_sales[0]
    wc_ratios, fixed_ratios = [], []
    if local_balance is not None:
        for day, annual_revenue in zip(dates, annual_sales):
            key = _quarter_key(day)
            if key not in local_balance.index:
                continue
            accounts = local_balance.loc[key].to_dict()
            receivables, inventory, payables, fixed_assets = (accounts[field] for field in BALANCE_FIELDS[-4:])
            if all(finite(value) and value >= 0 for value in (receivables, inventory, payables)):
                wc_ratios.append(max(0.0, receivables + inventory - payables) / annual_revenue)
            if finite(fixed_assets) and fixed_assets >= 0:
                fixed_ratios.append(fixed_assets / annual_revenue)
    if min(len(wc_ratios), len(fixed_ratios)) < 2:
        return {'exclusion': 'insufficient_operating_balance_history'}

    recent_margin = mean(margins[:2])
    base_margin = mean((median(margins), recent_margin))
    conservative_margin = min(base_margin, recent_margin, float(pd.Series(margins).quantile(0.25)))
    trend_years = min(3, len(annual_sales) - 1)
    trend_days = (pd.Timestamp(str(dates[0])) - pd.Timestamp(str(dates[trend_years]))).days
    sales_trend = (annual_sales[0] / annual_sales[trend_years]) ** (365.25 / trend_days) - 1
    if recent_sales is not None and cutoff > last_annual_quarter:
        sales_trend = min(sales_trend, recent_sales / annual_sales[0] - 1)
    base_growth = max(MARGIN_PARAMETERS['minimum_sales_growth'],
                      min(MARGIN_PARAMETERS['base_max_sales_growth'], sales_trend))
    conservative_growth = min(0.0, base_growth)
    base_maintenance = max(0.0, median(capex_ratios) - median(da_ratios))
    conservative_maintenance = max(base_maintenance, mean(capex_ratios) - median(da_ratios))
    wc_ratio, fixed_ratio = median(wc_ratios), median(fixed_ratios)
    base_claims = cash_claims(latest_balance, sales, MARGIN_PARAMETERS['cash_reserve_months']['base'])
    conservative_claims = cash_claims(latest_balance, sales, MARGIN_PARAMETERS['cash_reserve_months']['conservative'])
    if base_claims is None or conservative_claims is None:
        return {'exclusion': 'invalid_net_claims'}

    base_ev = operating_value(sales, base_growth, base_margin, base_maintenance, wc_ratio, fixed_ratio)
    conservative_ev = operating_value(sales, conservative_growth, conservative_margin, conservative_maintenance,
                                      0.0, fixed_ratio)
    shares = row.market_cap / row.close
    base_value = max(0.0, (base_ev - base_claims) * fx / shares)
    conservative_value = max(0.0, min(base_value, (conservative_ev - conservative_claims) * fx / shares))
    target_ev = row.market_cap / fx + conservative_claims
    no_margin_ev = operating_value(sales, conservative_growth, 0.0, conservative_maintenance, 0.0, fixed_ratio)
    margin_slope = operating_value(sales, conservative_growth, 1.0, conservative_maintenance,
                                   0.0, fixed_ratio) - no_margin_ev
    hurdle = (target_ev - no_margin_ev) / margin_slope
    if hurdle < 0:
        hurdle *= 1 - TAX_RATE
    return {MARGIN: 1 - row.close / conservative_value if conservative_value > 0 else None,
            'conservative_value': conservative_value, 'base_value': base_value, 'implied_operating_margin': hurdle,
            'revenue_run_rate': sales, 'conservative_margin': conservative_margin, 'base_margin': base_margin,
            'conservative_growth': conservative_growth, 'base_growth': base_growth,
            'conservative_net_maintenance_ratio': conservative_maintenance, 'base_net_maintenance_ratio': base_maintenance,
            'working_capital_ratio': wc_ratio, 'fixed_capital_ratio': fixed_ratio,
            'balance_date': balance_date, 'conservative_net_claims': conservative_claims * fx,
            'annual_history': len(years), 'latest_annual_date': dates[0],
            'estimated_disclosure': any(table[day][2] for table in (income, cash, balance) for day in dates)
            or bool(verified.get('disclosure_date_estimated')) or (market == 'CN' and cutoff > last_annual_quarter),
            'exclusion': None if conservative_value > 0 else 'nonpositive_conservative_equity_value'}


def rank_shortlist(shortlist, entries, history, market, signal_date, audit):
    verified = {row['symbol']: row for row in (audit or {}).get('rows', [])}
    rows = []
    for rank, row in enumerate(shortlist.itertuples(index=False), 1):
        values = value_candidate(row, entries[row.symbol], history, market, signal_date, verified.get(row.symbol, {}))
        rows.append({'symbol': row.symbol, 'date': signal_date, 'two_rank': rank, 'close': row.close,
                     'market_cap': row.market_cap, MARGIN: None, 'conservative_value': None,
                     'base_value': None, 'implied_operating_margin': None, **values})
    ranking = ranked(pd.DataFrame(rows), MARGIN).reset_index(drop=True)
    priced = ranking[MARGIN].notna()
    ranking['valuation_rank'] = pd.Series(range(1, int(priced.sum()) + 1), dtype='Int64')
    best = ranking.loc[priced, ['symbol', MARGIN]].head(len(HORIZONS))
    picks = dict(zip(reversed(HORIZONS), best.itertuples(index=False, name=None)))
    signals = []
    for horizon in HORIZONS:
        symbol, score = picks.get(horizon, (None, None))
        signals.append({'market': market, 'date': signal_date, 'strategy': MARGIN, 'horizon': horizon,
                        'symbol': symbol, MARGIN: score, 'universe': len(ranking), 'pool_size': int(priced.sum())})
    return ranking, signals

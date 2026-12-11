"""Annual free cash flow valuation for ordinary operating companies."""

import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta

import pandas as pd

from market_config import MARKET_EXCHANGES
from quant_runtime import ROOT, write_json
from us_valuation import API_WORKERS, _fmp, _iso, _ymd


FCFF_YIELD = 'fcff_yield'
VALUATION_METHODS = ('buffett', FCFF_YIELD)
MODEL_VERSION = 'annual_fcff_v1'
TAX_RATE = 0.25
ANNUAL_FIELDS = {
    'income-statement': ('operatingIncome', 'revenue'),
    'cash-flow-statement': ('depreciationAndAmortization', 'capitalExpenditure', 'changeInWorkingCapital'),
    'balance-sheet-statement': ('totalDebt', 'cashAndShortTermInvestments', 'minorityInterest', 'preferredStock'),
}
META_FIELDS = ('symbol', 'date', 'period', 'reportedCurrency', 'filingDate', 'acceptedDate')
FINANCIAL_INDUSTRY = re.compile(r'bank|insurance|asset management|capital markets|credit services|mortgage|\breits?\b', re.I)
PARAMETERS = {'version': MODEL_VERSION, 'tax_rate': TAX_RATE, 'fiscal_years': 3,
              'max_latest_fiscal_age_days': 550, 'min_ev_to_market_cap': 0.1,
              'filing_lag_days_cn_eu': 120,
              'scenarios': {'bear': [-0.05, 0.12, 0.00], 'base': [0.02, 0.10, 0.02], 'bull': [0.05, 0.08, 0.03]}}


def annual_source(market, symbols, data_dir=ROOT / 'data'):
    """Reuse the current FMP response for one day and checkpoint successful batches."""
    cache_path = data_dir / f'{market.lower()}_{MODEL_VERSION}_inputs.json'
    today = date.today().isoformat()
    try:
        cache = json.loads(cache_path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        cache = {}
    inputs = cache['inputs'] if cache.get('fetched_on') == today else {}
    missing = sorted(set(symbols) - inputs.keys())
    if not missing:
        return {symbol: inputs[symbol] for symbol in sorted(symbols)}

    with ThreadPoolExecutor(max_workers=API_WORKERS) as pool:
        profiles = {}
        for rows in pool.map(lambda exchange: _fmp('company-screener', exchange=exchange, limit=10000),
                             MARKET_EXCHANGES[market]):
            profiles.update({row['symbol']: row for row in rows if row.get('symbol') in symbols})

        def fetch(symbol):
            profile = profiles.get(symbol, {})
            if not profile.get('sector') or not profile.get('industry'):
                profile = next((row for row in _fmp('profile', symbol=symbol) if row.get('symbol') == symbol), {})
            sector, industry = profile.get('sector'), profile.get('industry')
            entry = {'sector': sector, 'industry': industry}
            if classification_reason(sector, industry) is None:
                entry['statements'] = {endpoint: [{field: row.get(field) for field in (*META_FIELDS, *fields)}
                                                 for row in _fmp(endpoint, symbol=symbol, period='annual', limit=6)
                                                 if row.get('symbol') == symbol]
                                       for endpoint, fields in ANNUAL_FIELDS.items()}
            return entry

        for start in range(0, len(missing), 100):
            batch = missing[start:start + 100]
            inputs.update(zip(batch, pool.map(fetch, batch)))
            write_json(cache_path, {'fetched_on': today, 'inputs': inputs})
            print(f'[{market} {MODEL_VERSION}] FMP 年报 {start + len(batch)}/{len(missing)}', flush=True)
    return {symbol: inputs[symbol] for symbol in sorted(symbols)}


def classification_reason(sector, industry):
    if not sector or not industry:
        return 'unclassified_sector'
    if sector.casefold() in ('financial services', 'financials') or FINANCIAL_INDUSTRY.search(industry):
        return 'financial_or_reit'
    return None


def available_years(rows, signal_date, market):
    available = {}
    for row in rows:
        end = _ymd(row['date'])
        if row['period'] != 'FY' or not 0 < end < signal_date:
            continue
        disclosed = max(_ymd(row['filingDate']), _ymd(row['acceptedDate']))
        estimated = disclosed <= end
        if estimated and market in ('CN', 'EU'):
            disclosed = _ymd(date.fromisoformat(_iso(end)) + timedelta(days=PARAMETERS['filing_lag_days_cn_eu']))
        if end < disclosed < signal_date:
            available.setdefault(end, (row, disclosed, estimated))
    return available


def finite(value):
    return isinstance(value, (float, int)) and math.isfinite(value)


def annual_valuation(entry, signal_date, market, market_cap, currency, fx_rate):
    reason = classification_reason(entry.get('sector'), entry.get('industry'))
    if reason:
        return {}, reason
    if not finite(fx_rate) or fx_rate <= 0 or not finite(market_cap) or market_cap <= 0:
        return {}, 'invalid_market_cap_or_fx'
    tables = {endpoint: available_years(entry['statements'][endpoint], signal_date, market)
              for endpoint in ANNUAL_FIELDS}
    dates = sorted(set.intersection(*(set(table) for table in tables.values())), reverse=True)
    years = PARAMETERS['fiscal_years']
    if len(dates) < years or any(max(table) > dates[0] for table in tables.values()):
        return {}, 'incomplete_disclosed_fiscal_years'
    dates = dates[:years]
    dates_iso = [date.fromisoformat(_iso(day)) for day in dates]
    if (date.fromisoformat(_iso(signal_date)) - dates_iso[0]).days > PARAMETERS['max_latest_fiscal_age_days']:
        return {}, 'stale_fiscal_year'
    if any(not 350 <= (newer - older).days <= 380 for newer, older in zip(dates_iso, dates_iso[1:])):
        return {}, 'nonconsecutive_fiscal_years'
    annual = []
    for day in dates:
        reports = [table[day] for table in tables.values()]
        if any(row['reportedCurrency'] != currency for row, _, _ in reports):
            return {}, 'reporting_currency_mismatch'
        income, cash, balance = (row for row, _, _ in reports)
        ebit, revenue = income['operatingIncome'], income['revenue']
        da, capex, working_capital = (cash[field] for field in ANNUAL_FIELDS['cash-flow-statement'])
        if not all(finite(value) for value in (ebit, revenue, da, capex, working_capital)):
            return {}, 'missing_cash_flow_components'
        if revenue <= 0 or da < 0 or capex > 0:
            return {}, 'invalid_cash_flow_components'
        fcff = ebit - max(ebit, 0) * TAX_RATE + da + capex + working_capital
        annual.append({'end_date': day, 'disclosed_date': max(disclosed for _, disclosed, _ in reports),
                       'estimated_disclosure': any(estimated for _, _, estimated in reports),
                       'revenue': revenue, 'ebit': ebit, 'depreciation': da, 'capex': capex,
                       'working_capital_cash_flow': working_capital, 'fcff': fcff})

    balance = tables['balance-sheet-statement'][dates[0]][0]
    debt, cash, minority, preferred = (balance[field] for field in ANNUAL_FIELDS['balance-sheet-statement'])
    minority = 0 if minority is None else minority
    preferred = 0 if preferred is None else preferred
    if not all(finite(value) for value in (debt, cash, minority, preferred)) or min(debt, cash, preferred) < 0:
        return {}, 'invalid_enterprise_value_components'
    claims = (debt + minority + preferred - cash) * fx_rate
    enterprise_value = market_cap + claims
    if not finite(enterprise_value) or enterprise_value <= market_cap * PARAMETERS['min_ev_to_market_cap']:
        return {}, 'nonpositive_or_small_enterprise_value'
    normalized_fcff = sorted(row['fcff'] for row in annual)[years // 2] * fx_rate
    return {FCFF_YIELD: normalized_fcff / enterprise_value, 'normalized_fcff': normalized_fcff,
            'enterprise_value': enterprise_value, 'net_claims': claims, 'reporting_currency': currency,
            'reporting_fx': fx_rate, 'annual_debt': debt, 'annual_cash': cash, 'annual_minority': minority,
            'annual_preferred': preferred, 'annual_periods': annual}, None


def valuation_inputs(scores, market, signal_date, audit, data_dir=ROOT / 'data', *, source=None):
    inputs = annual_source(market, set(scores['symbol']), data_dir) if source is None else source
    verified = {row['symbol']: row for row in (audit or {}).get('rows', [])}
    rate_field = {'US': 'usd_rate', 'EU': 'eur_rate'}.get(market)
    rows = []
    for row in scores[['symbol', 'market_cap']].itertuples(index=False):
        source = verified.get(row.symbol, {})
        currency, rate = ('CNY', 1.0) if market == 'CN' else (
            source.get('reported_currency'), source.get(rate_field))
        entry = inputs[row.symbol]
        values, reason = annual_valuation(entry, signal_date, market, row.market_cap, currency, rate)
        rows.append({'symbol': row.symbol, 'sector': entry['sector'], 'industry': entry['industry'],
                     FCFF_YIELD: None, 'valuation_exclusion': reason, **values})
    return pd.DataFrame(rows, columns=['symbol', 'sector', 'industry', 'valuation_exclusion', FCFF_YIELD,
                                       'normalized_fcff', 'enterprise_value', 'net_claims', 'reporting_currency',
                                       'reporting_fx', 'annual_debt', 'annual_cash', 'annual_minority',
                                       'annual_preferred', 'annual_periods'])


def discounted_enterprise_value(fcff, growth, discount, terminal_growth):
    forecast = [fcff * (1 + growth) ** year for year in range(1, 6)]
    terminal = forecast[-1] * (1 + terminal_growth) / (discount - terminal_growth)
    return sum(value / (1 + discount) ** year for year, value in enumerate(forecast, 1)) + terminal / (1 + discount) ** 5


def scenario_values(fcff, net_claims, market_cap, price):
    if fcff <= 0:
        return {}
    shares = market_cap / price
    values = {name: max(0, (discounted_enterprise_value(fcff, *params) - net_claims) / shares)
              for name, params in PARAMETERS['scenarios'].items()}
    target = market_cap + net_claims
    lower, upper = -0.50, 0.50
    _, discount, terminal_growth = PARAMETERS['scenarios']['base']
    implied = None
    if (discounted_enterprise_value(fcff, lower, discount, terminal_growth)
            <= target <= discounted_enterprise_value(fcff, upper, discount, terminal_growth)):
        for _ in range(40):
            mid = (lower + upper) / 2
            if discounted_enterprise_value(fcff, mid, discount, terminal_growth) < target:
                lower = mid
            else:
                upper = mid
        implied = (lower + upper) / 2
    return {**{f'{name}_value_per_share': value for name, value in values.items()},
            'base_margin_of_safety': 1 - price / values['base'] if values['base'] > 0 else None,
            'implied_five_year_fcff_growth': implied}

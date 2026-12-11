"""Build checked trade-date valuation inputs for the US and European stock pools."""

import csv
import hashlib
import io
import json
import math
import re
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from functools import partial
from pathlib import Path
from urllib.parse import urlencode

import numpy as np
import pandas as pd
import requests

from quant_runtime import ROOT, write_json
from market_config import MARKET_EXCHANGES


QUOTE_CURRENCIES = {'US': 'USD', 'EU': 'EUR'}
EU_SUFFIX_EXCHANGES = {
    '.PA': 'PAR', '.DE': 'XETRA', '.F': 'FSX', '.L': 'LSE',
    '.ST': 'STO', '.WA': 'WSE', '.SW': 'SIX', '.OL': 'OSL',
}
EU_QUOTE_CURRENCIES = {
    'PAR': ('EUR',), 'XETRA': ('EUR',), 'FSX': ('EUR',), 'LSE': ('EUR', 'GBP', 'GBp', 'GBX'),
    'STO': ('SEK',), 'WSE': ('PLN',), 'SIX': ('CHF',), 'OSL': ('NOK',),
}
QUOTE_SUBUNITS = {'GBp': ('GBP', 0.01), 'GBX': ('GBP', 0.01)}
DIRECTORY_URL = 'https://www.nasdaqtrader.com/dynamic/SymDir/'
STATEMENTS = {
    'income': ('income-statement', ('grossProfit', 'weightedAverageShsOut')),
    'balance': ('balance-sheet-statement', (
        'totalAssets', 'totalStockholdersEquity', 'totalCurrentAssets', 'totalLiabilities',
        'minorityInterest', 'preferredStock', 'totalLiabilitiesAndTotalEquity',
    )),
    'cashflow': ('cash-flow-statement', ('freeCashFlow',)),
}
API_WORKERS = 24
CACHE_BATCH_SIZE = 250
COMMON_STOCK = re.compile(r'\b(?:common (?:stock|shares?)|ordinary shares?|capital stock|shares of beneficial interest)\b', re.I)
OTHER_SECURITY = re.compile(
    r'\b(?:AD[RS]s?|deposit[ao]ry\s+(?:shares?|receipts?)|warrants?|rights?|units?|'
    r'preferred|preference|fund|notes?|debentures?)\b', re.I,
)
SHARE_CLASS = re.compile(r'\bclass [A-Z]\b', re.I)
SNAPSHOT_COLUMNS = ('symbol', 'date', 'endDate', 'close', 'market_cap', 'totalAssets',
                    'grossProfit', 'median_gp', 'equity', 'ncav')


_THREAD = threading.local()


def _session():
    # 每个线程复用一条 keep-alive 连接（2026-12-01）：urlopen 每次请求都重新握手 TLS，
    # FMP 单次延迟 ~1.1s；复用连接后 ~0.34s，24 线程吞吐 17/s -> 39/s。
    session = getattr(_THREAD, 'session', None)
    if session is None:
        session = _THREAD.session = requests.Session()
    return session


class _RateLimiter:
    """所有线程共享的匀速限流：两次请求至少间隔 1/rate 秒。"""

    def __init__(self, per_second):
        self.interval = 1.0 / per_second
        self.lock = threading.Lock()
        self.next_slot = 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            slot = max(now, self.next_slot)
            self.next_slot = slot + self.interval
        if slot > now:
            time.sleep(slot - now)


# FMP 按分钟限流（不回 Retry-After 头）；复用连接后 24 线程能打到 ~50/s，会撞 429。
# 40/s ≈ 2400/min，给每分钟 3000 次的额度留余量。
FMP_LIMITER = _RateLimiter(40)


def _download(url, source, limiter=None):
    attempts = 6
    for attempt in range(attempts):
        if limiter is not None:
            limiter.wait()
        try:
            response = _session().get(url, timeout=25)
        except (requests.ConnectionError, requests.Timeout) as error:
            if attempt == attempts - 1:
                raise RuntimeError(f'{source} 请求失败 ({type(error).__name__})') from None
            delay = 2 ** attempt
        else:
            if response.ok:
                return response.content
            code = response.status_code
            if code == 404 and source != 'Nasdaq Trader':
                return b'[]'
            if code not in (429, 500, 502, 503, 504) or attempt == attempts - 1:
                raise RuntimeError(f'{source} HTTP {code}') from None
            retry_after = response.headers.get('Retry-After', '')
            # 429 是分钟窗口满了：退避 2,4,8,16,32s（总计 >60s，能跨过一个窗口）
            delay = min(int(retry_after), 60) if retry_after.isdigit() else 2 ** (attempt + 1)
        time.sleep(delay)


def _fmp(endpoint, **params):
    from config_local import FMP_TOKEN

    url = 'https://financialmodelingprep.com/stable/' + endpoint + '?' + urlencode(
        {**params, 'apikey': FMP_TOKEN},
    )
    result = json.loads(_download(url, f'FMP {endpoint}', FMP_LIMITER), parse_constant=lambda _: None)
    if not isinstance(result, list):
        raise RuntimeError(f'FMP {endpoint} 返回了非列表响应')
    return result


def _symbol(value):
    return value.strip().upper().replace('.', '-').replace('/', '-')


def security_directory(nasdaq_text, other_text):
    securities = {}
    for directory, other in ((nasdaq_text, False), (other_text, True)):
        reader = csv.DictReader(io.StringIO(directory), delimiter='|')
        symbol_key = 'ACT Symbol' if other else 'Symbol'
        if not {symbol_key, 'Security Name', 'ETF', 'Test Issue'}.issubset(reader.fieldnames or []):
            raise ValueError('Nasdaq Trader 证券目录字段不完整')
        for row in reader:
            if row[symbol_key].startswith('File Creation Time:'):
                break
            if other and row['Exchange'] not in ('A', 'N', 'P'):
                continue
            name = row['Security Name']
            description = name.split(' - ', 1)[-1]
            if row['Test Issue'] != 'N':
                status = 'test_issue'
            elif row['ETF'] != 'N':
                status = 'etf'
            elif OTHER_SECURITY.search(description) or not COMMON_STOCK.search(description):
                status = 'non_common_security'
            else:
                status = 'common_stock'
            for field in (symbol_key, 'CQS Symbol') if other else (symbol_key,):
                ticker = _symbol(row[field] or '')
                if ticker:
                    securities[ticker] = (status, name)
        else:
            raise ValueError('Nasdaq Trader 证券目录缺少文件结束标记')
    return securities


def recent_prices(data_dir, target_date=None, *, market='US', check_days=0):
    if check_days < 0:
        raise ValueError('check_days must be non-negative')
    date_count = check_days + 2
    columns = ['symbol', 'date', 'close', 'volume']
    venues = []
    for exchange in MARKET_EXCHANGES[market]:
        venue = None
        path = data_dir / exchange / f'daily_{exchange.lower()}.csv'
        for chunk in pd.read_csv(path, usecols=columns, converters={'symbol': str}, chunksize=250_000):
            chunk = chunk.loc[chunk['symbol'].ne('') & chunk['date'].notna()]
            if target_date is not None:
                chunk = chunk.loc[chunk['date'].le(target_date)]
            if chunk.empty:
                continue
            dates = sorted(chunk['date'].unique())[-date_count:]
            trimmed = chunk.loc[chunk['date'].isin(dates)]
            venue = trimmed if venue is None else pd.concat([venue, trimmed], ignore_index=True)
            dates = sorted(venue['date'].unique())[-date_count:]
            venue = venue.loc[venue['date'].isin(dates)]
        if venue is not None:
            venues.append(venue.assign(exchange=exchange))
    if not venues:
        raise ValueError(f'{market} 日线缺少目标交易日及上一交易日')
    recent = pd.concat(venues, ignore_index=True)
    dates = sorted(recent['date'].unique())[-date_count:]
    if len(dates) != date_count or (target_date is not None and dates[-1] != target_date):
        raise ValueError(f'{market} 日线缺少目标交易日及上一交易日')
    prior_date, trade_date = dates[:2]
    recent = recent.drop_duplicates(['symbol', 'date'], keep='last')
    latest = recent.loc[recent['date'].eq(trade_date)].set_index('symbol')
    if market == 'EU':
        earlier = recent.loc[recent['date'].lt(trade_date)]
        venue_dates = earlier.groupby('exchange')['date'].max()
        previous = earlier.loc[earlier['date'].eq(earlier['exchange'].map(venue_dates))].set_index('symbol')
        latest['prior_date'] = latest['exchange'].map(venue_dates)
    else:
        previous = recent.loc[recent['date'].eq(prior_date)].set_index('symbol')
    latest['prior_close'] = previous['close']
    return int(trade_date), int(prior_date), latest.drop(columns='exchange')


def _ymd(value):
    try:
        return int(date.fromisoformat(str(value)[:10]).strftime('%Y%m%d'))
    except ValueError:
        return 0


def _iso(value):
    return date.fromisoformat(str(value)).isoformat()


def _quarter_key(report_date):
    timestamp = pd.Timestamp(str(report_date))
    quarter_end = pd.offsets.QuarterEnd().rollback(timestamp)
    return int(quarter_end.strftime('%Y%m%d'))


def _local_statements(symbols, paths, exchanges):
    frames = []
    for exchange in exchanges:
        for kind, (_, fields) in STATEMENTS.items():
            path = paths[exchange, kind]
            frame = pd.read_csv(path, usecols=['symbol', 'endDate', *fields], converters={'symbol': str})
            frame = frame.loc[frame['symbol'].isin(symbols)]
            frames.append((kind, frame))
    local = {}
    fingerprints = {}
    for kind in STATEMENTS:
        frame = pd.concat([frame for name, frame in frames if name == kind], ignore_index=True)
        frame = frame.drop_duplicates(['symbol', 'endDate'], keep='last')
        ordered = frame.sort_values(['symbol', 'endDate'])
        latest = ordered.groupby('symbol', sort=False).tail(8)
        counts = latest.groupby('symbol').size()
        hashes = pd.util.hash_pandas_object(latest, index=False)
        fingerprints[kind] = hashes.groupby(latest['symbol']).agg(
            lambda values: hashlib.sha256(values.to_numpy().tobytes()).hexdigest(),
        ).loc[counts.ge(4)]
        local[kind] = latest.set_index(['symbol', 'endDate']).to_dict('index')
    complete = pd.DataFrame(fingerprints).dropna()
    return local, {symbol: ''.join(parts) for symbol, *parts in complete.itertuples(name=None)}


def _remote_inputs(symbol, *, market='US'):
    profiles = _fmp('profile', symbol=symbol)
    profile = next((row for row in profiles if row.get('symbol') == symbol), {})
    if not profile:
        return {'reason': 'missing_security_profile'}
    if profile.get('isAdr') is True:
        return {'reason': 'depositary_receipt'}
    if profile.get('isEtf') is True or profile.get('isFund') is True:
        return {'reason': 'non_common_security'}
    if any(profile.get(field) is not False for field in ('isAdr', 'isEtf', 'isFund')):
        return {'reason': 'unknown_security_type'}
    if profile.get('isActivelyTrading') is not True:
        return {'reason': 'inactive_security'}
    listing_currency = profile.get('currency')
    expected = EU_SUFFIX_EXCHANGES.get('.' + symbol.rsplit('.', 1)[-1]) if market == 'EU' else None
    allowed = EU_QUOTE_CURRENCIES.get(expected, (QUOTE_CURRENCIES[market],))
    if listing_currency not in allowed:
        return {'reason': 'unsupported_quote_currency'}
    metadata = {}
    if market == 'EU':
        if expected is None or profile.get('exchange') != expected:
            return {'reason': 'unexpected_exchange'}
        name = profile.get('companyName') or ''
        if OTHER_SECURITY.search(name):
            return {'reason': 'non_common_security'}
        isin = profile.get('isin') or ''
        if not re.fullmatch(r'[A-Z]{2}[A-Z0-9]{9}[0-9]', isin):
            return {'reason': 'missing_isin'}
        metadata = {'isin': isin, 'exchange': expected, 'name': name, 'listing_currency': listing_currency}
    statements = {}
    for kind, (endpoint, fields) in STATEMENTS.items():
        values = _fmp(endpoint, symbol=symbol, period='quarter', limit=7)
        columns = ('symbol', 'date', 'reportedCurrency', 'acceptedDate', 'filingDate', 'period', *fields)
        statements[kind] = [{column: row.get(column) for column in columns}
                            for row in values if row.get('symbol') == symbol]
    return {'statements': statements, **metadata}


def _numbers_agree(remote, local, fields):
    for field in fields:
        actual, saved = remote.get(field), local[field]
        if actual is None and pd.isna(saved) and field in ('minorityInterest', 'preferredStock'):
            continue
        # 放宽到 rel_tol=1e-3（0.1%）：本地数据可能比 FMP 旧（财报重述后没同步），差一点点就
        # 整只踢太严（2026-12-10 实测误杀 income/cashflow/balance 共 633 只）。仍能挡住"数字完全对不上"的硬错。
        if not (isinstance(actual, (float, int)) and math.isfinite(actual)
                and math.isclose(actual, saved, rel_tol=1e-3, abs_tol=1)):
            return False
    return True


def checked_financials(symbol, trade_date, statements, local, *, market='US'):
    """Select sufficiently seasoned statements and validate their financial amounts."""
    by_kind = {}
    for kind, values in statements.items():
        by_kind[kind] = {}
        for row in values:
            end_date = _ymd(row['date'])
            disclosed = max(_ymd(row['acceptedDate']), _ymd(row['filingDate']))
            estimated = market == 'EU' and 0 < end_date and disclosed <= end_date
            if estimated:
                period_end = date.fromisoformat(_iso(end_date))
                days = 120 if row.get('period') in ('Q4', 'FY') or period_end.month == 12 else 90
                disclosed = _ymd(period_end + timedelta(days=days))
            if 0 < end_date < disclosed < trade_date:
                by_kind[kind].setdefault(end_date, (row, disclosed, estimated))
    dates = sorted(set.intersection(*(set(rows) for rows in by_kind.values())), reverse=True)
    # 披露期数门槛：4 -> 3（2026-12-10 放宽，容纳新上市/披露少的公司）
    if len(dates) < 3:
        return None, 'missing_disclosed_statements'
    if any(max((day for day in rows), default=0) > dates[0] for rows in by_kind.values()):
        return None, 'incomplete_latest_quarter'
    end_date = _quarter_key(dates[0])
    # 财报太旧门槛：US 185 -> 275 天（2026-12-10 放宽，容纳半年度报的公司）
    max_age = 305 if market == 'EU' else 275
    if (date.fromisoformat(_iso(trade_date)) - date.fromisoformat(_iso(dates[0]))).days > max_age:
        return None, 'stale_statements'
    quarters = [_quarter_key(day) for day in dates[:5]]
    periods = [day // 10000 * 4 + day // 100 % 100 // 3 for day in quarters]
    gaps = [newer - older for newer, older in zip(periods, periods[1:])]
    # 季度连续性：US 也允许 gap=2（2026-12-10 放宽，容纳财年变更/漏报一季的公司）
    accepted_gaps = (1, 2)
    if any(gap not in accepted_gaps for gap in gaps[:3]):
        return None, 'missing_consecutive_quarters'
    currencies = {by_kind[kind][day][0]['reportedCurrency'] for kind in STATEMENTS for day in dates[:4]}
    if len(currencies) != 1 or None in currencies:
        return None, 'inconsistent_reporting_currency'
    currency = currencies.pop()
    if not re.fullmatch(r'[A-Z]{3}', currency):
        return None, 'missing_reporting_currency'
    history = []
    for day, quarter in zip(dates[:4], quarters[:4]):
        combined = {}
        for kind, (_, fields) in STATEMENTS.items():
            row = by_kind[kind][day][0]
            saved = local[kind].get((symbol, quarter))
            if saved is None or not _numbers_agree(row, saved, fields):
                return None, f'{kind}_source_mismatch'
            combined.update({field: row.get(field) for field in fields})
        assets = combined['totalAssets']
        liabilities_and_equity = combined['totalLiabilitiesAndTotalEquity']
        if assets <= 0 or not math.isclose(assets, liabilities_and_equity, rel_tol=0.05, abs_tol=1):
            return None, 'balance_sheet_inconsistent'
        if combined['weightedAverageShsOut'] <= 0:
            return None, 'invalid_reported_shares'
        history.append(combined)

    def extreme_change(field, limit):
        numbers = [row[field] for row in history]
        reference = np.median(numbers)
        return max(numbers) > limit * reference or min(numbers) * limit < reference

    if extreme_change('totalAssets', 100):
        return None, 'abnormal_assets_scale'
    if extreme_change('weightedAverageShsOut', 20):
        return None, 'abnormal_reported_share_change'
    # A margin or earnings swing is possible, but an equity move many times prior assets needs review.
    latest = history[0]
    prior_assets = history[1]['totalAssets']
    prior_equity = history[1]['totalStockholdersEquity']
    if abs(latest['totalStockholdersEquity'] - prior_equity) > 10 * prior_assets:
        return None, 'abnormal_equity_scale'
    gross_profits = [row['grossProfit'] for row in history]
    if market == 'EU':
        if len(gaps) == 3:
            gaps.append(gaps[-1])
        elif gaps[-1] not in accepted_gaps:
            gaps[-1] = gaps[-2]
        gross_profits = [amount / gap for amount, gap in zip(gross_profits, gaps)]
    return {
        'endDate': end_date, 'statement_date': dates[0],
        'disclosed_date': max(rows[dates[0]][1] for rows in by_kind.values()),
        **({'disclosure_date_estimated': any(rows[dates[0]][2] for rows in by_kind.values()),
            'latest_period_quarters': gaps[0]} if market == 'EU' else {}),
        'reported_currency': currency, 'amount_unit': 'major_currency_unit',
        'totalAssets': latest['totalAssets'], 'grossProfit': gross_profits[0],
        'median_gp': float(np.median(gross_profits)),
        'equity': latest['totalStockholdersEquity'],
        'ncav': (latest['totalCurrentAssets'] - latest['totalLiabilities']
                 - (latest['minorityInterest'] or 0) - (latest['preferredStock'] or 0)),
        'weighted_shares_check': latest['weightedAverageShsOut'],
    }, None


def _market_cap(symbol, trade_date, prior_date, price, weighted_shares, name):
    rows = _fmp('historical-market-capitalization', symbol=symbol,
                **{'from': _iso(prior_date), 'to': _iso(trade_date)})
    caps = {(_ymd(row.get('date'))): row.get('marketCap') for row in rows if row.get('symbol') == symbol}
    current, previous = caps.get(trade_date), caps.get(prior_date)
    if not all(isinstance(cap, (float, int)) and math.isfinite(cap) and cap > 0 for cap in (current, previous)):
        return None, 'missing_daily_market_cap'
    shares = current / price.close
    prior_shares = previous / price.prior_close
    if not 0.25 <= shares / prior_shares <= 4:
        return None, 'abnormal_implied_share_change'
    # Issuer-wide share equivalents and class-specific prices need not have the same denomination.
    if not SHARE_CLASS.search(name) and not 0.2 <= shares / weighted_shares <= 5:
        return None, 'market_cap_share_mismatch'
    return current, None


def _usd_rate(currency, trade_date):
    return _fx_rate(currency, 'USD', trade_date)


def _fx_rate(currency, quote_currency, trade_date):
    if currency == quote_currency:
        return 1.0, trade_date
    start = date.fromisoformat(_iso(trade_date)) - timedelta(days=7)
    rows = _fmp('historical-price-eod/full', symbol=f'{currency}{quote_currency}',
                **{'from': start.isoformat(), 'to': _iso(trade_date)})
    quotes = [(_ymd(row.get('date')), row.get('close')) for row in rows]
    valid = [(day, price) for day, price in quotes if
             _ymd(start) <= day <= trade_date and isinstance(price, (float, int))
             and math.isfinite(price) and price > 0]
    if not valid:
        return None, None
    rate_date, rate = max(valid)
    return rate, rate_date


def refresh_us_valuation(data_dir=ROOT / 'data', *, target_date=None, symbols=None, publish=True):
    return refresh_valuation('US', data_dir, target_date=target_date, symbols=symbols, publish=publish)


def refresh_valuation(market, data_dir=ROOT / 'data', *, target_date=None, symbols=None, publish=True):
    data_dir = Path(data_dir)
    exchanges = MARKET_EXCHANGES[market]
    quote_currency = QUOTE_CURRENCIES[market]
    trade_date, prior_date, prices = recent_prices(data_dir, target_date, market=market)
    if symbols is not None:
        prices = prices.loc[prices.index.isin(symbols)]
    if 'prior_date' not in prices:
        prices = prices.assign(prior_date=prior_date)
    prices = prices[['close', 'prior_close', 'volume', 'prior_date']].apply(pd.to_numeric, errors='coerce')
    price_ok = np.isfinite(prices).all(axis=1) & prices.gt(0).all(axis=1)
    rejected = {ticker: 'invalid_price_or_volume' for ticker in prices.index[~price_ok]}
    prices = prices.loc[price_ok]
    names = {}
    if market == 'US':
        directory = security_directory(
            _download(DIRECTORY_URL + 'nasdaqlisted.txt', 'Nasdaq Trader').decode('utf-8-sig'),
            _download(DIRECTORY_URL + 'otherlisted.txt', 'Nasdaq Trader').decode('utf-8-sig'),
        )
        for ticker in prices.index:
            status, name = directory.get(_symbol(ticker), ('unclassified_security', ''))
            if status == 'common_stock':
                names[ticker] = name
            else:
                rejected[ticker] = status
    else:
        names = dict.fromkeys(prices.index)
    print(f'[{market} valuation] {trade_date} listings to check {len(names)}', flush=True)

    paths = {(exchange, kind): data_dir / exchange / f'{kind}_{exchange.lower()}.csv'
             for exchange in exchanges for kind in STATEMENTS}
    local, fingerprints = _local_statements(names, paths, exchanges)
    for ticker in names.keys() - fingerprints.keys():
        rejected[ticker] = 'missing_local_statements'
    names = {ticker: name for ticker, name in names.items() if ticker in fingerprints}
    cache_path = data_dir / f'{market.lower()}_valuation_inputs.json'
    try:
        cache = json.loads(cache_path.read_text(encoding='utf-8'))
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}
    inputs = cache.get('inputs', {})
    today = date.today()
    valid_since = int((today - timedelta(days=7)).strftime('%Y%m%d'))
    missing = [ticker for ticker in sorted(names) if
               inputs.get(ticker, {}).get('fingerprint') != fingerprints[ticker]
               or inputs[ticker]['fetched'] < valid_since]
    fetch_inputs = partial(_remote_inputs, market=market)
    with ThreadPoolExecutor(max_workers=API_WORKERS) as pool:
        for start in range(0, len(missing), CACHE_BATCH_SIZE):
            batch = missing[start:start + CACHE_BATCH_SIZE]
            for ticker, entry in zip(batch, pool.map(fetch_inputs, batch)):
                inputs[ticker] = {**entry, 'fingerprint': fingerprints[ticker], 'fetched': _ymd(today)}
            if publish:
                write_json(cache_path, {'inputs': inputs})
            print(f'[{market} valuation] downloaded {start + len(batch)}/{len(missing)} security and statement records',
                  flush=True)

    verified = {}
    for ticker in names:
        entry = inputs[ticker]
        reason = entry.get('reason')
        if reason is not None:
            rejected[ticker] = reason
            continue
        financials, reason = checked_financials(ticker, trade_date, entry['statements'], local, market=market)
        if reason is None:
            verified[ticker] = financials
        else:
            rejected[ticker] = reason
    print(f'[{market} valuation] verified statements {len(verified)}', flush=True)
    # Older European cache entries stored the listing currency only for London.
    quote_units = {ticker: QUOTE_SUBUNITS.get(currency, (currency, 1))
                   for ticker in verified if (currency := inputs[ticker].get('listing_currency')) is not None}
    currencies = {row['reported_currency'] for row in verified.values()}
    currencies.update(currency for currency, _ in quote_units.values())
    rates = {currency: _fx_rate(currency, quote_currency, trade_date) for currency in sorted(currencies)}
    rates[quote_currency] = (1.0, trade_date)

    def value(ticker):
        financials = verified[ticker]
        rate, rate_date = rates[financials['reported_currency']]
        if rate is None:
            return ticker, None, 'missing_currency_rate'
        price = prices.loc[ticker]
        entry = inputs[ticker]
        listing_currency, price_unit = quote_units.get(ticker, (quote_currency, 1))
        quote_rate, quote_fx_date = rates[listing_currency]
        if quote_rate is None:
            return ticker, None, 'missing_quote_currency_rate'
        if price_unit != 1:
            price = price.copy()
            price[['close', 'prior_close']] *= price_unit
        listing_prior_date = int(price.prior_date)
        cap, reason = _market_cap(ticker, trade_date, listing_prior_date, price, financials['weighted_shares_check'],
                                  names[ticker] if market == 'US' else entry['name'])
        if reason:
            return ticker, None, reason
        row = {**financials, 'symbol': ticker, 'date': trade_date, 'close': float(price.close * quote_rate),
               'market_cap': cap * quote_rate, 'quote_currency': quote_currency,
               f'{quote_currency.lower()}_rate': rate, 'fx_date': rate_date}
        if market == 'EU':
            row.update(isin=entry['isin'], exchange=entry['exchange'], prior_date=listing_prior_date)
        if ticker in quote_units:
            row.update(listing_currency=entry['listing_currency'], listing_price_unit=price_unit,
                       listing_eur_rate=quote_rate, listing_fx_date=quote_fx_date)
        for field in ('totalAssets', 'grossProfit', 'median_gp', 'equity', 'ncav'):
            row[field] *= rate
        return ticker, row, None

    rows = []
    with ThreadPoolExecutor(max_workers=API_WORKERS) as pool:
        for ticker, row, reason in pool.map(value, sorted(verified)):
            if reason is None:
                rows.append(row)
            else:
                rejected[ticker] = reason
    if market == 'EU':
        unique = {}
        for row in sorted(rows, key=lambda row: (-row['close'] * prices.at[row['symbol'], 'volume'], row['symbol'])):
            if row['isin'] in unique:
                rejected[row['symbol']] = 'duplicate_listing'
            else:
                unique[row['isin']] = row
        rows = sorted(unique.values(), key=lambda row: row['symbol'])
    print(f'[{market} valuation] qualified {len(rows)}; excluded {dict(Counter(rejected.values()))}', flush=True)
    result = {'date': trade_date, 'prior_date': prior_date, 'rows': rows, 'rejected': rejected,
              'sources': {'security_type': 'Nasdaq Trader + FMP profile' if market == 'US' else 'FMP profile',
                          'statements': 'FMP',
                          'market_cap': 'FMP historical-market-capitalization', 'fx': 'FMP'}}
    if not rows and symbols is None:
        raise ValueError(f'{market} {trade_date} 没有股票通过估值数据核验')
    if publish:
        write_json(data_dir / f'{market.lower()}_valuation_{trade_date}.json', result)
    return result


def valuation_frame(snapshot):
    return pd.DataFrame(snapshot['rows'], columns=SNAPSHOT_COLUMNS)


def load_us_valuation(data_dir=ROOT / 'data', target_date=None):
    return load_valuation('US', data_dir, target_date=target_date)


def load_valuation(market, data_dir=ROOT / 'data', target_date=None, *, extra_columns=()):
    data_dir = Path(data_dir)
    stem = f'{market.lower()}_valuation'
    if target_date is None:
        files = sorted(data_dir.glob(f'{stem}_[0-9][0-9]*.json'))
        path = files[-1] if files else None
    else:
        path = data_dir / f'{stem}_{int(target_date)}.json'
    if path is None or not path.is_file():
        raise FileNotFoundError(f'缺少该交易日的 {market} 估值输入，请先刷新估值数据')
    snapshot = json.loads(path.read_text(encoding='utf-8'))
    return pd.DataFrame(snapshot['rows'], columns=[*SNAPSHOT_COLUMNS, *extra_columns])

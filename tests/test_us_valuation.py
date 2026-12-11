from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import pandas as pd

from us_valuation import (
    STATEMENTS, _market_cap, _quarter_key, _remote_inputs, _usd_rate, checked_financials,
    recent_prices, refresh_valuation, security_directory,
)


class USValuationTests(unittest.TestCase):
    def test_keeps_common_share_classes_and_excludes_depositary_shares_and_units(self):
        nasdaq = (
            'Symbol|Security Name|ETF|Test Issue\n'
            'NAAS|NaaS Technology Inc. - American Depositary Shares each representing Class A Ordinary Shares|N|N\n'
            'XYZU|XYZ Acquisition Corp. - Units, each consisting of Class A ordinary shares and one right|N|N\n'
            'QQQ|Invesco QQQ Trust|Y|N\n'
            'File Creation Time: 1127202603:01|||\n'
        )
        other = (
            'ACT Symbol|Security Name|Exchange|CQS Symbol|ETF|Test Issue\n'
            'BRK.B|Berkshire Hathaway Inc. Class B Common Stock|N|BRK.B|N|N\n'
            'ABC|ABC Limited Ordinary Shares|N|ABC|N|N\n'
            'File Creation Time: 1127202603:01|||||\n'
        )
        listing = security_directory(nasdaq, other)
        self.assertEqual(listing['NAAS'][0], 'non_common_security')
        self.assertEqual(listing['XYZU'][0], 'non_common_security')
        self.assertEqual(listing['QQQ'][0], 'etf')
        self.assertEqual(listing['BRK-B'][0], 'common_stock')
        self.assertEqual(listing['ABC'][0], 'common_stock')

    def test_uses_only_disclosed_quarters_and_rejects_provider_scale_error(self):
        symbol = 'KRMD'
        quarters = ['2026-09-30', '2026-06-30', '2026-03-31', '2025-12-31', '2025-09-30']
        filing_dates = ['2026-11-10', '2026-08-05', '2026-05-06', '2026-03-12', '2025-11-10']
        financial = {field: 10 for _, fields in STATEMENTS.values() for field in fields}
        raw = {kind: [] for kind in STATEMENTS}
        local = {kind: {} for kind in STATEMENTS}
        for i, (quarter, filing_date) in enumerate(zip(quarters, filing_dates)):
            for kind, (_, fields) in STATEMENTS.items():
                amounts = {field: financial[field] for field in fields}
                if kind == 'balance' and i == 0:
                    amounts = {field: amount * 1_000_000 for field, amount in amounts.items()}
                raw[kind].append({'date': quarter, 'filingDate': filing_date,
                                  'acceptedDate': f'{filing_date} 16:44:37',
                                  'reportedCurrency': 'USD', **amounts})
                local[kind][symbol, _quarter_key(quarter)] = amounts
        values, reason = checked_financials(symbol, 20261110, raw, local)
        self.assertIsNone(reason)
        self.assertEqual(values['endDate'], 20260630)
        self.assertEqual(checked_financials(symbol, 20261125, raw, local)[1], 'abnormal_assets_scale')
        for kind, (_, fields) in STATEMENTS.items():
            amounts = {field: financial[field] for field in fields}
            raw[kind].insert(0, {'date': '2026-12-31', 'filingDate': '2027-03-12',
                                 'acceptedDate': '2027-03-12 16:45:00',
                                 'reportedCurrency': 'USD', **amounts})
            local[kind][symbol, 20261231] = amounts
        self.assertEqual(checked_financials(symbol, 20270315, raw, local)[1], 'abnormal_assets_scale')

    def test_market_cap_must_match_trade_date_and_pass_share_check(self):
        prices = SimpleNamespace(close=2.0, prior_close=2.0)
        rows = [{'symbol': 'ABC', 'date': '2026-11-24', 'marketCap': 200},
                {'symbol': 'ABC', 'date': '2026-11-25', 'marketCap': 202}]
        with patch('us_valuation._fmp', return_value=rows):
            self.assertEqual(_market_cap('ABC', 20261125, 20261124, prices, 100, 'ABC Common Stock'),
                             (202, None))
            self.assertEqual(_market_cap('ABC', 20261126, 20261125, prices, 100, 'ABC Common Stock')[1],
                             'missing_daily_market_cap')
            self.assertEqual(_market_cap('ABC', 20261125, 20261124, prices, 1, 'ABC Common Stock')[1],
                             'market_cap_share_mismatch')

    def test_exchange_rate_does_not_look_past_the_trade_date(self):
        rows = [{'date': '2026-11-26', 'close': 0.8}, {'date': '2026-11-24', 'close': 0.72}]
        with patch('us_valuation._fmp', return_value=rows):
            self.assertEqual(_usd_rate('CAD', 20261125), (0.72, 20261124))

    def test_europe_requires_eur_and_the_expected_exchange(self):
        profile = {'symbol': 'ABC.PA', 'exchange': 'PAR', 'currency': 'EUR', 'isin': 'FR0000120271',
                   'isAdr': False, 'isEtf': False, 'isFund': False, 'isActivelyTrading': True}
        with patch('us_valuation._fmp', side_effect=lambda endpoint, **_: [profile] if endpoint == 'profile' else []):
            self.assertEqual(_remote_inputs('ABC.PA', market='EU')['isin'], profile['isin'])
            profile['exchange'] = 'LSE'
            self.assertEqual(_remote_inputs('ABC.PA', market='EU')['reason'], 'unexpected_exchange')
            profile['currency'] = 'GBP'
            self.assertEqual(_remote_inputs('ABC.PA', market='EU')['reason'], 'unsupported_quote_currency')

    def test_europe_accepts_local_quote_currency_for_each_added_exchange(self):
        for symbol, exchange, currency in (('ABC.ST', 'STO', 'SEK'), ('ABC.WA', 'WSE', 'PLN'),
                                           ('ABC.SW', 'SIX', 'CHF'), ('ABC.OL', 'OSL', 'NOK')):
            with self.subTest(exchange=exchange):
                profile = {'symbol': symbol, 'exchange': exchange, 'currency': currency,
                           'isin': 'SE0000115446', 'isAdr': False, 'isEtf': False, 'isFund': False,
                           'isActivelyTrading': True}
                with patch('us_valuation._fmp', side_effect=lambda endpoint, **_: [profile] if endpoint == 'profile' else []):
                    self.assertEqual(_remote_inputs(symbol, market='EU')['listing_currency'], currency)

    def test_europe_uses_previous_session_of_the_listing_exchange(self):
        with TemporaryDirectory() as directory, patch.dict('us_valuation.MARKET_EXCHANGES', EU=('PAR', 'WSE')):
            root = Path(directory)
            for exchange, symbol, dates in (
                ('PAR', 'ABC.PA', [20261110, 20261111, 20261112]),
                ('WSE', 'ABC.WA', [20261110, 20261112]),
            ):
                (root / exchange).mkdir()
                pd.DataFrame({'symbol': symbol, 'date': dates, 'close': range(1, len(dates) + 1),
                              'volume': 100}).to_csv(root / exchange / f'daily_{exchange.lower()}.csv', index=False)
            trade_date, prior_date, prices = recent_prices(root, market='EU')
        self.assertEqual((trade_date, prior_date), (20261112, 20261111))
        self.assertEqual(prices.loc['ABC.WA', ['prior_date', 'prior_close']].tolist(), [20261110, 1])
        self.assertEqual(prices.loc['ABC.PA', ['prior_date', 'prior_close']].tolist(), [20261111, 2])

    def test_london_pence_price_uses_pound_market_cap_and_euro_turnover(self):
        prices = pd.DataFrame({'close': [200.0, 2.5], 'prior_close': [195.0, 2.4], 'volume': [100, 100]},
                              index=['ABC.L', 'ABC.PA'])
        meta = {'isin': 'GB0000000001', 'name': 'ABC', 'statements': {}}
        inputs = {
            'ABC.L': {**meta, 'exchange': 'LSE', 'listing_currency': 'GBp'},
            'ABC.PA': {**meta, 'exchange': 'PAR'},
        }
        fields = {'weighted_shares_check': 100, 'reported_currency': 'GBP', 'totalAssets': 100,
                  'grossProfit': 10, 'median_gp': 9, 'equity': 75, 'ncav': 25}
        caps = [{'symbol': ticker, 'date': day, 'marketCap': cap}
                for ticker, current, previous in [('ABC.L', 200, 195), ('ABC.PA', 250, 240)]
                for day, cap in [('2026-11-25', current), ('2026-11-24', previous)]]
        with (TemporaryDirectory() as directory,
              patch('us_valuation.recent_prices', return_value=(20261125, 20261124, prices)),
              patch('us_valuation._local_statements', return_value=({}, dict.fromkeys(inputs, 'data'))),
              patch('us_valuation._remote_inputs', side_effect=lambda ticker, **_: inputs[ticker]),
              patch('us_valuation.checked_financials', return_value=(fields, None)),
              patch('us_valuation._fx_rate', return_value=(1.2, 20261125)),
              patch('us_valuation._fmp', return_value=caps)):
            result = refresh_valuation('EU', Path(directory), publish=False)
        row, = result['rows']
        self.assertEqual(row['symbol'], 'ABC.PA')
        self.assertEqual(result['rejected'], {'ABC.L': 'duplicate_listing'})

        prices.loc['ABC.L', 'volume'] = 110
        with (TemporaryDirectory() as directory,
              patch('us_valuation.recent_prices', return_value=(20261125, 20261124, prices)),
              patch('us_valuation._local_statements', return_value=({}, dict.fromkeys(inputs, 'data'))),
              patch('us_valuation._remote_inputs', side_effect=lambda ticker, **_: inputs[ticker]),
              patch('us_valuation.checked_financials', return_value=(fields, None)),
              patch('us_valuation._fx_rate', return_value=(1.2, 20261125)),
              patch('us_valuation._fmp', return_value=caps)):
            result = refresh_valuation('EU', Path(directory), publish=False)
        row, = result['rows']
        self.assertEqual((row['symbol'], row['close'], row['market_cap'], row['grossProfit']),
                         ('ABC.L', 2.4, 240, 12))

    def test_europe_normalizes_half_year_profit_and_delays_unknown_disclosure(self):
        symbol = 'ABC.PA'
        dates = ['2026-06-30', '2025-12-31', '2025-06-30', '2024-12-31', '2024-06-30']
        raw, local = {}, {}
        for kind, (_, fields) in STATEMENTS.items():
            amounts = {field: 10 for field in fields}
            raw[kind] = [{'date': day, 'filingDate': day, 'acceptedDate': day,
                          'reportedCurrency': 'EUR', **amounts} for day in dates]
            local[kind] = {(symbol, _quarter_key(day)): amounts for day in dates}
        july, reason = checked_financials(symbol, 20260715, raw, local, market='EU')
        self.assertIsNone(reason)
        self.assertEqual(july['statement_date'], 20251231)
        october, reason = checked_financials(symbol, 20261001, raw, local, market='EU')
        self.assertIsNone(reason)
        self.assertTrue(october['disclosure_date_estimated'])
        self.assertEqual(october['disclosed_date'], 20260928)
        self.assertEqual(october['latest_period_quarters'], 2)
        self.assertEqual((october['grossProfit'], october['median_gp']), (5.0, 5.0))

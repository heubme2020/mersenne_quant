import unittest

import pandas as pd

from cash_flow_study import compare_on_common_pool
from cash_flow_valuation import FCFF_YIELD, annual_valuation, discounted_enterprise_value, scenario_values
from margin_valuation import MARGIN, rank_shortlist, recent_revenue, two_shortlist
from stock_selection import HORIZONS


def company():
    statements = {'income-statement': [], 'cash-flow-statement': [], 'balance-sheet-statement': []}
    for year, ebit in [(2026, 10_000), (2025, 100), (2024, 200), (2023, 300)]:
        meta = {'date': f'{year}-06-30', 'period': 'FY', 'reportedCurrency': 'CHF',
                'filingDate': f'{year}-08-30', 'acceptedDate': None}
        statements['income-statement'].append({**meta, 'operatingIncome': ebit, 'revenue': 500})
        statements['cash-flow-statement'].append({**meta, 'depreciationAndAmortization': 20,
                                                 'capitalExpenditure': -30, 'changeInWorkingCapital': -5})
        statements['balance-sheet-statement'].append({**meta, 'totalDebt': 40, 'cashAndShortTermInvestments': 10,
                                                     'minorityInterest': 5, 'preferredStock': None})
    return {'sector': 'Industrials', 'industry': 'Machinery', 'statements': statements}


class AnnualValuationTests(unittest.TestCase):
    def test_financial_cutoff_fcff_and_fx_bridge(self):
        values, reason = annual_valuation(company(), 20260830, 'EU', 1000, 'CHF', 2.0)
        self.assertIsNone(reason)
        self.assertEqual(values['normalized_fcff'], 270)
        self.assertEqual(values['enterprise_value'], 1070)
        self.assertAlmostEqual(values[FCFF_YIELD], 270 / 1070)
        self.assertEqual([row['end_date'] for row in values['annual_periods']], [20250630, 20240630, 20230630])

    def test_eu_missing_filing_is_estimated_and_financials_are_excluded(self):
        entry = company()
        for rows in entry['statements'].values():
            rows[0]['filingDate'] = rows[0]['date']
        before, _ = annual_valuation(entry, 20261028, 'EU', 1000, 'CHF', 1.0)
        after, _ = annual_valuation(entry, 20261029, 'EU', 1000, 'CHF', 1.0)
        self.assertEqual(before['annual_periods'][0]['end_date'], 20250630)
        self.assertTrue(after['annual_periods'][0]['estimated_disclosure'])
        self.assertEqual(annual_valuation(entry, 20261101, 'EU', 1000, 'GBP', 1.0)[1], 'reporting_currency_mismatch')
        entry['industry'] = 'Banks - Regional'
        self.assertEqual(annual_valuation(entry, 20261101, 'EU', 1000, 'CHF', 1.0)[1], 'financial_or_reit')

    def test_reverse_dcf_recovers_the_market_implied_cash_flow_growth(self):
        fcff, net_claims, growth = 100, 50, 0.07
        market_cap = discounted_enterprise_value(fcff, growth, 0.10, 0.02) - net_claims
        values = scenario_values(fcff, net_claims, market_cap, 10)
        self.assertAlmostEqual(values['implied_five_year_fcff_growth'], growth, places=9)
        self.assertLess(values['bear_value_per_share'], values['base_value_per_share'])
        self.assertLess(values['base_value_per_share'], values['bull_value_per_share'])

    def test_comparison_fixes_the_liquid_universe_and_timing(self):
        symbols = list('ABCDEF')
        scores = pd.DataFrame({'symbol': symbols, 'date': 20261127, 'buffett': range(6),
                               'up_down_gp': range(6), 'median_turnover_20': [60_000] * 5 + [1]})
        for horizon in HORIZONS:
            scores[f'close_{horizon}'] = range(6)
        values = pd.DataFrame({'symbol': symbols, FCFF_YIELD: [5, 4, 3, 2, 1, 6], 'valuation_exclusion': None})
        _, frames, signals, summary = compare_on_common_pool(scores, values, 'EU')
        self.assertEqual(summary['common'], 5)
        self.assertEqual(signals.set_index(['strategy', 'horizon']).loc[('buffett', 127), 'symbol'], 'E')
        self.assertEqual(signals.set_index(['strategy', 'horizon']).loc[(FCFF_YIELD, 127), 'symbol'], 'A')
        pd.testing.assert_series_equal(frames['buffett'].set_index('symbol')['up_down'].sort_index(),
                                       frames[FCFF_YIELD].set_index('symbol')['up_down'].sort_index())


class MarginValuationTests(unittest.TestCase):
    def test_freezes_two_membership_before_valuation(self):
        symbols = [f'S{i:03}' for i in range(128)]
        two = pd.DataFrame({'symbol': symbols, 'date': 20260830, 'up_down': range(128),
                            'buffett': range(128, 0, -1)})
        shortlist = two_shortlist(two, 20260830)
        self.assertEqual(shortlist['symbol'].tolist(), symbols[:0:-1])

    def test_disclosed_financials_bridge_to_equity_and_rank_the_cheaper_stock_first(self):
        rows = pd.DataFrame({'symbol': ['A', 'B'], 'close': 10, 'market_cap': [1500, 1000]})
        balances = pd.DataFrame({'netReceivables': 50, 'inventory': 55, 'accountPayables': 5,
                                 'propertyPlantEquipmentNet': 100}, index=[20230630, 20240630, 20250630])
        data = {'income': {}, 'balance': {symbol: balances for symbol in rows['symbol']}}
        verified = {'rows': [{'symbol': symbol, 'reported_currency': 'CHF', 'eur_rate': 2.0}
                             for symbol in rows['symbol']]}
        ranking, signals = rank_shortlist(rows, {symbol: company() for symbol in rows['symbol']},
                                          data, 'EU', 20260830, verified)
        self.assertEqual(ranking['symbol'].tolist(), ['B', 'A'])
        self.assertEqual(ranking.loc[0, 'two_rank'], 2)
        self.assertEqual(ranking.loc[0, 'latest_annual_date'], 20250630)
        self.assertAlmostEqual(ranking.loc[0, 'conservative_value'], 19.6)
        self.assertAlmostEqual(signals[-1][MARGIN], 1 - 10 / 19.6)
        self.assertIsNone(signals[0]['symbol'])

    def test_rolling_revenue_requires_continuous_available_periods(self):
        income = pd.DataFrame({'revenue': [900, 1, 2, 3, 4, 5]},
                              index=[20260930, 20260630, 20260331, 20251231, 20250930, 20250630])
        self.assertEqual(recent_revenue(income, 20260630, 'US', 1), 10)
        self.assertIsNone(recent_revenue(income.drop(20251231), 20260630, 'US', 1))

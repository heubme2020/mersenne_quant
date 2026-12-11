import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from buffett_valuation import (
    BUFFETT_GP_CHANGE, BUFFETT_SCORE, prepare_buffett_shortlist,
)
from datasinking_income import FilingIncomeCache, consolidated_income
import selection_study
from selection_study import compare, evaluate
from market_config import cn_report_deadline
from stock_selection import (
    HORIZONS, candidate_pool, complete_valuation_rows, eligible_candidates, horizon_score,
    pick_candidates, valuation_inputs,
)
from zero.zero_metrics import rank_ic


class SelectionTests(unittest.TestCase):
    def test_only_current_quotes_and_matching_report_periods_set_the_gate(self):
        prices = pd.DataFrame({
            'symbol': ['A', 'B', 'STALE', 'MISMATCH'],
            'date': [20261127, 20261127, 20230711, 20261127],
            'endDate': 20260930, 'schloss': 1.0,
        })
        financial = pd.DataFrame({
            'symbol': prices['symbol'], 'endDate': [20260930, 20260930, 20260930, 20260630],
            'zero': [1.0, 4.0, 99.0, 999.0],
        })
        pool = valuation_inputs(prices, financial, 20261127, screen=True)
        self.assertEqual(pool['symbol'].tolist(), ['B'])

    def test_valuation_requires_all_three_finite_components_and_positive_price(self):
        rows = pd.DataFrame({
            'up_down': 1.0, 'dcf': -2.0, 'schloss': -3.0,
            'close': [10.0, 10.0, 10.0, 0.0], 'netAssetValuePerShare': 1.0,
            'gp_yield': [-0.25, np.nan, np.inf, 0.5],
        })
        self.assertEqual(complete_valuation_rows(rows).index.tolist(), [0])
        self.assertEqual(complete_valuation_rows(rows, require_gp_yield=False).index.tolist(), [0, 1, 2])

    def test_cn_report_deadline_handles_annual_rollover(self):
        periods = pd.Series([20251231, 20260331, 20260630, 20260930, 20260929])
        dates = cn_report_deadline(periods)
        self.assertEqual(dates.iloc[:4].tolist(), [20260430, 20260430, 20260831, 20261031])
        self.assertTrue(pd.isna(dates.iloc[-1]))

    def test_buffett_selects_by_positive_gross_profit_change(self):
        rows = pd.DataFrame({
            'symbol': ['A', 'B', 'C', 'D'], 'date': 20261127, 'endDate': 20260930,
            'up_down': [1.0, 2.0, np.nan, -5.0], 'buffett': [20.0, 0.0, 5.0, 1.0], 'dcf': 2.0,
            'netAssetValuePerShare': 5.0, 'close': 10.0, 'schloss': 0.3, 'growth_death': 1.0, 'zero': 1.0,
        })
        sessions = pd.date_range(end='2026-11-27', periods=20, freq='B').strftime('%Y%m%d').astype(int)
        quotes = pd.MultiIndex.from_product([rows['symbol'], sessions], names=['symbol', 'date']).to_frame(index=False)
        quotes = quotes.assign(close=10.0, volume=100_000)
        result = prepare_buffett_shortlist(rows, quotes, 'CN', 20261127, 20).set_index('symbol')
        self.assertEqual(result.index.tolist(), ['B', 'A'])
        np.testing.assert_allclose(result[BUFFETT_GP_CHANGE], [0.62, 0.31])
        np.testing.assert_allclose(result[BUFFETT_SCORE], [1.92, 1.61])

    def test_cn_filing_uses_consolidated_statement_and_feedback_does_not_poll(self):
        report = """| 2、合并年初到报告期末利润表 |  |
单位：万元
| 项目 | 本期发生额 | 上期发生额 |
| 其中：营业收入 | 200 | 190 |
| 其中：营业成本 | 150 | 144 |
| 销售费用 | 10 | 12 |
| 母公司利润表 |  |
| 销售费用 | 3 | 2 |
"""
        self.assertEqual(consolidated_income(report),
                         {'revenue': 2_000_000.0, 'costOfRevenue': 1_500_000.0,
                          'sellingAndMarketingExpenses': 100_000.0})
        with tempfile.TemporaryDirectory() as directory, patch('datasinking_income.datasinking_client') as client:
            client.return_value.get_stock_reports.return_value = []
            client.return_value.submit_feedback.return_value = {'id': 3, 'status': 'pending'}
            requests = {'002727.SZ': [20260331]}
            self.assertEqual(FilingIncomeCache(directory).lookup(requests, 20261127), {'002727.SZ': []})
            self.assertEqual(FilingIncomeCache(directory).lookup(requests, 20261127), {'002727.SZ': []})
            client.return_value.submit_feedback.assert_called_once_with('szse', '002727')
            client.return_value.get_feedback_status.assert_not_called()

    def test_two_inference_window_ends_on_the_signal_date(self):
        two = selection_study.import_from_path(
            'test_two_predict', selection_study.ROOT / 'two' / 'get_two_predict.py')
        bars = pd.DataFrame({'date': range(two.DAYS_INPUT + 128)})
        with patch.object(two, 'build_x', side_effect=lambda window: window):
            current = two.latest_model_input(bars)
        self.assertEqual(len(current), two.DAYS_INPUT)
        self.assertEqual(current.iloc[0]['date'], 128)
        self.assertEqual(current.iloc[-1]['date'], bars.iloc[-1]['date'])

    def test_invalid_and_duplicate_rows_cannot_use_pool_slots(self):
        frame = pd.DataFrame({
            'symbol': [f'S{i:03}' for i in range(129)],
            'date': 20261126, 'endDate': 20260930, 'close': 10.0,
            'up_down': range(129), 'buffett': range(129, 0, -1),
        })
        frame.loc[128, 'date'] = 20261125
        frame.loc[127, 'close'] = np.inf
        frame = pd.concat([frame, frame.iloc[[126]].assign(endDate=20260630, up_down=999)])
        eligible = eligible_candidates(frame, 20261126, ['up_down', 'buffett'])
        pool = candidate_pool(eligible, 'improvement')
        self.assertEqual(len(pool), 127)
        self.assertEqual(pool['symbol'].nunique(), 127)
        self.assertEqual(pool['up_down'].max(), 126)

    def test_union_admits_a_valuation_leader_and_horizons_rank_separately(self):
        frame = pd.DataFrame({
            'symbol': [f'S{i:03}' for i in range(130)],
            'date': 20261126, 'buffett': range(130, 0, -1), 'up_down': range(130),
        })
        for horizon in HORIZONS:
            frame[f'close_{horizon}'] = 0.0
        frame.loc[4, 'close_3'] = 1
        frame.loc[1, 'close_7'] = 1
        self.assertNotIn('S000', set(candidate_pool(frame, 'improvement')['symbol']))
        union = candidate_pool(frame, 'union')
        self.assertEqual(len(union), 130)
        picks = pick_candidates(union, timing='matched')
        self.assertEqual(picks[1:3], ['S004', 'S001'])
        self.assertEqual(picks[-1], 'S000')
        self.assertEqual(horizon_score(frame.head(1)).iloc[0], 0)

    def test_turnover_gate_runs_before_the_production_candidate_limit(self):
        one = selection_study.import_from_path(
            'test_one_predict', selection_study.ROOT / 'one' / 'get_one_predict.py')
        sessions = pd.bdate_range('2026-11-02', periods=20).strftime('%Y%m%d').astype(int)
        signal_date = int(sessions[-1])
        quotes = pd.concat([
            pd.DataFrame({'symbol': symbol, 'date': sessions, 'close': 100.0, 'volume': volume})
            for symbol, volume in [('THIN', 10), ('LIQUID', 500)]
        ])
        scores = pd.DataFrame({
            'symbol': ['THIN', 'LIQUID'], 'date': signal_date, 'close': 100.0,
            'buffett': [2, 1], 'up_down': [2, 1], 'dcf': 1, 'schloss': 1, 'growth_death': 1, 'zero': 1,
        })
        with (patch.object(one, 'DAYS_INPUT', 20), patch.object(one, 'FACTOR_MODE', 'new24'),
              patch.dict(one.MARKET_EXCHANGES, EU=('PAR',)),
              patch('stock_selection.VALUATION_POOL_SIZES', (1,)),
              patch.object(one.pd, 'read_csv', return_value=[quotes]), patch.object(one, 'load_model'),
              patch.object(one, 'prepare_input'), patch.object(one, 'predict_close_raw', return_value=np.ones(5))):
            result = one.get_one_candidates('EU', two_data=scores, write=False)
            study = one.get_one_candidates('EU', two_data=scores, pool='all', write=False)
            with patch.dict(one.MIN_MEDIAN_TURNOVER, EU=1_000_000):
                empty = one.get_one_candidates('EU', two_data=scores, write=False)
        self.assertEqual(result['symbol'].tolist(), ['LIQUID'])
        self.assertEqual(result['median_turnover_20'].tolist(), [50_000])
        self.assertEqual(set(study['symbol']), {'THIN', 'LIQUID'})
        self.assertTrue(empty.empty)
        self.assertIn('median_turnover_20', empty.columns)

    def test_rank_ic_is_invariant_to_permuting_ties(self):
        prediction = np.array([0, 0, 1, 1])
        target = np.array([0, 1, 1, 0])
        self.assertAlmostEqual(rank_ic(prediction, target), 0)
        order = [1, 0, 3, 2]
        self.assertAlmostEqual(rank_ic(prediction[order], target[order]), 0)


class ForwardStudyTests(unittest.TestCase):
    def test_turnover_uses_only_pre_signal_quotes_and_converts_quote_units(self):
        sessions = pd.bdate_range('2026-10-27', periods=21).strftime('%Y%m%d').astype(int)
        trade_date = sessions[-2]
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prices = pd.DataFrame({
                'symbol': 'ABC.L', 'date': sessions, 'close': 100.0,
                'volume': [400] * 9 + [100] * 11 + [100000],
            })
            folder = root / 'data' / 'LSE'
            folder.mkdir(parents=True)
            prices.to_csv(folder / 'daily_lse.csv', index=False)
            with patch.object(selection_study, 'ROOT', root), \
                 patch.dict(selection_study.MARKET_EXCHANGES, {'EU': ('LSE',)}):
                result = selection_study.median_turnover('EU', pd.Series({'ABC.L': 1.2}), trade_date)
            self.assertAlmostEqual(result['ABC.L'], 120)

    def test_first_market_stays_replayable_if_second_market_fails(self):
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()):
            root = Path(directory)
            model = root / 'model.pt'
            model.write_bytes(b'test weights')
            signals = pd.DataFrame([{
                'market': 'CN', 'date': 20261126, 'strategy': 'baseline',
                'horizon': 1, 'symbol': 'S000', 'universe': 1,
            }])
            with patch.object(selection_study, 'ROOT', root), \
                 patch.object(selection_study, 'active_models', return_value=('test', {'one': model})), \
                 patch.object(selection_study, 'compare', return_value=signals), \
                 patch.object(selection_study, 'refresh_us_valuation', return_value={'rows': []}), \
                 patch.object(selection_study, 'capture_scores',
                              side_effect=[signals, RuntimeError('US failed')]):
                with self.assertRaisesRegex(RuntimeError, 'US failed'):
                    selection_study.capture(('CN', 'US'))
                self.assertEqual(selection_study.load_signals('CN')['symbol'].tolist(), ['S000'])
                with self.assertRaisesRegex(ValueError, 'US'):
                    selection_study.load_signals('US')

    def test_compares_the_same_universe_across_screening_rules(self):
        values = np.arange(1, 33, dtype=float)
        scores = pd.DataFrame({
            'symbol': [f'S{i:03}' for i in range(len(values))], 'date': 20261126,
            'close': 10.0, 'netAssetValuePerShare': values,
            'gross_profit_median_to_price': values / 100, 'dcf': values / 10,
            'growth_death': values, 'zero': values, 'dividend_persistence': values,
            'buffett': values, 'schloss': values / 10, 'up_down_gp': values,
            'up_down': values, 'market_cap': 1000 * values,
        })
        for horizon in HORIZONS:
            scores[f'close_{horizon}'] = values
        signals = compare(scores, 'CN')
        self.assertTrue(signals['universe'].eq(32).all())
        self.assertTrue(signals.loc[signals.strategy.eq('union_combined'), 'pool_size'].eq(4).all())
        self.assertTrue(signals.loc[signals.strategy.eq('no_zero_gate'), 'pool_size'].eq(8).all())
        self.assertFalse(signals.duplicated(['strategy', 'horizon']).any())
        scores['buffett'] = -values
        signals = compare(scores, 'CN').set_index(['strategy', 'horizon'])
        self.assertEqual(signals.loc[('union_combined', 127), 'symbol'], 'S028')
        self.assertEqual(signals.loc[(selection_study.VALUE_FIRST, 127), 'symbol'], 'S000')
        eu = compare(scores, 'EU')
        picks = eu.loc[eu['strategy'].eq(selection_study.ROBUST_VALUE_FIRST), 'symbol']
        self.assertEqual(picks.nunique(), len(HORIZONS))

    def test_funnel_backtest_can_start_on_later_capture_of_same_quote_date(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for run, strategies, captured_at in (
                ('old', ['union_combined'], '2026-11-27T07:00:00+00:00'),
                ('new', selection_study.FUNNEL_PAIR, '2026-11-30T07:00:00+00:00'),
            ):
                archive = root / 'candidate_runs' / 'studies' / run
                archive.mkdir(parents=True)
                path = archive / 'CN_signals.csv'
                pd.DataFrame({'date': 20261126, 'strategy': strategies}).to_csv(path, index=False)
                selection_study.write_json(archive / 'manifest.json', {'markets': {'CN': {
                    'date': 20261126, 'sha256': selection_study.sha256(path), 'captured_at': captured_at,
                }}})
            with patch.object(selection_study, 'ROOT', root):
                standard = selection_study.load_signals('CN')
                paired = selection_study.load_signals('CN', strategies=selection_study.FUNNEL_PAIR)
            self.assertEqual(standard['run'].tolist(), ['old'])
            self.assertEqual(set(paired['strategy']), set(selection_study.FUNNEL_PAIR))
            self.assertTrue(paired['available_after'].eq(20261130).all())

    def test_uses_signal_availability_cost_and_common_calendar(self):
        sessions = np.array([20261126, 20261127, 20261130, 20261201, 20261202])
        quotes = {'A': pd.DataFrame({
            'open': [100, 20, 10, 9, 12], 'close': [100, 20, 8, 9, 12], 'volume': 1000,
        }, index=sessions)}
        signals = pd.DataFrame({
            'date': [20261126, 20261126], 'available_after': [20261127, 20261127],
            'strategy': ['buy', 'cash'], 'symbol': ['A', None], 'horizon': [1, 1],
        })
        report = evaluate(signals, sessions, quotes, 0.01).set_index('strategy')
        self.assertAlmostEqual(report.loc['buy', 'net_return'], 9 * .99 / (10 * 1.01) - 1)
        self.assertAlmostEqual(report.loc['buy', 'max_drawdown'], 8 / (10 * 1.01) - 1)
        self.assertAlmostEqual(report.loc['cash', 'net_return'], 0)

        quotes['A'] = quotes['A'].drop(20261201)
        report = evaluate(signals, sessions, quotes, 0.01)
        self.assertTrue(report['blocked_by_exit'].eq(1).all())
        self.assertTrue(report['net_return'].isna().all())


if __name__ == '__main__':
    unittest.main()

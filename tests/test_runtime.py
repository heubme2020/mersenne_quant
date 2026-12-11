import argparse
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

import quant_runtime
import refresh_candidates
import refresh_models


class IndicatorTests(unittest.TestCase):
    def test_fill_is_chronological_and_keeps_zero(self):
        config = SimpleNamespace(MYSQL_DSN='mysql+pymysql://localhost/test', FMP_TOKEN='')
        with patch.dict(sys.modules, {'config_local': config}):
            from write_stock_data import _FFILL_COLS, _merge_indicator_financials

        keys = ['symbol', 'endDate']
        balance = pd.DataFrame([
            ('B', '20240630', 80.0), ('A', '20240930', None),
            ('A', '20240331', 15.0), ('A', '20240630', 0.0),
            ('B', '20240331', None), ('A', '20241231', None),
        ], columns=[*keys, 'totalAssets'])
        for name in _FFILL_COLS:
            if name != 'totalAssets':
                balance[name] = None
        income = balance[keys].assign(grossProfit=[None, None, 5.0, 0.0, None, None])
        cashflow = balance[keys].assign(commonDividendsPaid=[None, None, 9.0, 0.0, None, None])
        merged = _merge_indicator_financials(income, balance, cashflow).set_index(keys)
        self.assertEqual(merged.loc[('A', '20240630'), 'totalAssets'], 0)
        self.assertEqual(merged.loc[('A', '20240930'), 'totalAssets'], 0)
        self.assertTrue(pd.isna(merged.loc[('B', '20240331'), 'totalAssets']))
        self.assertTrue(pd.isna(merged.loc[('A', '20240930'), 'grossProfit']))
        self.assertTrue(pd.isna(merged.loc[('A', '20240930'), 'commonDividendsPaid']))
        self.assertEqual(merged.loc[('A', '20240630'), 'commonDividendsPaid'], 0)

    def test_quarter_end_date_rounds_up_to_the_quarter_end(self):
        config = SimpleNamespace(MYSQL_DSN='mysql+pymysql://localhost/test', FMP_TOKEN='')
        with patch.dict(sys.modules, {'config_local': config}):
            from write_stock_data import get_quarter_end_date

        self.assertEqual(get_quarter_end_date('20250331'), '20250331')
        self.assertEqual(get_quarter_end_date('20250330'), '20250331')   # 差一天 Q1 -> 向上归 Q1 末
        self.assertEqual(get_quarter_end_date('20241230'), '20241231')   # 差一天 Q4 -> 向上归 Q4 末
        self.assertEqual(get_quarter_end_date('20240930'), '20240930')
        self.assertEqual(get_quarter_end_date('20250515'), '20250630')   # 季中 -> 本季末


class CandidateReplayTests(unittest.TestCase):
    def test_daily_one_stage_runs_buffett_without_the_research_study(self):
        seed = Path('one.pt')
        with redirect_stdout(io.StringIO()), \
             patch.object(refresh_candidates, 'import_from_path') as module, \
             patch('cash_flow_study.capture_market') as capture:
            refresh_candidates.refresh_one_predict('US', 20261127, seed)
            capture.assert_not_called()
            module.return_value.refresh_buy.assert_called_once_with('US', target_date=20261127, model_path=seed)
            module.return_value.write_buy_candidates.assert_not_called()

    def test_daily_capture_replays_saved_selection_without_refresh_or_email(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()) as output:
            root = Path(temporary)
            date = datetime.now().strftime('%Y%m%d')
            for suffix, symbol in [('', 'CN.EX'), ('_us', 'US.EX')]:
                (root / f'buy_predict{suffix}.csv').write_text(
                    f'date,symbol,buffett,up_down\n{date},{symbol},1,1\n', encoding='utf-8')
            europe = [f'EU{i}.PA' for i in range(5)]
            (root / 'buy_predict_eu.csv').write_text('date,symbol,buffett,up_down\n' + ''.join(
                f'{date},{symbol},{5 - i},{5 - i}\n' for i, symbol in enumerate(europe)), encoding='utf-8')
            seed = root / 'seed.pt'
            seed.write_bytes(b'weights')
            model_paths = {name: seed for name in quant_runtime.MODEL_NAMES}
            with patch.object(refresh_candidates, 'ROOT', root), \
                 patch.object(refresh_candidates, 'active_models', return_value=('test', model_paths)), \
                 patch.object(refresh_candidates, 'update_data') as update, \
                 patch.object(refresh_candidates, 'append_data') as append, \
                 patch.object(refresh_candidates, 'refresh_us_valuation',
                              return_value={'date': int(date), 'rows': []}) as valuation, \
                 patch.object(refresh_candidates, 'refresh_valuation',
                              return_value={'date': int(date), 'rows': []}) as europe_valuation, \
                 patch.object(refresh_candidates, 'refresh_seven_predict') as seven, \
                 patch.object(refresh_candidates, 'refresh_three_predict'), \
                 patch.object(refresh_candidates, 'refresh_zero_predict'), \
                 patch.object(refresh_candidates, 'refresh_schloss',
                              return_value=pd.DataFrame({'date': [int(date)]})), \
                 patch.object(refresh_candidates, 'refresh_two_predict'), \
                 patch.object(refresh_candidates, 'refresh_one_predict', return_value=None) as one, \
                 patch.object(refresh_candidates, '_send_mail') as mail:
                refresh_candidates.send_candidates(no_mail=True)
                self.assertEqual([call.args[0] for call in seven.call_args_list], ['US', 'CN', 'EU'])
                self.assertEqual([call.kwargs['model_path'] for call in seven.call_args_list], [seed] * 3)
                self.assertEqual([call.kwargs['model_path'] for call in one.call_args_list], [seed] * 3)
                valuation.assert_called_once_with(root / 'data')
                europe_valuation.assert_called_once_with('EU', root / 'data')
                update.reset_mock()
                append.reset_mock()
                one.reset_mock()
                (root / 'buy_predict.csv').write_text('live data changed', encoding='utf-8')
                refresh_candidates.send_candidates(date)
                self.assertIn('CN.EX', output.getvalue().split('快照 ')[-1])
                update.assert_not_called()
                append.assert_not_called()
                one.assert_not_called()
                mail.assert_not_called()
                snapshot, manifest = refresh_candidates.load_candidate_snapshot(date)
                self.assertEqual(manifest['model_release'], 'test')
                self.assertEqual(manifest['markets']['US']['valuation_sha256'],
                                 quant_runtime.sha256(snapshot / 'US_valuation.json'))
                self.assertEqual(manifest['markets']['EU']['valuation_sha256'],
                                 quant_runtime.sha256(snapshot / 'EU_valuation.json'))
                sections = manifest['body'].split('\n\n')
                self.assertEqual([section.splitlines()[0] for section in sections], ['America:', 'China:', 'Europe:'])
                self.assertEqual({line.split(': ')[1] for line in sections[2].splitlines()[1:]}, set(europe))
                legacy = {**manifest, 'markets': {m: v for m, v in manifest['markets'].items() if m != 'EU'}}
                quant_runtime.write_json(snapshot / 'manifest.json', legacy)
                self.assertEqual(refresh_candidates.load_candidate_snapshot(date)[1], legacy)
                quant_runtime.write_json(snapshot / 'manifest.json', manifest)
                self.assertEqual((root / 'buy_predict.csv').read_text(), 'live data changed')
                (snapshot / 'buy_predict.csv').write_text('corrupt', encoding='utf-8')
                with self.assertRaisesRegex(ValueError, '校验失败'):
                    refresh_candidates.send_candidates(date)
                with self.assertRaises(FileNotFoundError):
                    refresh_candidates.send_candidates('20000101')
                with self.assertRaises(ValueError):
                    refresh_candidates.send_candidates('20260230')

    def test_default_email_includes_only_buffett_and_deduplicates_the_picks(self):
        class Sunday(datetime):
            @classmethod
            def now(cls, tz=None):
                return cls(2026, 11, 29, 8, tzinfo=tz)

        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            date = 20261127
            for market, suffix in refresh_candidates.MARKET_SUFFIX.items():
                symbols = [f'{market}{i}.EX' for i in range(5)]
                pd.DataFrame({'date': date, 'symbol': symbols, 'buffett': range(5), 'up_down': range(5),
                              'close': 10.0, 'netAssetValuePerShare': 5.0, 'dcf': 2.0, 'schloss': 0.5,
                              refresh_candidates.BUFFETT_GP_CHANGE: [-1.5, -0.5, 0.5, 1.5, 2.5]}
                             ).to_csv(root / f'buy_predict{suffix}.csv', index=False)

            with patch.object(refresh_candidates, 'ROOT', root), \
                 patch.object(refresh_candidates, 'datetime', SimpleNamespace(datetime=Sunday)), \
                 patch.object(refresh_candidates, '_picks_path', return_value=root / 'last_sent_picks.json'), \
                 patch.object(refresh_candidates, 'active_models', return_value=('test', {})), \
                 patch.object(refresh_candidates, 'refresh', return_value={}) as refresh, \
                 patch.object(refresh_candidates, '_send_mail') as mail:
                refresh_candidates.send_candidates()
                refresh.assert_called_once_with(model_paths={}, skip_data=False)
                subject, body = mail.call_args.args
                self.assertEqual(subject, '20261127:推的票')
                self.assertIn('US4.EX', body)
                self.assertNotIn('FCFF', body)
                self.assertNotIn('安全边际', body)
                self.assertNotIn('行情日', body)
                sections = body.split('\n\n')
                self.assertEqual([section.splitlines()[0] for section in sections], ['America:', 'China:', 'Europe:'])
                for section in sections:
                    rows = section.splitlines()[1:]
                    self.assertEqual([row.split(':')[0] for row in rows[:5]], ['1', '3', '7', '31', '127'])
                    self.assertEqual(rows[5:7], ['Buffett 分项',
                                                '股票 | 预测自由现金流 | 净流动资产 | 毛利变化贡献（×31） | 总分'])
                self.assertIn('US4.EX | 1.000 | 0.500 | 2.500 | 4.000', sections[0].splitlines())
                self.assertEqual(sections[0].count('US4.EX | 1.000'), 1)
                snapshot, manifest = refresh_candidates.load_candidate_snapshot('20261129')
                self.assertEqual(set(manifest['picks']['EU']), {f'EU{i}.EX' for i in range(5)})
                self.assertEqual(manifest['valuation_method'], 'buffett')
                self.assertEqual(manifest['body'], body)
                self.assertFalse(list(snapshot.glob('*_signals.csv')))
                self.assertFalse(list(snapshot.glob('*_margin_scores.csv')))
                refresh_candidates.send_candidates()
                mail.assert_called_once()


class ReleaseTests(unittest.TestCase):
    def test_train_requires_metrics_and_uses_staged_output(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            train_dir = root / 'zero' / 'train'
            train_dir.mkdir(parents=True)
            sample = train_dir / 'sample.h5'
            pd.DataFrame({'first': [4.0], 'second': [2.0], 'divEquity100': [1.0]}).to_hdf(sample, key='data')
            seed = root / 'active.pt'
            seed.write_bytes(b'active')
            target = root / 'staged.pt'

            def launch(command, *, cwd, env, stdout, stderr):
                self.assertEqual(env['QUANT_TRAIN_SEED'], str(seed))
                self.assertEqual(env['QUANT_TRAIN_OUTPUT'], str(target))
                self.assertIn('QUANT_TRAIN_RANDOM_SEED', env)
                target.write_bytes(b'staged')
                stdout.write('loaded existing ZERO model:\nvalidate loss: 2.0\n')
                if metrics:
                    stdout.write('[TEST] 逐日IC=+0.2  逐日ICIR=+0.4\n')
                return object()

            with patch.object(refresh_models, 'ROOT', str(root)), \
                 patch.object(refresh_models, 'LOG_DIR', str(root)), \
                 patch.object(refresh_models.subprocess, 'Popen', side_effect=launch), \
                 patch.object(refresh_models, '_watch', return_value=(0, False)), \
                 patch.object(refresh_models, 'sh', return_value=(0, 0, None)) as smoke:
                cfg = refresh_models.MODELS['zero']
                metrics = False
                self.assertIsNone(refresh_models.run_one('zero', cfg, seed, target))
                smoke.assert_not_called()
                self.assertTrue(sample.exists())
                target = root / 'retry.pt'
                metrics = True
                result = refresh_models.run_one('zero', cfg, seed, target)
                self.assertEqual(result['schema']['features'], ['first', 'second'])
                self.assertEqual(result['schema']['labels'], ['divEquity100'])
                self.assertEqual(seed.read_bytes(), b'active')

    def test_failure_keeps_prior_release_and_subset_preserves_inherited_weights(self):
        with tempfile.TemporaryDirectory() as temporary, redirect_stdout(io.StringIO()):
            root = Path(temporary)
            names = quant_runtime.MODEL_NAMES
            for name in names:
                folder = root / name
                folder.mkdir()
                (folder / f'{name}.pt').write_bytes(name.encode())

            def train(name, config, seed, target, dry=False):
                if name == 'two':
                    return None
                target.write_bytes(b'new one')
                return dict(model=name, sha256=quant_runtime.sha256(target),
                            val_name='val_loss', val=1, ic_name='ic', ic=0.5,
                            icir_name='icir', icir=0.5, log='test.log')

            args = argparse.Namespace(stage='train', skip_h5=False, skip_export=False,
                                      only=['one', 'two'], dry_run=False)
            with patch.object(refresh_models, 'ROOT', str(root)), \
                 patch.object(refresh_models, 'RESULTS', str(root / 'results.csv')), \
                 patch.object(refresh_models, 'run_one', side_effect=train), \
                 patch.object(refresh_models, 'sh', return_value=(0, 0, None)):
                self.assertFalse(refresh_models.stage_training(args))
                self.assertEqual(quant_runtime.active_models(root)[0], 'legacy')
                args.only = ['one']
                self.assertTrue(refresh_models.stage_training(args))
                release, paths = quant_runtime.active_models(root)
                self.assertEqual(paths['one'].read_bytes(), b'new one')
                self.assertEqual(paths['two'].read_bytes(), b'two')
                self.assertNotEqual(release, 'legacy')
                refresh_models.activate_release(root, 'legacy')
                self.assertEqual(quant_runtime.active_models(root)[1]['one'].read_bytes(), b'one')
                paths['one'].write_bytes(b'corrupt')
                with self.assertRaisesRegex(ValueError, '校验失败'):
                    refresh_models.activate_release(root, release)
                self.assertEqual(quant_runtime.active_models(root)[0], 'legacy')

    def test_lock_released_after_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            lock_path = Path(temporary) / 'job.lock'
            with self.assertRaisesRegex(RuntimeError, 'already'):
                with quant_runtime.job_lock(lock_path):
                    with self.assertRaisesRegex(RuntimeError, '另一个任务'):
                        with quant_runtime.job_lock(lock_path):
                            self.fail('overlapping lock acquired')
                    raise RuntimeError('already failed')
            with quant_runtime.job_lock(lock_path):
                pass


if __name__ == '__main__':
    unittest.main()

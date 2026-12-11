"""Capture comparable selection signals from local data and evaluate them forward."""

import argparse
import contextlib
import datetime
import json
import tempfile
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from quant_runtime import ROOT, active_models, job_lock, run_id, sha256, write_json
from refresh_candidates import import_from_path
from market_config import MARKET_EXCHANGES
from us_valuation import (
    QUOTE_CURRENCIES, load_valuation, recent_prices, refresh_us_valuation, refresh_valuation,
    valuation_frame,
)
from stock_selection import (
    HORIZONS, TURNOVER_HISTORY_DAYS, VALUATION_POOL_SIZES, above_median, candidate_pool, horizon_score,
    median_daily_turnover, pick_candidates, ranked,
)


DEFAULT_MARKETS = ('CN', 'US')
MARKET_ZONE = {'CN': 'Asia/Shanghai', 'US': 'America/New_York', 'EU': 'Europe/Paris'}
SCREENS = ('dcf', 'growth_death', 'zero')
BASELINE_GP = 'gross_profit_median_to_price'
VALUE_FIRST = 'value_first_combined'
FUNNEL_PAIR = ('union_combined', VALUE_FIRST)
ROBUST_VALUE_FIRST = 'robust_value_first_combined'
VALUATION_PAIR = (VALUE_FIRST, ROBUST_VALUE_FIRST)
NEW_STRATEGIES = {ROBUST_VALUE_FIRST, 'value_first_matched'}


def capture_scores(market, paths, us_valuation=None):
    modules = {
        name: import_from_path(f'study_{name}', ROOT / name / filename)
        for name, filename in (
            ('seven', 'get_seven_predict.py'), ('three', 'get_three_predict.py'),
            ('zero', 'get_zero_predict.py'), ('schloss', 'get_schloss.py'),
            ('two', 'get_two_predict.py'), ('one', 'get_one_predict.py'),
        )
    }
    schloss = modules['schloss'].refresh_schloss(market, write=False, us_valuation=us_valuation)
    if schloss.empty:
        raise ValueError(f'{market} 当日没有净流动资产估值输入')
    target_date = int(schloss['date'].max())
    seven = modules['seven'].refresh_dcf(market, model_path=paths['seven'], write=False,
                                        us_valuation=schloss if market == 'CN' else us_valuation)
    three = modules['three'].refresh_growth_death(
        market, model_path=paths['three'], seven_data=seven, screen=False, write=False)
    zero = modules['zero'].refresh_zero(
        market, model_path=paths['zero'], three_data=three, screen=False, write=False)
    two = modules['two'].get_two_candidates(
        market, target_date=target_date, model_path=paths['two'], zero_data=zero, schloss_data=schloss,
        screen=False, write=False, us_valuation=us_valuation)
    return modules['one'].get_one_candidates(
        market, target_date=target_date, model_path=paths['one'], two_data=two, pool='all', write=False)


def common_scores(scores, market):
    required = [BASELINE_GP, 'netAssetValuePerShare', 'dividend_persistence']
    scores = scores.loc[np.isfinite(scores[required]).all(axis=1)].copy()
    if scores.empty or scores['date'].nunique() != 1:
        raise ValueError(f'{market} 对照需要单一交易日和完整的共同样本')
    return scores


def screen_stages(scores, columns):
    for col in columns:
        scores = above_median(scores, col)
        yield col, scores


def limit_pool(pool, mode):
    return candidate_pool(pool.assign(up_down=pool['up_down_gp']), mode)


def compare(scores, market):
    """Compare on the intersection with a full four-quarter gross-profit history."""
    scores = common_scores(scores, market)
    date = int(scores['date'].iloc[0])
    scores['book_to_price'] = scores['netAssetValuePerShare'] / scores['close']
    scores['baseline'] = scores[['book_to_price', BASELINE_GP]].rank(pct=True).mean(axis=1)
    scores['fcf_rank'] = (scores['dcf'] * scores['book_to_price']).rank(pct=True)
    scores['ncav_rank'] = scores['schloss'].rank(pct=True)
    scores['gp_change_rank'] = scores['up_down_gp'].rank(pct=True)
    size_ranks = scores.set_index('symbol')['market_cap'].rank(pct=True)
    scores['baseline_plus_fcf'] = (2 * scores['baseline'] + scores['fcf_rank']) / 3
    scores['baseline_plus_ncav'] = (2 * scores['baseline'] + scores['ncav_rank']) / 3
    scores['baseline_plus_gp_change'] = (2 * scores['baseline'] + scores['gp_change_rank']) / 3
    scores['buffett_no_gp_change'] = scores['buffett'] - 7 * scores['up_down_gp'] / 100
    scores['robust_value'] = scores[['book_to_price', BASELINE_GP, 'schloss']].rank(pct=True).mean(axis=1)

    def screen(columns):
        return list(screen_stages(scores, columns))[-1][1]

    def combined(pool, reference=None):
        return pool.assign(up_down=horizon_score(pool, reference=reference))

    gated = screen(SCREENS)
    improvement = combined(limit_pool(gated, 'improvement'))
    union = combined(limit_pool(gated, 'union'))
    # Use the original pool's timing scale so only admission changes.
    value_first = combined(ranked(scores, 'buffett').head(VALUATION_POOL_SIZES[0]),
                           reference=union if not union.empty else None)
    robust_first = combined(ranked(scores, 'robust_value').head(VALUATION_POOL_SIZES[0]),
                            reference=union if not union.empty else None)
    cases = [
        ('baseline', scores, 'baseline', 'valuation'),
        ('baseline_plus_fcf', scores, 'baseline_plus_fcf', 'valuation'),
        ('baseline_plus_ncav', scores, 'baseline_plus_ncav', 'valuation'),
        ('baseline_plus_gp_change', scores, 'baseline_plus_gp_change', 'valuation'),
        ('improvement_combined', improvement, 'buffett', 'combined'),
        ('union_combined', union, 'buffett', 'combined'),
        (VALUE_FIRST, value_first, 'buffett', 'combined'),
        ('value_first_matched', value_first, 'buffett', 'matched'),
        (ROBUST_VALUE_FIRST, robust_first, 'robust_value', 'combined'),
        ('union_matched', union, 'buffett', 'matched'),
        ('union_valuation', union, 'buffett', 'valuation'),
        ('union_no_gp_change', union, 'buffett_no_gp_change', 'combined'),
        ('no_gp_gate', combined(gated), 'buffett', 'combined'),
        ('dividend_persistence_gate',
         combined(limit_pool(screen(('dcf', 'growth_death', 'dividend_persistence')), 'union')),
         'buffett', 'combined'),
    ]
    for col in SCREENS:
        pool = screen([score for score in SCREENS if score != col])
        cases.append((f'no_{col}_gate', combined(limit_pool(pool, 'union')), 'buffett', 'combined'))
    result = []
    for name, pool, valuation, timing in cases:
        picks = pick_candidates(pool, valuation, timing, distinct=market == 'EU') or [None] * len(HORIZONS)
        for horizon, symbol in zip(HORIZONS, picks):
            result.append({'market': market, 'date': date, 'strategy': name, 'horizon': horizon,
                           'symbol': symbol, 'universe': len(scores), 'pool_size': len(pool),
                           'market_cap_percentile': size_ranks.get(symbol, np.nan)})
    return pd.DataFrame(result)


def latest_scores(market):
    signals = load_signals(market)
    latest = signals.loc[signals['date'].eq(signals['date'].max())].iloc[0]
    archive = ROOT / 'candidate_runs' / 'studies' / latest['run']
    manifest = json.loads((archive / 'manifest.json').read_text(encoding='utf-8'))
    scores_path = archive / f'{market}_scores.csv'
    checksum = manifest['markets'][market].get('scores_sha256')
    if checksum and sha256(scores_path) != checksum:
        raise ValueError(f'评分快照校验失败 {scores_path}')
    scores = pd.read_csv(scores_path)
    if not scores['date'].eq(latest['date']).all():
        raise ValueError(f'{market} 评分日期与信号归档不一致')
    return common_scores(scores, market)


def funnel_audit(markets):
    rows = []
    for market in markets:
        scores = latest_scores(market)
        date = int(scores['date'].iloc[0])
        valued = ranked(scores, 'buffett')
        value_ranks = pd.Series(range(1, len(valued) + 1), index=valued['symbol'])
        stages = list(screen_stages(scores, SCREENS))
        stages = [('eligible', scores), *stages,
                  ('union_combined', limit_pool(stages[-1][1], 'union')),
                  (VALUE_FIRST, valued.head(VALUATION_POOL_SIZES[0]))]
        picks = compare(scores, market)
        for stage, pool in stages:
            ranks = pool['symbol'].map(value_ranks)
            row = {'market': market, 'date': date, 'stage': stage,
                   'pool_size': len(pool), 'top_31': int(ranks.le(31).sum()),
                   'top_127': int(ranks.le(127).sum())}
            for signal in picks.loc[picks['strategy'].eq(stage)].itertuples():
                row[f'pick_{signal.horizon}'] = signal.symbol
                row[f'value_rank_{signal.horizon}'] = value_ranks.get(signal.symbol, np.nan)
            rows.append(row)
    return pd.DataFrame(rows)


def capture(markets, *, cached_valuation=False):
    directory = ROOT / 'candidate_runs' / 'studies'
    directory.mkdir(parents=True, exist_ok=True)
    outputs = []
    with job_lock(ROOT / '.quant_locks' / 'market_data.lock'):
        release, paths = active_models()
        model_hashes = {name: sha256(path) for name, path in paths.items()}
        for market in markets:
            print(f'{market} 开始生成研究快照', flush=True)
            with tempfile.TemporaryDirectory(dir=directory, prefix='.tmp-') as temporary:
                folder = Path(temporary)
                with (folder / f'{market}.log').open('w', encoding='utf-8') as log, \
                     contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                    if market in QUOTE_CURRENCIES and cached_valuation:
                        date, _, _ = recent_prices(ROOT / 'data', market=market)
                        verified = load_valuation(market, ROOT / 'data', target_date=date)
                        verified.to_csv(folder / f'{market}_valuation.csv', index=False)
                        scores = capture_scores(market, paths, verified)
                    elif market == 'US':
                        valuation = refresh_us_valuation(ROOT / 'data')
                        write_json(folder / 'US_valuation.json', valuation)
                        scores = capture_scores(market, paths, valuation_frame(valuation))
                    elif market == 'EU':
                        valuation = refresh_valuation(market, ROOT / 'data')
                        write_json(folder / 'EU_valuation.json', valuation)
                        scores = capture_scores(market, paths, valuation_frame(valuation))
                    else:
                        scores = capture_scores(market, paths)
                captured_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
                scores.to_csv(folder / f'{market}_scores.csv', index=False)
                signals = compare(scores, market)
                name = f'{market}_signals.csv'
                signals.to_csv(folder / name, index=False)
                if any(sha256(path) != model_hashes[name] for name, path in paths.items()):
                    raise RuntimeError('生成研究快照期间模型文件发生变化')
                date = int(signals['date'].iloc[0])
                write_json(folder / 'manifest.json', {
                    'model_release': release, 'model_sha256': model_hashes,
                    'markets': {market: {'date': date, 'sha256': sha256(folder / name),
                                         'scores_sha256': sha256(folder / f'{market}_scores.csv'),
                                         'captured_at': captured_at}},
                })
                output = directory / run_id()
                folder.rename(output)
            outputs.append(output)
            print(f'{market} {date}，全量 {len(scores)} 只，共同样本 {signals["universe"].iloc[0]} 只',
                  flush=True)
            print(output, flush=True)
    return outputs


def load_signals(market, *, strategies=None, studies=None):
    if studies is None:
        studies = ROOT / 'candidate_runs' / 'studies'
    frames = []
    for path in sorted(studies.glob('*/manifest.json')):
        if path.parent.name.startswith('.'):
            continue
        entry = json.loads(path.read_text(encoding='utf-8'))['markets'].get(market)
        if entry is None:
            continue
        signals = path.parent / f'{market}_signals.csv'
        if sha256(signals) != entry['sha256']:
            raise ValueError(f'信号快照校验失败 {signals}')
        frame = pd.read_csv(signals)
        if not frame['date'].eq(entry['date']).all():
            raise ValueError(f'信号日期与清单不一致 {signals}')
        if strategies is not None:
            if not set(strategies).issubset(frame['strategy']):
                continue
            frame = frame.loc[frame['strategy'].isin(strategies)].copy()
        captured_at = datetime.datetime.fromisoformat(entry['captured_at'])
        local_date = int(captured_at.astimezone(ZoneInfo(MARKET_ZONE[market])).strftime('%Y%m%d'))
        frame['available_after'] = max(local_date, entry['date'])
        frame['captured_at'] = captured_at
        frame['run'] = path.parent.name
        frames.append(frame)
    if not frames:
        if strategies is not None:
            raise ValueError(f'{market} 尚无包含全部指定策略的前瞻归档')
        raise ValueError(f'{market} 没有研究快照')
    signals = pd.concat(frames, ignore_index=True).sort_values('captured_at', kind='stable')
    first_run = signals.drop_duplicates('date').set_index('date')['run']
    return signals.loc[signals['date'].map(first_run).eq(signals['run'])]


def load_quotes(market, symbols, first_date):
    parts = []
    sessions = set()
    for exchange in MARKET_EXCHANGES[market]:
        path = ROOT / 'data' / exchange / f'daily_{exchange.lower()}.csv'
        for chunk in pd.read_csv(path, usecols=['symbol', 'date', 'open', 'close', 'volume'],
                                 chunksize=250_000):
            chunk = chunk.loc[chunk['date'].gt(first_date)]
            sessions.update(chunk['date'].dropna().unique())
            parts.append(chunk.loc[chunk['symbol'].isin(symbols)])
    quotes = pd.concat(parts, ignore_index=True).drop_duplicates(['symbol', 'date'], keep='last')
    by_symbol = {s: frame.set_index('date') for s, frame in quotes.groupby('symbol')}
    return np.array(sorted(sessions)), by_symbol


def median_turnover(market, prices, signal_date):
    parts = []
    start = pd.Timestamp(str(signal_date)) - pd.Timedelta(days=TURNOVER_HISTORY_DAYS)
    first_date = int(start.strftime('%Y%m%d'))
    for exchange in MARKET_EXCHANGES[market]:
        path = ROOT / 'data' / exchange / f'daily_{exchange.lower()}.csv'
        for chunk in pd.read_csv(path, usecols=['symbol', 'date', 'close', 'volume'],
                                 chunksize=250_000):
            keep = chunk['date'].between(first_date, signal_date) & chunk['symbol'].isin(prices.index)
            parts.append(chunk.loc[keep])
    return median_daily_turnover(pd.concat(parts, ignore_index=True), prices, signal_date)


def liquidity_audit(markets, *, min_turnover=None):
    if min_turnover is not None and (not np.isfinite(min_turnover) or min_turnover <= 0):
        raise ValueError('最低成交额必须是有限正数')
    rows = []
    for market in markets:
        scores = latest_scores(market)
        signals = compare(scores, market)
        prices = scores.set_index('symbol')['close']
        if min_turnover is None:
            prices = prices.reindex(signals['symbol'].dropna().unique())
        turnover = median_turnover(market, prices, int(scores['date'].iloc[0]))
        rows.append(signals.assign(min_turnover=0, median_turnover_20=signals['symbol'].map(turnover)))
        if min_turnover is not None:
            eligible = scores.loc[scores['symbol'].map(turnover).ge(min_turnover)]
            filtered = compare(eligible, market)
            rows.append(filtered.assign(min_turnover=min_turnover,
                                        median_turnover_20=filtered['symbol'].map(turnover)))
    return pd.concat(rows, ignore_index=True)


def trade_path(symbol, days, quotes, cost):
    """Buy at the next session open and sell at the open h sessions later."""
    if pd.isna(symbol) or symbol not in quotes:
        return 'cash', np.ones(len(days))
    window = quotes[symbol].reindex(days)
    opens = window['open'].where(window['open'].gt(0) & window['volume'].gt(0))
    opens = opens.where(np.isfinite(opens))
    if pd.isna(opens.iloc[0]):
        return 'cash', np.ones(len(days))
    if pd.isna(opens.iloc[-1]):
        return 'pending_exit', None
    price = opens.iloc[0]
    closes = window['close'].where(window['close'].gt(0) & np.isfinite(window['close']))
    marks = closes.ffill().fillna(price).to_numpy(dtype=float, copy=True)
    marks[-1] = opens.iloc[-1] * (1 - cost)
    return 'filled', marks / (price * (1 + cost))


def evaluate(signals, sessions, quotes, cost):
    """Pair strategies on identical non-overlapping entry and exit dates."""
    results = []
    for horizon, rows in signals.groupby('horizon', sort=True):
        strategies = sorted(rows['strategy'].unique())
        nav = {name: [1.0] for name in strategies}
        period_returns = {name: [] for name in strategies}
        fills = {name: 0 for name in strategies}
        pending_exit = 0
        pending_prices = 0
        next_start = 0
        for _, slate in rows.groupby('date', sort=True):
            if set(slate['strategy']) != set(strategies):
                raise ValueError('同一交易日缺少对照策略')
            start = sessions.searchsorted(slate['available_after'].max(), side='right')
            if start < next_start:
                continue
            end = start + int(horizon)
            if end >= len(sessions):
                pending_prices += 1
                continue
            days = sessions[start:end + 1]
            paths = {name: trade_path(symbol, days, quotes, cost)
                     for name, symbol in zip(slate['strategy'], slate['symbol'])}
            if any(status == 'pending_exit' for status, _ in paths.values()):
                pending_exit = 1
                break
            for name, (status, path) in paths.items():
                nav[name].extend(nav[name][-1] * path)
                period_returns[name].append(path[-1] - 1)
                fills[name] += status == 'filled'
            next_start = end
        for name in strategies:
            values = np.array(nav[name])
            periods = len(period_returns[name])
            results.append({
                'strategy': name, 'horizon': horizon, 'periods': periods, 'filled': fills[name],
                'pending_prices': pending_prices, 'blocked_by_exit': pending_exit,
                'net_return': values[-1] - 1 if periods else np.nan,
                'max_drawdown': (values / np.maximum.accumulate(values) - 1).min() if periods else np.nan,
                'worst_period': min(period_returns[name], default=np.nan),
                'round_trips_per_period': fills[name] / periods if periods else np.nan,
            })
    return pd.DataFrame(results)


def backtest(markets, cost_bps, *, strategies=None, studies=None):
    if not np.isfinite(cost_bps) or not 0 <= cost_bps < 10_000:
        raise ValueError('单边成本必须在 0 到 10000 基点之间')
    parts = []
    for market in markets:
        signals = load_signals(market, strategies=strategies, studies=studies)
        if strategies is None:
            signals = signals.loc[~signals['strategy'].isin({VALUE_FIRST, *NEW_STRATEGIES})]
        sessions, quotes = load_quotes(market, set(signals['symbol'].dropna()),
                                       signals['available_after'].min())
        result = evaluate(signals, sessions, quotes, cost_bps / 10_000)
        parts.append(result.assign(market=market, cost_bps=cost_bps))
    return pd.concat(parts, ignore_index=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--market', choices=MARKET_EXCHANGES, action='append',
                        help='可重复指定，默认 A 股和美股')
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--backtest', action='store_true', help='评估已归档的研究快照')
    mode.add_argument('--funnel-audit', action='store_true', help='审计最新评分归档的漏斗与五档选票')
    mode.add_argument('--liquidity-audit', action='store_true', help='报告各策略选票的近 20 日成交额中位数')
    mode.add_argument('--funnel-backtest', action='store_true', help='评估现有漏斗与估值优先方案的前瞻归档')
    mode.add_argument('--valuation-backtest', action='store_true', help='在估值优先架构中对照原估值和稳健估值')
    parser.add_argument('--cost-bps', type=float, help='回测的单边成交成本，单位为基点')
    parser.add_argument('--cached-valuation', action='store_true', help='采集时复用当日已核验的本地估值')
    parser.add_argument('--min-turnover', type=float, help='流动性审计的成交额门槛，按市场计价币种')
    args = parser.parse_args()
    if args.min_turnover is not None and not args.liquidity_audit:
        parser.error('--min-turnover 需要与 --liquidity-audit 一起使用')
    markets = tuple(dict.fromkeys(args.market or DEFAULT_MARKETS))
    if args.funnel_audit:
        print(funnel_audit(markets).fillna('').to_csv(index=False), end='')
    elif args.liquidity_audit:
        print(liquidity_audit(markets, min_turnover=args.min_turnover).to_csv(index=False), end='')
    elif args.backtest or args.funnel_backtest or args.valuation_backtest:
        if args.cost_bps is None:
            parser.error('回测需要指定 --cost-bps')
        pair = FUNNEL_PAIR if args.funnel_backtest else VALUATION_PAIR if args.valuation_backtest else None
        print(backtest(markets, args.cost_bps, strategies=pair).to_csv(index=False), end='')
    else:
        capture(markets, cached_valuation=args.cached_valuation)

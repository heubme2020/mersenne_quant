"""Candidate eligibility and ranking rules shared by production and studies."""

import numpy as np
import pandas as pd

from market_config import MIN_MEDIAN_TURNOVER


HORIZONS = (1, 3, 7, 31, 127)
VALUATION_POOL_SIZES = (127, 31, 7, 3, 1)
MIN_CLOSE = 1.0
TURNOVER_SESSIONS = 20
TURNOVER_HISTORY_DAYS = 90
# zero（未来7季「季度派息/净资产×100」最大值）筛选阈值：只保留 > π 的股票。
# 原为 above_median（相对中位数门），改为绝对阈值后按绝对分红能力过滤。阈值 π（2026-12-11 用户改）。
ZERO_SCREEN_THRESHOLD = np.pi


def latest_financial_scores(frame, score):
    rows = frame.dropna(subset=['symbol', 'endDate']).sort_values('endDate', ascending=False, kind='stable')
    rows = rows.drop_duplicates('symbol')
    return rows.loc[np.isfinite(rows[score].to_numpy(dtype=float))].reset_index(drop=True)


def above_median(frame, score):
    return frame.loc[frame[score] > frame[score].median()]


def valuation_inputs(schloss, financial_scores, date, *, screen):
    prices = latest_financial_scores(schloss.loc[schloss['date'].eq(date)], 'schloss')
    financial = latest_financial_scores(financial_scores, 'zero')
    rows = prices.merge(financial, on=['symbol', 'endDate'], validate='one_to_one')
    return rows.loc[rows['zero'] > ZERO_SCREEN_THRESHOLD] if screen else rows


def complete_valuation_rows(frame, *, require_gp_yield=True):
    required = ['up_down', 'dcf', 'schloss', 'close', 'totalAssetsPerShare']
    if require_gp_yield:
        required.append('gp_yield')
    rows = frame.loc[np.isfinite(frame[required].to_numpy(dtype=float)).all(axis=1)]
    return rows.loc[rows['close'].gt(0)]


def eligible_candidates(frame, date, scores):
    rows = frame.loc[frame['date'].eq(date) & frame['close'].ge(MIN_CLOSE)].dropna(subset=['symbol'])
    rows = rows.loc[np.isfinite(rows[['close', *scores]].to_numpy(dtype=float)).all(axis=1)]
    if 'endDate' in rows:
        rows = rows.sort_values('endDate', ascending=False, kind='stable')
    return rows.drop_duplicates('symbol').reset_index(drop=True)


def median_daily_turnover(quotes, prices, signal_date):
    """Estimate turnover from recent bars in the currency of the signal-day prices."""
    start = pd.Timestamp(str(signal_date)) - pd.Timedelta(days=TURNOVER_HISTORY_DAYS)
    first_date = int(start.strftime('%Y%m%d'))
    keep = quotes['date'].between(first_date, signal_date) & quotes['symbol'].isin(prices.index)
    quotes = quotes.loc[keep, ['symbol', 'date', 'close', 'volume']]
    quotes = quotes.drop_duplicates(['symbol', 'date'], keep='last').sort_values('date')
    quotes = quotes.groupby('symbol').tail(TURNOVER_SESSIONS)
    valid = (np.isfinite(quotes[['close', 'volume']]).all(axis=1)
             & quotes['close'].gt(0) & quotes['volume'].ge(0))
    turnover = (quotes['close'] * quotes['volume']).where(valid)
    stats = turnover.groupby(quotes['symbol']).agg(['median', 'count'])
    raw_close = quotes.loc[quotes['date'].eq(signal_date)].set_index('symbol')['close']
    scale = prices / raw_close.where(raw_close.gt(0))
    result = stats['median'].where(stats['count'].eq(TURNOVER_SESSIONS)) * scale
    return result.where(np.isfinite(result))


def tradable_candidates(frame, quotes, market, date, min_history, *, require_turnover):
    last = quotes.loc[quotes['date'].eq(date)]
    # European candidates' converted prices are checked in eligible_candidates.
    raw_close_ok = last['close'].gt(0) if market == 'EU' else last['close'].ge(MIN_CLOSE)
    last = last.loc[np.isfinite(last[['close', 'volume']]).all(axis=1) & raw_close_ok & last['volume'].gt(0)]
    history = quotes.groupby('symbol').size()
    valid = set(last['symbol']) & set(history.index[history.ge(min_history)])
    scores = ['up_down', 'buffett', 'dcf', 'schloss', 'growth_death', 'zero']
    eligible = eligible_candidates(frame.loc[frame['symbol'].isin(valid)], date, scores)
    turnover = median_daily_turnover(quotes, eligible.set_index('symbol')['close'], date)
    eligible['median_turnover_20'] = eligible['symbol'].map(turnover)
    if require_turnover:
        eligible = eligible.loc[eligible['median_turnover_20'].ge(MIN_MEDIAN_TURNOVER[market])]
    return eligible


def ranked(frame, score):
    return frame.sort_values([score, 'symbol'], ascending=[False, True])


def candidate_pool(frame, mode, valuation='buffett'):
    if mode == 'all':
        return frame
    size = VALUATION_POOL_SIZES[0]
    improvement = ranked(frame, 'up_down').head(size)
    if mode == 'improvement':
        return improvement
    if mode != 'union':
        raise ValueError(f'未知候选池 {mode}')
    valued = ranked(frame, valuation).head(size)
    return pd.concat([improvement, valued]).drop_duplicates('symbol')


def horizon_score(frame, reference=None):
    columns = [f'close_{h}' for h in HORIZONS]
    values = frame[columns]
    if reference is None:
        groups = values.groupby(frame['date'])
        mean = groups.transform('mean')
        std = groups.transform('std', ddof=0)
        aligned = (values - mean) / (std + 1e-8)
    else:
        groups = reference.groupby('date')[columns]
        mean = groups.mean().reindex(frame['date']).set_axis(frame.index)
        std = groups.std(ddof=0).reindex(frame['date']).set_axis(frame.index)
        aligned = ((values - mean) / (std + 1e-8)).mask(std.eq(0), 0.0)
    return aligned.sum(axis=1, min_count=len(HORIZONS))


def pick_candidates(frame, valuation='buffett', timing='combined', *, distinct=False):
    if frame.empty:
        return []
    valued = ranked(frame.loc[np.isfinite(frame[valuation].to_numpy(dtype=float))], valuation)
    slots = list(zip(HORIZONS, VALUATION_POOL_SIZES))
    if distinct:
        # Reserve the most restrictive valuation pools first.
        slots.reverse()
    picks = {}
    for horizon, size in slots:
        pool = valued.head(size)
        if distinct:
            pool = pool.loc[~pool['symbol'].isin(picks.values())]
        if pool.empty:
            picks[horizon] = None
            continue
        if timing == 'valuation':
            picks[horizon] = pool['symbol'].iloc[0]
            continue
        score = f'close_{horizon}' if timing == 'matched' else 'up_down'
        # Earlier archived CSVs contain only the aggregate timing score.
        if score not in pool.columns:
            score = 'up_down'
        picks[horizon] = pool.sort_values(score, ascending=False, kind='stable')['symbol'].iloc[0]
    return [picks[horizon] for horizon in HORIZONS]

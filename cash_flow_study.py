"""Capture and replay paired Buffett and normalized FCFF valuation signals."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import tempfile

import pandas as pd

from cash_flow_valuation import (FCFF_YIELD, MODEL_VERSION, PARAMETERS, VALUATION_METHODS,
                                 annual_source, scenario_values, valuation_inputs)
from margin_valuation import MARGIN_PARAMETERS, local_history, rank_shortlist, two_shortlist
from market_config import MARKET_SUFFIX, MIN_MEDIAN_TURNOVER
from quant_runtime import ROOT, active_models, job_lock, run_id, sha256, write_json
from selection_study import backtest
from stock_selection import HORIZONS, candidate_pool, horizon_score, pick_candidates, ranked


STUDIES = ROOT / 'candidate_runs' / 'valuation_studies'


def compare_on_common_pool(scores, inputs, market):
    audit = scores.merge(inputs, on='symbol', how='left', validate='one_to_one')
    floor = MIN_MEDIAN_TURNOVER[market]
    liquid = audit['median_turnover_20'].ge(floor)
    audit.loc[~liquid, 'valuation_exclusion'] = 'below_turnover_floor_or_missing'
    common = audit.loc[liquid & audit[FCFF_YIELD].notna()].copy()
    common['up_down'] = horizon_score(common)
    audit['comparison_timing'] = common['up_down']
    frames, signals = {}, []
    for method in VALUATION_METHODS:
        frame = candidate_pool(common.assign(up_down=common['up_down_gp']), 'union', valuation=method)
        frame = frame.assign(up_down=common['up_down'].reindex(frame.index))
        frames[method] = frame
        rank = pd.Series(range(1, len(common) + 1), index=ranked(common, method).index)
        audit[f'{method}_rank'] = rank.astype('Int64')
        audit[f'in_{method}_pool'] = audit.index.isin(frame.index)
        picks = pick_candidates(frame, valuation=method, distinct=market == 'EU')
        for horizon, symbol in zip(HORIZONS, picks or [None] * len(HORIZONS)):
            signals.append({'market': market, 'date': int(scores['date'].iloc[0]), 'strategy': method,
                            'horizon': horizon, 'symbol': symbol, 'universe': len(common), 'pool_size': len(frame)})
    signals = pd.DataFrame(signals)
    base_top = set(ranked(common, 'buffett').head(31)['symbol'])
    fcff_top = set(ranked(common, FCFF_YIELD).head(31)['symbol'])
    summary = {'scored': len(scores), 'liquid': int(liquid.sum()), 'common': len(common),
               'top_31_overlap': len(base_top & fcff_top),
               'positive_fcff': int(common[FCFF_YIELD].gt(0).sum()),
               'exclusions': {str(key): int(value) for key, value in audit['valuation_exclusion'].value_counts().items()}}
    return audit, frames, signals, summary


def capture_market(market, model_path, *, target_date=None, valuation_audit=None, include_margin=False):
    from refresh_candidates import import_from_path

    model_hash = sha256(model_path)
    two_path = ROOT / 'two' / f'two_predict{MARKET_SUFFIX[market]}.csv'
    two_hash = sha256(two_path)
    one = import_from_path('cash_flow_study_one', ROOT / 'one' / 'get_one_predict.py')
    scores = one.get_one_candidates(market, target_date=target_date, model_path=model_path, pool='all', write=False)
    signal_date = int(scores['date'].iloc[0])
    if market != 'CN' and valuation_audit is None:
        path = ROOT / 'data' / f'{market.lower()}_valuation_{signal_date}.json'
        valuation_audit = json.loads(path.read_text(encoding='utf-8'))
    if valuation_audit is not None and valuation_audit['date'] != signal_date:
        raise ValueError(f'{market} 估值核验日期与评分日期不同')
    data_dir = ROOT / 'data'
    shortlist = two_shortlist(pd.read_csv(two_path), signal_date) if include_margin else None
    symbols = set(scores['symbol'])
    if shortlist is not None:
        symbols.update(shortlist['symbol'])
    with job_lock(ROOT / '.quant_locks' / 'annual_fcff_inputs.lock'):
        source = annual_source(market, symbols, data_dir)
        inputs = valuation_inputs(scores, market, signal_date, valuation_audit, data_dir, source=source)
    audit, frames, signals, summary = compare_on_common_pool(scores, inputs, market)
    selected = signals['symbol'].dropna().unique()
    scenario_rows = []
    for row in audit.loc[audit['symbol'].isin(selected)].itertuples(index=False):
        values = scenario_values(row.normalized_fcff, row.net_claims, row.market_cap, row.close)
        scenario_rows.append({'symbol': row.symbol, 'close': row.close, 'fcff_yield': row.fcff_yield, **values})
    if shortlist is not None:
        history = local_history(data_dir, market, set(shortlist['symbol']))
        margin_scores, margin_signals = rank_shortlist(shortlist, source, history, market, signal_date, valuation_audit)
        signals = pd.concat([signals, pd.DataFrame(margin_signals)], ignore_index=True)
    if sha256(model_path) != model_hash or sha256(two_path) != two_hash:
        raise RuntimeError('one 模型或 two 候选在生成估值对照期间变更')

    STUDIES.mkdir(parents=True, exist_ok=True)
    output = STUDIES / run_id()
    with tempfile.TemporaryDirectory(dir=STUDIES, prefix='.tmp-') as directory:
        folder = Path(directory)
        audit = audit.copy()
        audit['annual_periods'] = audit['annual_periods'].map(lambda periods: json.dumps(periods) if isinstance(periods, list) else '')
        audit.to_csv(folder / f'{market}_scores.csv', index=False)
        signals_path = folder / f'{market}_signals.csv'
        signals.to_csv(signals_path, index=False)
        pd.DataFrame(scenario_rows).to_csv(folder / f'{market}_scenarios.csv', index=False)
        if shortlist is not None:
            margin_scores.to_csv(folder / f'{market}_margin_scores.csv', index=False)
        hashes = {item.name: sha256(item) for item in folder.iterdir()}
        code_files = ['cash_flow_valuation.py', 'cash_flow_study.py', 'stock_selection.py', 'one/get_one_predict.py']
        if shortlist is not None:
            code_files.append('margin_valuation.py')
        write_json(folder / 'manifest.json', {
            'valuation_version': MODEL_VERSION, 'parameters': PARAMETERS, 'one_model_sha256': model_hash,
            'two_candidates_sha256': two_hash,
            **({'margin_parameters': MARGIN_PARAMETERS} if shortlist is not None else {}),
            'code_sha256': {name: sha256(ROOT / name) for name in code_files},
            'markets': {market: {'date': signal_date, 'captured_at': datetime.now(timezone.utc).isoformat(),
                                 'sha256': sha256(signals_path), 'turnover_floor': MIN_MEDIAN_TURNOVER[market], **summary}},
            'artifacts_sha256': hashes,
        })
        folder.rename(output)
    print(f'[{market}] {signal_date} {summary}', flush=True)
    print(output, flush=True)
    return frames, output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--market', action='append', choices=MARKET_SUFFIX)
    parser.add_argument('--backtest', action='store_true')
    parser.add_argument('--cost-bps', type=float, default=10)
    args = parser.parse_args()
    markets = tuple(dict.fromkeys(args.market or MARKET_SUFFIX))
    if args.backtest:
        print(backtest(markets, args.cost_bps, strategies=VALUATION_METHODS, studies=STUDIES).to_csv(index=False), end='')
    else:
        with job_lock(ROOT / '.quant_locks' / 'market_data.lock'):
            _, model_paths = active_models(ROOT)
            for market in markets:
                capture_market(market, model_paths['one'])

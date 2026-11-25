"""
roe_persistence_baseline.py — 对照实验：ROE 持续性本身能解释多少预测力。

问题：zero 改成「预测未来 7 季 roe100 中位数」后，测试逐日 IC 高达 +0.60。这个强信号有多少
来自「ROE 自相关」（现在赚钱的公司下 7 季仍赚钱），而不是模型（7 个比率）的贡献？

做法：在**同一批测试股票**上，用「当期 roe100（quarter j）」直接当预测值，去预测「未来
7 季 roe100 中位数（j+1..j+7）」，算横截面 Spearman IC / ICIR。这个数就是「朴素 ROE 屏幕」的
天花板参考——若它与模型的 0.60 差不多，说明模型几乎没加成；若明显低于 0.60，说明模型有边际价值。

口径与 gen_train_data.py 完全一致：每季 roe100 先 clip ±127，标签 = 未来 7 季中位数，
截面要求当天样本数 >= 5。
"""
import os
import sys
import numpy as np
import pandas as pd

try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

from zero_features import FUTURE_QUARTERS, CLIP_VALUE, ROE100_COL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIN_STOCKS = 5


def rank_ic(pred, target):
    if pred.std() == 0 or target.std() == 0:
        return float('nan')
    rp = np.argsort(np.argsort(pred))
    rt = np.argsort(np.argsort(target))
    return float(np.corrcoef(rp, rt)[0, 1])


def future_median_7(vals):
    """vals: 每股按 endDate 升序的 roe100 数组（已 clip）。返回未来 7 季中位数数组。"""
    n = len(vals)
    out = np.full(n, np.nan)
    for j in range(n - FUTURE_QUARTERS):
        out[j] = np.median(vals[j + 1: j + 1 + FUTURE_QUARTERS])
    return out


def load_test_symbols():
    """读 test_symbols.txt，返回 {exchange: {symbols}}。名单形如 'EX:SYM'。"""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'test_symbols.txt')
    out = {}
    with open(path) as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            ex, sym = line.split(':', 1)
            out.setdefault(ex, set()).add(sym)
    return out


def main():
    test = load_test_symbols()
    data_dir = os.path.join(ROOT, 'data')
    rows = []

    for ex, want_symbols in sorted(test.items()):
        csvf = os.path.join(data_dir, ex, f'indicator_{ex.lower()}.csv')
        if not os.path.exists(csvf):
            print(f'[skip] {ex}: no indicator csv', flush=True)
            continue
        df = pd.read_csv(csvf, usecols=['symbol', 'endDate', ROE100_COL])
        df = df[df['symbol'].isin(want_symbols)]
        df = df.sort_values(['symbol', 'endDate']).reset_index(drop=True)
        df[ROE100_COL] = df[ROE100_COL].astype(float).clip(-CLIP_VALUE, CLIP_VALUE)
        n_before = len(df)
        for sym, g in df.groupby('symbol'):
            g = g.sort_values('endDate')
            vals = g[ROE100_COL].values
            med = future_median_7(vals)
            mask = ~np.isnan(med)
            rows.append(pd.DataFrame({
                'endDate': g['endDate'].values[mask],
                'cur_roe': vals[mask],
                'label': med[mask],
            }))
        print(f'[{ex}] 测试股票 {len(want_symbols)}，命中行 {n_before}，样本 {sum(len(r) for r in rows[-len(want_symbols):])}', flush=True)

    if not rows:
        print('无样本')
        return
    all_df = pd.concat(rows, ignore_index=True)
    print(f'\n总样本 {len(all_df)}，截面数 {all_df["endDate"].nunique()}')

    daily = []
    for d, g in all_df.groupby('endDate'):
        if len(g) < MIN_STOCKS:
            continue
        ic = rank_ic(g['cur_roe'].values, g['label'].values)
        if not np.isnan(ic):
            daily.append(ic)
    daily = np.array(daily)
    if len(daily):
        ic = float(np.nanmean(daily))
        icir = ic / np.nanstd(daily) if np.nanstd(daily) > 0 else float('nan')
        print(f'[BASELINE] 当期 roe100 -> 未来 7 季中位数：逐日IC={ic:+.4f}  逐日ICIR={icir:+.4f}  (n_dates={len(daily)})')
        print(f'[对照]    zero 模型：逐日IC=+0.6005  逐日ICIR=+3.7475  (n_dates=156)')
    else:
        print('无可用的截面')


if __name__ == '__main__':
    main()

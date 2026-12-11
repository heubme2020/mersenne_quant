import torch
import os
import random
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from us_valuation import QUOTE_CURRENCIES, load_valuation, recent_prices

pd.set_option('future.no_silent_downcasting', True)

from market_config import MARKET_EXCHANGES, MARKET_SUFFIX, cn_report_deadline


def ncav_per_share(balance, income):
    """每股【净流动资产】（格雷厄姆 NCAV 口径）—— 2026-09-26 修正。

        NCAV = 流动资产 − 【普通股之外的全部索取权】
             = totalCurrentAssets − totalLiabilities − minorityInterest − preferredStock
        schloss = NCAV / 股价

    ⚠️ 为什么显式减 minorityInterest / preferredStock：**实测 A 股会计恒等式**
       `totalLiabilities` **不含**少数股东权益 ——
         (总负债 + 总权益) / 总资产          : 中位 0.9913，只有 50.1% 落在 [0.99,1.01]
         (总负债 + 少数股东权益 + 总权益)/总资产: 中位 1.0000，**97.4% 落在 [0.99,1.01]**
       分量不可忽略：少数股东权益/总资产 中位 0.88%、p90 7.4%，**47.8% 的样本 >1%**；
       优先股仅 3.99% 非零。
    ⚠️ 为什么不用 indicator_*.csv 的 `operatingCapitalPerShare`：那是旧口径
       (流动资产 − 流动负债 − **长期负债**)，漏掉三类：其它非流动负债（递延税、租赁负债…）
       + 少数股东权益 + 优先股；实测会**高估 NCAV**（每股中位 1.15 元 vs 正确值 0.68 元）。
       本函数就地现算，**不改 indicator 的定义**（那个字段另有消费者，且重算 indicator 是 DB 写操作）。
    ⚠️ 顺带绕开一个隐患：`longTermDebt` 在 write_stock_data 的 _FFILL_COLS 里（0 被当作缺失
       前向填充）-> 旧口径会把"已还清债务"的公司填回历史值；改用 totalLiabilities 不受影响。
    """
    # 防御：balance 帧若已含股本列，先去掉，避免 merge 后变成 _x/_y 后缀
    bal = balance.drop(columns=[c for c in ['weightedAverageShsOut'] if c in balance.columns])
    keys = ['symbol', 'endDate']
    shares = income[[*keys, 'weightedAverageShsOut']].drop_duplicates(keys, keep='last')
    f = bal.drop_duplicates(keys, keep='last').merge(shares, on=keys, validate='one_to_one')
    # 股本为 0（基金/权证/优先股/SPAC/退市等非普通股）会导致除以 0 = inf；
    # 置成 NaN 让下游 dropna 丢掉（inf 不是 NaN，dropna 拦不住）。
    sh = f['weightedAverageShsOut'].replace(0, np.nan)
    out = f[['symbol', 'endDate']].copy()
    out['ncavPerShare'] = (f['totalCurrentAssets'] - f['totalLiabilities']
                           - f['minorityInterest'].fillna(0)
                           - f['preferredStock'].fillna(0)) / sh
    out['totalAssetsPerShare'] = f['totalAssets'] / sh
    return out


def refresh_schloss(market='CN', target_date=None, *, write=True, us_valuation=None):
    schloss_name = os.path.join(os.path.dirname(__file__), f'schloss{MARKET_SUFFIX[market]}.csv')
    if market in QUOTE_CURRENCIES:
        financials = (load_valuation(market, target_date=target_date)
                      if us_valuation is None else us_valuation)
        schloss = financials[['symbol', 'date', 'close', 'endDate']].copy()
        schloss['schloss'] = financials['ncav'] / financials['market_cap']
        schloss['operatingCapitalPerShare'] = schloss['schloss'] * schloss['close']
        schloss['netAssetValuePerShare'] = financials['equity'] / financials['market_cap'] * schloss['close']
        schloss['totalAssetsPerShare'] = financials['totalAssets'] / financials['market_cap'] * schloss['close']
        schloss = schloss.sort_values('schloss', ascending=False).reset_index(drop=True)
        if write:
            schloss.to_csv(schloss_name, index=False)
        return schloss

    data_name = os.path.join(os.path.dirname(__file__), '../data/')
    exchanges = MARKET_EXCHANGES[market]
    trade_date, _, daily_last = recent_prices(
        Path(data_name), int(target_date) if target_date is not None else None, market=market)
    daily_last = daily_last.loc[np.isfinite(daily_last[['close', 'volume']]).all(axis=1)
                                & daily_last['close'].gt(0) & daily_last['volume'].gt(0)]
    daily_last = daily_last.reset_index()[['symbol', 'date', 'close']]

    indicator_data = pd.concat(
        [pd.read_csv(data_name + ex + '/indicator_' + ex.lower() + '.csv') for ex in exchanges],
        axis=0).reset_index(drop=True)
    indicator_data = indicator_data.loc[cn_report_deadline(indicator_data['endDate']).le(trade_date)]
    idx = indicator_data.groupby('symbol')['endDate'].idxmax()
    indicator_last = indicator_data.loc[idx].reset_index(drop=True)
    indicator_last = indicator_last[['symbol', 'endDate', 'operatingCapitalPerShare', 'netAssetValuePerShare']]

    # 用格雷厄姆口径现算每股净流动资产，覆盖 indicator 里那个旧口径的值
    # （列名保持不变 -> schloss.csv 的 schema 不变 -> 下游 two/one 的 CSV 不会多出列）
    bal = pd.concat([pd.read_csv(data_name + ex + '/balance_' + ex.lower() + '.csv') for ex in exchanges],
                    axis=0, ignore_index=True)
    inc = pd.concat([pd.read_csv(data_name + ex + '/income_' + ex.lower() + '.csv',
                                 usecols=['symbol', 'endDate', 'weightedAverageShsOut']) for ex in exchanges],
                    axis=0, ignore_index=True)
    ncav = ncav_per_share(bal, inc)
    indicator_last = indicator_last.merge(ncav, on=['symbol', 'endDate'], how='left', validate='one_to_one')
    n_missing = int(indicator_last['ncavPerShare'].isna().sum())
    indicator_last['operatingCapitalPerShare'] = indicator_last['ncavPerShare']
    indicator_last = indicator_last.drop(columns=['ncavPerShare'])
    print(f'  每股净流动资产（格雷厄姆口径）已重算；因缺财务数据无法算的 {n_missing} 只')

    schloss = pd.merge(daily_last, indicator_last, on='symbol', how='inner')
    schloss = schloss.loc[np.isfinite(schloss[['close', 'operatingCapitalPerShare', 'netAssetValuePerShare']]).all(axis=1)]
    schloss['schloss'] = schloss['operatingCapitalPerShare']/schloss['close']
    schloss['symbol'] = schloss['symbol'].astype(str)
    schloss = schloss[schloss['symbol'].str.startswith(('0', '3', '6'))]
    # schloss.drop(columns=['close'], inplace=True)
    schloss = schloss.sort_values('schloss', ascending=False)
    schloss = schloss.reset_index(drop=True)
    print(schloss)
    if write:
        schloss.to_csv(schloss_name, index=False)
    return schloss
    
if __name__ == "__main__":
    refresh_schloss()
    # get_one_all()

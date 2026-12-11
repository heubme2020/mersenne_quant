"""Build the Buffett shortlist with predicted gross profit change as the third term.

The third term uses only the forward-looking gross-profit change predicted by the
``two`` model — the median of the next 7 quarters' gross profit relative to the
median of the past 3 quarters (``up_down`` is that change divided by market cap,
in percent) — never historical cash-flow or profit levels:

    buffett = ① dcf × 每股总资产 / 收盘价
            + ② 净流动资产 / 市值
            + ③ GP_CHANGE_WEIGHT × (未来7季毛利中位 − 过去3季毛利中位) / 市值

③'s numerator ``(未来7季毛利中位 − 过去3季毛利中位) / 市值`` is ``up_down / 100``,
so the term is ``GP_CHANGE_WEIGHT * up_down / 100``.
"""

import pandas as pd

from stock_selection import VALUATION_POOL_SIZES, ranked, tradable_candidates


GP_CHANGE_WEIGHT = 31
# 毛利变化（up_down）绝对闸：只保留 > 0 的股票（two 预测的毛利改善为正）。
GP_CHANGE_SCREEN_THRESHOLD = 0
BUFFETT_GP_CHANGE = 'buffett_gross_profit_change'
BUFFETT_SCORE = 'buffett_with_gross_profit_change'


def prepare_buffett_shortlist(candidates, quotes, market, date, min_history):
    """Score candidates and return the top pool by predicted gross-profit change."""
    # 每股总资产 ≤ 0 的股票不参与（总资产恒正，此闸只挡缺失）。分母换成总资产后，
    # ① = dcf × 每股总资产/收盘价 = ΣFCF/股数/股价 = ΣFCF/市值，每股总资产恒正 -> 无负负得正。
    scored = candidates.loc[candidates['totalAssetsPerShare'] > 0].copy()
    scored[BUFFETT_GP_CHANGE] = GP_CHANGE_WEIGHT * scored['up_down'] / 100
    scored['buffett'] = (scored['dcf'] * scored['totalAssetsPerShare'] / scored['close']
                         + scored['schloss'] + scored[BUFFETT_GP_CHANGE])
    # 不再要求 up_down > 0：直接按 up_down 取 top 127（2026-12-10 用户改，简化筛选）
    eligible = tradable_candidates(scored, quotes, market, date, min_history, require_turnover=True)
    shortlist = ranked(eligible, 'up_down').head(VALUATION_POOL_SIZES[0])
    fields = ['symbol', 'date', 'endDate', 'median_turnover_20', BUFFETT_GP_CHANGE, 'buffett']
    return shortlist[fields].rename(columns={'buffett': BUFFETT_SCORE})

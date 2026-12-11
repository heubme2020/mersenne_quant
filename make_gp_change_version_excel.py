"""Build the 毛利变化×31 Buffett Excel and compare it to the operating-cash-flow version.

One-off study artifact: recompute the same 127 CN candidates of 2026-11-27 with the
third Buffett term re-based on the two model's forward-looking gross-profit change
(weight 31), then save an Excel side by side with the operating-cash-flow version.
"""

import numpy as np
import pandas as pd

from buffett_valuation import GP_CHANGE_WEIGHT
from quant_runtime import ROOT

DATE = 20261127
OCF_PATH = ROOT / 'candidate_runs' / 'A股_Buffett_127只_经营现金流版_2026-11-27.xlsx'
OUT_PATH = ROOT / 'candidate_runs' / 'A股_Buffett_127只_毛利变化31版_2026-11-27.xlsx'


def main():
    ocf = pd.read_excel(OCF_PATH)
    two = pd.read_csv(ROOT / 'two' / 'two_predict.csv')
    symbols = ocf['股票代码'].tolist()

    scored = two.loc[two['symbol'].isin(symbols)].copy()
    scored['date'] = DATE
    scored = scored[['symbol', 'up_down', 'market_cap', 'dcf',
                     'totalAssetsPerShare', 'close', 'schloss']].copy()

    cap = scored['market_cap']
    scored['①预测自由现金流'] = scored['dcf'] * scored['totalAssetsPerShare'] / scored['close']
    scored['②净流动资产'] = scored['schloss']
    scored['毛利变化贡献（×31）'] = GP_CHANGE_WEIGHT * scored['up_down'] / 100
    scored['预测毛利变化/市值'] = scored['up_down'] / 100
    scored['预测毛利变化（亿元）'] = scored['up_down'] / 100 * cap / 1e8
    scored['Buffett总分'] = scored['①预测自由现金流'] + scored['②净流动资产'] + scored['毛利变化贡献（×31）']

    scored = scored.sort_values('Buffett总分', ascending=False).reset_index(drop=True)
    scored.insert(0, '毛利变化版排名', np.arange(1, len(scored) + 1))

    # Side-by-side with the operating-cash-flow version.
    ocf_map = ocf.set_index('股票代码')[['经营现金流版排名', 'Buffett总分', '第三项合计']].rename(
        columns={'Buffett总分': '经营现金流版总分', '第三项合计': '经营现金流版第三项'})
    scored = scored.merge(ocf_map, left_on='symbol', right_index=True, how='left',
                          validate='one_to_one')

    cols = ['毛利变化版排名', 'symbol', 'Buffett总分', '①预测自由现金流', '②净流动资产',
            '毛利变化贡献（×31）', '预测毛利变化/市值', '预测毛利变化（亿元）',
            '经营现金流版排名', '经营现金流版总分', '经营现金流版第三项']
    scored = scored[cols].rename(columns={'symbol': '股票代码'})

    print(f'候选 {len(scored)} 只；毛利变化缺失 {scored["预测毛利变化（亿元）"].isna().sum()} 只')
    print(scored.head(12).to_string())

    notes = pd.DataFrame([
        ('字段', '说明'),
        ('估值日期', '2026-11-27'),
        ('股票范围', '与经营现金流版为同一批 127 只 A 股，按 Buffett 总分重排。'),
        ('第三项', '（two 预测的未来 7 季毛利中位数 − 过去 3 季毛利中位数）× 31 ÷ 市值。'),
        ('毛利变化', 'up_down = 未来 7 季毛利中位数相对过去 3 季毛利中位数的变化 ÷ 市值 × 100。'),
        ('预测变化额', '按估值市值将预测占比还原为金额。'),
    ])

    with pd.ExcelWriter(OUT_PATH, engine='openpyxl') as writer:
        scored.to_excel(writer, sheet_name='Buffett排名', index=False)
        notes.to_excel(writer, sheet_name='口径', index=False, header=False)
    print(f'已写入 {OUT_PATH}')


if __name__ == '__main__':
    main()

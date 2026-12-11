"""
zero_features.py — zero 模型的 7 个输入特征定义（训练 / 预测共用，保证对齐）。

由 validate_label.py 全量 IC 验证选出（见 zero标签与特征改造论证.md）：
  - 保留 4 个：interestCoverage / debtToEquity / debtRatio / cashRatio
  - 新增 3 个：ocfToLiab（现金流/总负债）、goodwillToEquity（商誉/净资产）、accrual（应计背离）

这 3 个新比值已集中到 indicator 表里计算（见 write_stock_data.py 的
write_exchange_indicator_data），zero 直接从这里截取列，无需再合并 income/balance/cashflow。
"""

FEATURE_COLUMNS = [
    'interestCoverage',
    'ocfToLiab',        # 经营现金流 / 总负债
    'debtToEquity',
    'goodwillToEquity', # 商誉 / 净资产
    'debtRatio',
    'accrual',          # (净利润 - 经营现金流) / 总资产
    'cashRatio',
]

LOOKBACK_QUARTERS = 3
PRICE_WINDOW_DAYS = 127 * 3
CLIP_VALUE = 127.0

# zero 新标签：未来 7 个季度的 divEquity100（季度派息/期末净资产×100）的最大值。
# 输入特征不变（7 个比率 × 3 季度），输出从 negMdd（避雷）→ roe100 → 派息/净资产。
FUTURE_QUARTERS = 7
DIV_EQUITY_COL = 'divEquity100'

"""seven_inputs.py — seven 的 gen / 推理 / 评估共用的两条输入规则（2026-12-01 加）。

1. 每股值去截断（PER_SHARE_COLS）
   indicator 里的 4 个每股值是原始币值、不做截面 z-score，旧流程直接 clip 到 ±8191：
   日元/韩元/印尼盾计价的每股净资产、每股 FCF 动辄上万，被截成同一个 8191 —— 信息直接丢失。
   改成先过 asinh（≈ 0 附近恒等、尾部 ≈ 符号×log）：asinh(8191)≈9.7，asinh(1e8)≈19.1，
   不会再撞到 ±8191 的截断。
   模型是否用新口径由模型自身的属性 `per_share_asinh` 决定（train.py 存盘时写 True；旧 .pt 没有
   这个属性 = 旧口径），所以推理脚本对新旧 .pt 都能跑。h5 一律存新口径，评估旧模型时用
   `legacy_from_asinh` 还原成旧口径（sinh 再 clip，与旧流程逐值相同）。

2. 总资产闸门（assets_gate_ok）
   锚点季总资产（分母）≤ 0 的股票不预测、不训练。总资产恒正，这个闸门只挡缺失/异常/非正。
   分母从净资产换成总资产后（2026-12-10，对齐 two），原来的两个坑自动消失：
     - 「分母趋近 0 爆炸」：净资产可能趋零/为负，总资产不会；
     - 「buffett① 负负得正」：① = dcf × 每股总资产/股价，每股总资产恒正，不会再负负得正。
"""

import numpy as np

PER_SHARE_COLS = ['operatingCapitalPerShare', 'netAssetValuePerShare', 'dcfPerShare', 'dividendPerShare']
CLIP = 8191.0


def per_share_to_asinh(df):
    """原地把 df 里的每股值列换成 asinh(x)。必须在 fillna / ±8191 截断【之前】调用。"""
    for c in PER_SHARE_COLS:
        if c in df.columns:
            df[c] = np.arcsinh(df[c].astype('float64'))
    return df


def legacy_from_asinh(x, columns):
    """评估旧模型用：把新口径的输入数组 [..., n_features] 还原成旧口径（sinh 后 clip ±8191）。"""
    x = np.array(x, dtype=np.float32, copy=True)
    for c in PER_SHARE_COLS:
        if c in columns:
            i = list(columns).index(c)
            x[..., i] = np.clip(np.sinh(x[..., i].astype(np.float64)), -CLIP, CLIP)
    return x


def assets_gate_ok(total_assets):
    """锚点季总资产闸门：分母总资产 > 0（总资产恒正，只挡缺失/非正/异常）。"""
    try:
        total_assets = float(total_assets)
    except (TypeError, ValueError):
        return False
    return np.isfinite(total_assets) and total_assets > 0

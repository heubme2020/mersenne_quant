import torch
import os
import time
import random
import sys
from pathlib import Path
import pandas as pd
import numpy as np
from tqdm import tqdm

pd.set_option('future.no_silent_downcasting', True)

# ==============================================================================
# 2026-09-25 起，`two` 阶段由这条线训出来的模型承担；
# 2026-09-26 起**文件名按【角色】定**：two 这一档就读 `two.pt`，不暴露来源。
#   * 模型：`two.pt`（就放在本目录），3 个头。
#     ⚠️ 落盘列名仍是硬编码的 gpMed7/fcfMed7/eqMed7（不取自模型头名）——u9 的真实头名是
#        gpMedP3F/fcfMedP3F/eqMedP3F。列名只是下游认的标签，但**名不副实**，别拿它当语义。
#     gpMed7/fcfMed7/eqMed7 = 未来 7 季「毛利/FCF/净资产」中位数的前后变化 ÷ 总资产[jc]
#   * 本阶段按预测毛利改善额占市值的比例，从通过交易与财务校验的股票中取前 127 只交给 one。
#     2026-10-30 用户改：up_down = 毛利头 × 总资产/市值 × 100（= 预测毛利改善额 ÷ 市值，×100 成百分比口径），
#     即「估值口径取前 127」。**只改筛选逻辑，模型与三个头都不动**；财务缺失时 up_down 记 NaN，
#     本文件下方 dropna 会把它丢掉（≈ 不进 one 的池子）。
#     （2026-10-27 曾改成营收头 —— rev 可预测性高于 gp、且不与 ③ 毛利/市值 叠加 —— 2026-10-30 又改回毛利头。）
#   * 历史：2026-09-25 试过【毛利头】× 总资产/市值（实测 IC：原值 1/3/7 季 −0.001/−0.006/−0.040
#     → 换算后 +0.014/+0.013/+0.006），当时因「排序头部被推向大资产/低市值的银行保险股、
#     与 buffett 形成两层价值筛选叠加」回退为毛利头原值；2026-10-27 改用【营收头】重新启用。
#   * 三个头落盘列名 = 模型头名 `gpMed7/fcfMed7/eqMed7`（旧版是
#     seven/thirty_one/two_hundred_and_twenty_seven，语义已完全不同）。
#     ⚠️ 这两处列名必须与 `one/get_one_predict.py` 里的 drop 列表一致。
#   * 回退：换回旧实现 —— 跑 `get_two_predict_legacy.py`，它读 `two_legacy.pt`
#     （旧 TWO 架构的权重，2026-09-26 从原 `two.pt` 改名而来；两套架构不通用，别混）。
#   * 特征必须与训练完全一致。2026-09-26 起用 `two_features.build_x`（从旧实验线
#     逐字抽取、逐位校验过），不再用本文件里那份 add_technical_factor 复制品
#     （它算的是旧因子集 CURRENT_24，且 idx 分母写错成 380）。
# ==============================================================================
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '../one'))
# 2026-09-26：改从 **two 自己** 的 two_features 导入（原先 `from gen_data2 import ...`）。
# two_features 里的 build_x 是从旧实验线 **逐字抽取**、并用真实日线窗口做过**逐位相等**校验（6/6）。
from two_features import build_x, DAYS_INPUT  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 仓库根（本脚本在 <root>/<model>/）
sys.path.insert(0, ROOT)
from buffett_valuation import GP_CHANGE_WEIGHT, prepare_buffett_shortlist
from stock_selection import VALUATION_POOL_SIZES, complete_valuation_rows, valuation_inputs
from us_valuation import QUOTE_CURRENCIES, load_valuation, recent_prices
VERBOSE = '--verbose' in sys.argv    # 默认只打摘要行；加 --verbose 才打整张表（旧行为）

from market_config import MARKET_EXCHANGES, MARKET_SUFFIX, cn_report_deadline

# def add_technical_factor(data):
#     # 均线
#     data['ma3'] = data['close'].rolling(3).mean()
#     data['ma7'] = data['close'].rolling(7).mean()
#     data['ma31'] = data['close'].rolling(31).mean()
#     # rsi
#     delta = data['close'].diff()
#     gain3 = delta.where(delta > 0, 0).rolling(3).mean()
#     loss3 = -delta.where(delta < 0, 0).rolling(3).mean()
#     data['rsi3'] = (100 - (100 / (1 + (gain3 / (loss3 + 1e-6))))) * 0.01
#     gain7 = delta.where(delta > 0, 0).rolling(7).mean()
#     loss7 = -delta.where(delta < 0, 0).rolling(7).mean()
#     data['rsi7'] = (100 - (100 / (1 + (gain7 / (loss7 + 1e-6))))) * 0.01
#     gain31 = delta.where(delta > 0, 0).rolling(31).mean()
#     loss31 = -delta.where(delta < 0, 0).rolling(31).mean()
#     data['rsi31'] = (100 - (100 / (1 + (gain31 / (loss31 + 1e-6))))) * 0.01
#     # atr
#     data['atr3'] = (data['delta'].rolling(3).mean())*31
#     data['atr7'] = (data['delta'].rolling(7).mean())*31
#     data['atr31'] = (data['delta'].rolling(31).mean())*31
#     # obv
#     obv = delta * data['volume']
#     data['obv3'] = (obv.rolling(3).mean())*31
#     data['obv7'] = (obv.rolling(7).mean())*31
#     data['obv31'] = (obv.rolling(31).mean())*31
#     # corr
#     data['corr3'] = data['volume'].rolling(3).corr(data['close'])
#     data['corr7'] = data['volume'].rolling(7).corr(data['close'])
#     data['corr31'] = data['volume'].rolling(31).corr(data['close'])
#     # curvature
#     data['curvature'] = (data['close'].diff().diff())*31
#     # vma
#     data['vma_3_7'] = data['volume'].rolling(window=3).mean()/data['volume'].rolling(window=7).mean() - 1
#     data['vma_7_31'] = data['volume'].rolling(window=7).mean()/data['volume'].rolling(window=31).mean() - 1
#     # factor
#     data['factor'] = (data['close'].pct_change(3) - data['volume'].rolling(7).std()) 
#     # overnight
#     overnight = data['open']*data['close'] / data['close'].shift(1) - 1
#     data['overnight3'] = overnight.rolling(3).mean()*31
#     data['overnight7'] = overnight.rolling(7).mean()*31
#     data['overnight31'] = overnight.rolling(31).mean()*31
#     # aplha22
#     # 3_7
#     rolling_corr_3 = (data['high']*data['close']).rolling(3).corr(data['volume'])
#     delta_corr_3 = rolling_corr_3.diff(3)
#     std_close_7 = data['close'].rolling(7).std()
#     data['aplha22_3_7'] = -1 * (delta_corr_3 * std_close_7)*31
#     # 7_31
#     rolling_corr_7 = (data['high']*data['close']).rolling(7).corr(data['volume'])
#     delta_corr_7 = rolling_corr_7.diff(7)
#     std_close_31 = data['close'].rolling(31).std()
#     data['aplha22_7_31'] = -1 * (delta_corr_7 * std_close_31)*31
#     return data


def raise_on_empty_merge(merged, left_dates, right_dates, source):
    """按 (symbol, date) inner merge 后为空时报错，避免静默写出空 CSV。

    与 one/get_one_predict.py 里的同名函数一致：日期错位（上游股票池没跟着
    日线数据刷新）会让两边 (symbol, date) 完全不相交，这里直接报出两边日期。
    """
    if not merged.empty:
        return
    left_set, right_set = set(left_dates), set(right_dates)
    raise RuntimeError(
        f"与 {source} 按 (symbol, date) 合并后无任何匹配：\n"
        f"  本次预测日期: {sorted(left_set)[:5]}（共 {len(left_set)} 个）\n"
        f"  {source} 日期 : {sorted(right_set)[:5]}（共 {len(right_set)} 个）\n"
        f"  日期交集: {sorted(left_set & right_set)[:5]}（共 {len(left_set & right_set)} 个）\n"
        f"  请先确认 {source} 是否已随最新的日线数据一起刷新。"
    )


def load_fundamentals(data_name, market='CN'):
    """Load gross profit, assets and shares keyed by symbol and reporting period."""
    exchanges = MARKET_EXCHANGES[market]
    frames = []
    for ex in exchanges:
        bal = pd.read_csv(f'{data_name}{ex}/balance_{ex.lower()}.csv',
                          usecols=['symbol', 'endDate', 'totalAssets'])
        inc = pd.read_csv(f'{data_name}{ex}/income_{ex.lower()}.csv',
                          usecols=['symbol', 'endDate', 'grossProfit', 'weightedAverageShsOut'])
        keys = ['symbol', 'endDate']
        frames.append(bal.drop_duplicates(keys, keep='last').merge(
            inc.drop_duplicates(keys, keep='last'), on=keys, how='outer', validate='one_to_one'))
    f = pd.concat(frames, ignore_index=True)
    f['symbol'] = f.symbol.astype(str)
    f = f[f.endDate.astype(str).str[4:].isin(['0331', '0630', '0930', '1231'])]
    f = f.drop_duplicates(subset=['symbol', 'endDate'], keep='last')
    f = f.sort_values(['symbol', 'endDate']).reset_index(drop=True)
    f['quarter'] = (f['endDate'] // 10000) * 4 + (f['endDate'] // 100 % 100) // 3
    grouped = f.groupby('symbol', sort=False)
    median_gp = grouped['grossProfit'].transform(lambda values: values.rolling(4).median())
    f['median_gp'] = median_gp.where(f['quarter'].sub(grouped['quarter'].shift(3)).eq(3))
    out = {}
    for s, g in grouped:
        out[s] = (g['endDate'].values, g['totalAssets'].values,
                  g['grossProfit'].values, g['weightedAverageShsOut'].values, g['median_gp'].values)
    return out


def latest_model_input(daily_group):
    # The 128 auxiliary rows in training belong after the signal date.
    return build_x(daily_group.iloc[-DAYS_INPUT:].reset_index(drop=True))


def get_two_candidates(market='CN', check_days=0, target_date=None, model_path=None,
                       *, zero_data=None, schloss_data=None, screen=True, write=True,
                       us_valuation=None):
    # 检查GPU是否可用
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 模型文件按【角色】命名：two 这一档读 `two.pt`。
    # 换用 u9 变体的依据：终点指标（逐日截面 IC vs 未来收益）上的**配对比较** —— 同一批
    # 44,352 行上 u9 至少不差于 u6（1/3 季打平、7 季更好），且多覆盖 1,818 行 / 11 只股票。
    # ⚠️ `two.pt` 必须存在，否则本文件会在这里直接抛异常、每日选票全断。
    model_name = model_path or os.path.join(os.path.dirname(__file__), 'two.pt')
    model = torch.load(model_name, map_location=device, weights_only=False).to(device).eval()
    data_name = os.path.join(os.path.dirname(__file__), '../data/')
    exchanges = MARKET_EXCHANGES[market]
    if zero_data is None:
        zero_data = pd.read_csv(data_name + f'../zero/zero_predict{MARKET_SUFFIX[market]}.csv')
    zero_data = zero_data.drop(columns=['three', 'seven', 'thirty_one'])
    if target_date is not None:
        target_date = int(target_date)
    if check_days or (target_date is None and market not in QUOTE_CURRENCIES):
        target_date, _, _ = recent_prices(Path(data_name), target_date, market=market,
                                          check_days=check_days)
    us_inputs = None
    if market in QUOTE_CURRENCIES:
        if us_valuation is None:
            us_valuation = load_valuation(market, target_date=target_date)
        if us_valuation.empty:
            raise ValueError(f'{market} 缺少已核验的估值输入')
        us_inputs = us_valuation.set_index(['symbol', 'date'])
        if target_date is None:
            target_date = int(us_valuation['date'].max())
    if schloss_data is None:
        schloss_data = pd.read_csv(data_name + f'../schloss/schloss{MARKET_SUFFIX[market]}.csv')
    if us_inputs is not None:
        schloss_data = schloss_data.merge(us_valuation[['symbol', 'date', 'endDate', 'close']],
                                         on=['symbol', 'date', 'endDate', 'close'],
                                         validate='one_to_one')
    else:
        schloss_data = schloss_data.loc[cn_report_deadline(schloss_data['endDate']).le(target_date)]
    buffett_data = valuation_inputs(schloss_data, zero_data, target_date, screen=screen)
    if buffett_data.empty:
        raise ValueError(f'{market} {target_date} 的行情和财报期未能形成估值候选')
    print(f'[two] {market} {target_date} 行情与财报对齐后，{len(buffett_data)} 只通过筛选', flush=True)
    if VERBOSE: print(buffett_data)
    periods = buffett_data.set_index('symbol')['endDate']
    buffett_list = set(periods.index)
    daily_parts = []
    for ex in exchanges:
        path = data_name + f'{ex}/daily_{ex.lower()}.csv'
        for chunk in pd.read_csv(path, chunksize=250_000):
            keep = chunk['symbol'].isin(buffett_list) & chunk['date'].between(20000101, target_date)
            daily_parts.append(chunk.loc[keep])
    daily_data = pd.concat(daily_parts, ignore_index=True)
    daily_data = daily_data.drop_duplicates(['symbol', 'date'], keep='last').sort_values(['symbol', 'date'])
    # 第三个估值块的分子要用的财务数据：最新【已披露】季度的 总资产/毛利/股本
    print('[two] 读财务数据（总资产 / 毛利 / 股本）...', flush=True)
    funda = load_fundamentals(data_name, market) if us_inputs is None else None
    groups = daily_data.groupby('symbol', sort=False)
    t0 = time.time()
    print(f'[two] 候选预测：日线 {len(groups)} 只 -> buffett 池 {len(buffett_list)} 只', flush=True)
    predict_list = []
    n_skip_funda = 0
    for symbol, daily_group in tqdm(groups):
        if len(daily_group) < DAYS_INPUT:
            continue
        date = daily_group['date'].iloc[-1]
        if date != target_date:
            continue
        if us_inputs is not None and (symbol, date) not in us_inputs.index:
            continue

        # --- 特征：完全复用训练时的那一份（归一化 / 因子集 / idx 分母都在里面）---
        daily_input = latest_model_input(daily_group)
        if daily_input is None:        # 窗口末行的 close/volume 非正
            continue
        daily_input = torch.tensor(daily_input).unsqueeze(0).float().to(device)
        with torch.inference_mode():
            _, scalar = model(daily_input)
        heads = scalar.squeeze(0)[:, 0].cpu().detach().numpy()     # [FCF, 毛利, 净资产]（与 seven 对齐）
        fcf, gp, eq = float(heads[0]), float(heads[1]), float(heads[2])
        # 三个头按模型自己的头名落盘。
        # ⚠️ 改名后必须同步改 `one/get_one_predict.py` 里那行 drop 列表，否则 one 会 KeyError。
        # 预测毛利变化额 = 毛利头 × 最新已披露季度总资产。
        if us_inputs is not None:
            row = us_inputs.loc[(symbol, date)]
            ta_val, gp_last, gp_median, mcap = row[['totalAssets', 'grossProfit', 'median_gp', 'market_cap']]
        else:
            fp = funda.get(symbol)
            ta_val = gp_last = sh_val = gp_median = np.nan
            if fp is not None:
                report_dates, tas, gps, shs, medians = fp
                period = periods[symbol]
                k = int(np.searchsorted(report_dates, period))
                if k < len(report_dates) and report_dates[k] == period:
                    ta_val, gp_last, sh_val = float(tas[k]), float(gps[k]), float(shs[k])
                    gp_median = float(medians[k])
            mcap = sh_val * float(daily_group['close'].iloc[-1])
        valid_scale = np.isfinite(mcap) and mcap > 0 and np.isfinite(ta_val) and ta_val > 0
        delta_gp = gp * ta_val if valid_scale else np.nan
        if valid_scale and np.isfinite(gp_last):
            # 模型输出**已经是真实单位**（反标准化焼在模型的 buffer 里，见 one_model.set_output_scale）
            # -> 直接乘总资产就是"预测的毛利提升额（元）"，不需要任何手工换算。
            gp_yield = (gp_last + delta_gp) / mcap
            gp_median_yield = gp_median / mcap
        else:
            gp_yield = np.nan
            gp_median_yield = np.nan
            n_skip_funda += 1
        # 估值口径（2026-10-30 用户改）：估值口径 = 预测毛利改善额 ÷ 市值 × 100 = gpMed7 × 总资产 / 总市值 × 100。
        # ×100 是把它变成「百分比」量级，看着不特别小；只改筛选逻辑，模型与三个头都不动。
        # 财务缺失时记 NaN（下方 dropna 会把这行丢掉）。
        up_down = delta_gp / mcap * 100 if valid_scale else np.nan
        predict_result = {'symbol': symbol, 'date': int(date), 'gpMed7': gp, 'fcfMed7': fcf,
                           'eqMed7': eq, 'up_down': up_down, 'gp_yield': gp_yield,
                           'gross_profit_median_to_price': gp_median_yield, 'market_cap': mcap}
        predict_list.append(predict_result)
    print(f'  财务缺失（第三个估值块记 NaN）{n_skip_funda} 只', flush=True)
    predict_data = pd.DataFrame(predict_list, columns=['symbol', 'date', 'gpMed7', 'fcfMed7',
                                'eqMed7', 'up_down', 'gp_yield', 'gross_profit_median_to_price', 'market_cap'])
    predict_dates = predict_data['date'].tolist() if 'date' in predict_data.columns else []
    predict_data = predict_data.merge(buffett_data, on=['symbol', 'date'], validate='one_to_one')
    predict_data = complete_valuation_rows(predict_data, require_gp_yield=False)
    raise_on_empty_merge(predict_data, predict_dates, buffett_data['date'].tolist(), 'schloss/schloss.csv')

    # 日常 Buffett 第三项用 two 预测的前瞻毛利变化，不用任何历史现金流或毛利水平。
    third_label = '③毛利变化/市值'
    blk = pd.DataFrame(index=predict_data.index)
    blk['①dcf×B/P'] = predict_data['dcf'] * predict_data['totalAssetsPerShare'] / predict_data['close']
    blk['②NCAV/市值'] = predict_data['schloss']
    blk[third_label] = predict_data['up_down'] / 100
    W = pd.Series({'①dcf×B/P': 1.0, '②NCAV/市值': 1.0, third_label: GP_CHANGE_WEIGHT})
    wsum = (blk * W).sum(axis=1, min_count=len(W))
    predict_data['buffett'] = wsum

    print(f'\n{"="*90}\n  估值公式诊断（{len(predict_data)} 只，直接相加，③×7）\n{"="*90}')
    print(f'  {"块":14s}{"权重":>6s}{"中位":>10s}{"p10":>10s}{"p90":>10s}'
          f'{"min":>10s}{"max":>10s}{"p10~p90跨度":>13s}{"缺失":>6s}')
    for c in blk.columns:
        v = blk[c] * W[c]
        print(f'  {c:14s}{W[c]:>6.1f}{v.median():>+10.3f}{v.quantile(.1):>+10.3f}'
              f'{v.quantile(.9):>+10.3f}{v.min():>+10.3f}{v.max():>+10.3f}'
              f'{v.quantile(.9)-v.quantile(.1):>13.3f}{v.isna().sum():>6d}')
    print(f'  {"buffett（合计）":14s}{"":>6s}{wsum.median():>+12.4f}{wsum.quantile(.1):>+12.4f}'
          f'{wsum.quantile(.9):>+12.4f}')
    print(f'\n  三块之间的秩相关：')
    r = blk.rank(pct=True)
    for i, a in enumerate(blk.columns):
        for b in blk.columns[i + 1:]:
            print(f'    {a} × {b} = {r[a].corr(r[b]):+.3f}')
    print(f'\n  加权后各块对总分的"影响力"（与总分的秩相关，越接近 1 越主导）:')
    for c in blk.columns:
        print(f'    {c:14s}{wsum.rank(pct=True).corr(r[c]):+.3f}')
    # 三块正交时，均势（各块离散度相等）对应每块影响力 ≈ 1/√3 = 0.577
    print(f'\n  ③ 的系数扫描（看三块什么时候均势；三块正交 -> 等离散度时各块 ≈ 0.577）:')
    print(f'    {"③系数":>8s}{"①":>9s}{"②":>9s}{"③":>9s}')
    for k in [1.0, 3.0, 7.0, 15.0, 31.0, 63.0]:
        s = blk['①dcf×B/P'] + blk['②NCAV/市值'] + k * blk[third_label]
        sr = s.rank(pct=True)
        print(f'    {k:>8.1f}' + ''.join(f'{sr.corr(r[c]):>+9.3f}' for c in blk.columns))
    Z = (blk.rank(pct=True) - 0.5).mean(axis=1)      # 仅供对照，不落盘
    # ---- 按毛利改善率取前 127 的三块统计 ----
    half = predict_data.nlargest(VALUATION_POOL_SIZES[0], 'up_down')
    hb = (blk * W).loc[half.index]
    print(f'\n{"="*126}')
    print(f'  毛利改善前 {len(half)} 只：三块统计')
    print(f'{"="*126}')
    hdr = (f'  {"块":20s}{"n":>5s}{"缺失":>5s}{"均值":>10s}{"标准差":>10s}{"最小":>11s}'
           f'{"p5":>9s}{"p25":>9s}{"中位":>9s}{"p75":>9s}{"p95":>9s}{"最大":>11s}')
    print(hdr)
    for c in blk.columns:
        v = hb[c]
        print(f'  {c + "(×%d)" % W[c]:20s}{len(v):>5d}{v.isna().sum():>5d}{v.mean():>+10.3f}'
              f'{v.std():>10.3f}{v.min():>+11.3f}{v.quantile(.05):>+9.3f}{v.quantile(.25):>+9.3f}'
              f'{v.median():>+9.3f}{v.quantile(.75):>+9.3f}{v.quantile(.95):>+9.3f}{v.max():>+11.3f}')
    t = half['buffett']
    print(f'  {"buffett 合计":20s}{len(t):>5d}{t.isna().sum():>5d}{t.mean():>+10.3f}'
          f'{t.std():>10.3f}{t.min():>+11.3f}{t.quantile(.05):>+9.3f}{t.quantile(.25):>+9.3f}'
          f'{t.median():>+9.3f}{t.quantile(.75):>+9.3f}{t.quantile(.95):>+9.3f}{t.max():>+11.3f}')
    print(f'\n  各块对总分的平均贡献占比（|块均值×权重| / Σ|块均值×权重|）:')
    am = hb.abs().mean()
    for c in blk.columns:
        print(f'    {c:16s}{am[c] / am.sum() * 100:>6.1f}%')
    print(f'  two 池三块之间的秩相关:')
    hr = hb.rank(pct=True)
    for i, a in enumerate(blk.columns):
        for b in blk.columns[i + 1:]:
            print(f'    {a} × {b} = {hr[a].corr(hr[b]):+.3f}')
    print(f'\n  对照：本版 与「标准化等权相加」版的秩相关 = '
          f'{wsum.rank(pct=True).corr(Z.rank(pct=True)):+.3f}')
    print(f'\n  本版   前 10 : {" ".join(predict_data.nlargest(10, "buffett")["symbol"])}')
    print(f'  只用①前 10 : {" ".join(predict_data.assign(_d=blk["①dcf×B/P"]).nlargest(10, "_d")["symbol"])}')
    print(f'  只用②前 10 : {" ".join(predict_data.assign(_n=blk["②NCAV/市值"]).nlargest(10, "_n")["symbol"])}')
    print(f'  只用③前 10 : {" ".join(predict_data.assign(_g=blk[third_label]).nlargest(10, "_g")["symbol"])}')

    predict_data.drop(columns=['gp_yield'], inplace=True)      # 内部列，不落盘（避免级联进 one/buy）
    if write:
        shortlist = prepare_buffett_shortlist(predict_data, daily_data, market, target_date, DAYS_INPUT)
        predict_data = predict_data.merge(shortlist, on=['symbol', 'date', 'endDate'], how='left',
                                          validate='one_to_one')
        print(f'[two] {market} Buffett 候选 {len(shortlist)}/127 只通过财务与交易校验', flush=True)
    predict_data = predict_data.sort_values('buffett', ascending=False)
    predict_data = predict_data.reset_index(drop=True)
    two_predict_name = os.path.join(os.path.dirname(__file__), f'two_predict{MARKET_SUFFIX[market]}.csv')
    print(f'[two] 完成：{len(predict_data)} 行 × {predict_data.shape[1]} 列 -> '
          f'{os.path.relpath(two_predict_name, ROOT)}（{time.time()-t0:.1f}s）', flush=True)
    if VERBOSE: print(predict_data)
    if write:
        predict_data.to_csv(two_predict_name, index=False)
    return predict_data
 

    
if __name__ == "__main__":
    get_two_candidates()
    # get_two_all()

import numpy as np
import pandas as pd
from tqdm import tqdm
import os
import time
import sys
import torch
from zero_model import ZERO  # noqa: F401  确保 torch.load 整模型时类可反序列化
from zero_features import FEATURE_COLUMNS, LOOKBACK_QUARTERS, CLIP_VALUE, DIV_EQUITY_COL

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))   # 仓库根（本脚本在 <root>/<model>/）
sys.path.insert(0, ROOT)
from stock_selection import latest_financial_scores
VERBOSE = '--verbose' in sys.argv    # 默认只打摘要行；加 --verbose 才打整张表（旧行为）

pd.set_option('future.no_silent_downcasting', True)

from market_config import MARKET_EXCHANGES, MARKET_SUFFIX

# growth_death 筛选阈值：只保留「涨空间÷跌风险比值乘积 > 1/e」的股票。
# 原为 above_median（相对中位数门），改为绝对阈值后按绝对质量过滤。阈值 1/e（2026-12-10 用户改）。
GROWTH_DEATH_SCREEN_THRESHOLD = 1 / np.e


def select_device():
    """选择设备：优先 CUDA，但会实际跑一个 matmul 验证 kernel 可用，否则退回 CPU。

    torch.cuda.is_available() 只检测设备是否存在，不保证 kernel 镜像存在
    （如 cu126 装在 RTX 50 系 Blackwell GPU 上，is_available=True 但一执行就崩）。
    """
    if torch.cuda.is_available():
        try:
            (torch.zeros(2, 2, device='cuda') @ torch.zeros(2, 2, device='cuda')).cpu()
            return torch.device('cuda')
        except Exception as e:
            print(f'[警告] CUDA 设备检测到但 kernel 不可用（{type(e).__name__}），退回 CPU 运行。')
    return torch.device('cpu')


def get_exchange_zero(exchange, market='CN', model_path=None, *, three_data=None, screen=True, write=True):
    t0 = time.time()
    # 检查GPU是否可用
    device = select_device()
    model_name = model_path or os.path.join(os.path.dirname(__file__), 'zero.pt')
    model = torch.load(model_name, map_location=device, weights_only=False).to(device)
    model.eval()

    exchange = exchange.lower()
    upper_exchange = exchange[0].upper() + exchange[1:]
    exchange = exchange[0].lower() + exchange[1:]
    data_name = os.path.join(os.path.dirname(__file__), '../data/' + upper_exchange)
    indicator_data = pd.read_csv(data_name + '/indicator_' + exchange + '.csv')
    if three_data is None:
        three_data = pd.read_csv(data_name + f'/../../three/three_predict{MARKET_SUFFIX[market]}.csv')
    three_data = latest_financial_scores(three_data, 'growth_death')
    if screen:
        three_data = three_data.loc[three_data['growth_death'] > GROWTH_DEATH_SCREEN_THRESHOLD]
    three_periods = three_data.set_index('symbol')['endDate'].to_dict()
    groups = list(indicator_data.groupby('symbol'))

    # predict结果
    predict_list = []
    print(f"[zero] {exchange} 预测：{len(groups)} 只股票", flush=True)

    for i in tqdm(range(len(groups))):
        group = groups[i][1]
        if len(group) < LOOKBACK_QUARTERS:
            continue
        symbol = groups[i][0]
        if symbol not in three_periods:
            continue
        group = group.loc[group['endDate'].le(three_periods[symbol])]

        missing_columns = [col for col in FEATURE_COLUMNS if col not in group.columns]
        if missing_columns:
            print(f"Skip {symbol}, missing feature columns: {missing_columns}")
            continue

        group = group.drop_duplicates('endDate', keep='last').sort_values('endDate').reset_index(drop=True)
        if len(group) < LOOKBACK_QUARTERS:
            continue
        endDate = group['endDate'].iloc[-1]
        dividend = group[DIV_EQUITY_COL].iloc[-1] if DIV_EQUITY_COL in group else np.nan
        group = group.loc[len(group) - LOOKBACK_QUARTERS:, FEATURE_COLUMNS].copy().reset_index(drop=True)

        if len(group) != LOOKBACK_QUARTERS:
            continue

        for col in group.select_dtypes(include=['object']).columns:
            group[col] = group[col].astype('float32')
        for col in group.select_dtypes(include=['float64']).columns:
            group[col] = group[col].astype('float32')

        data = group.fillna(0)
        data.replace([np.inf, -np.inf], 0, inplace=True)
        data[(data > CLIP_VALUE)] = CLIP_VALUE
        data[(data < -CLIP_VALUE)] = -CLIP_VALUE

        for col in data.select_dtypes(include=['int64']).columns:
            data[col] = data[col].astype('float32')
        for col in data.select_dtypes(include=['float64']).columns:
            data[col] = data[col].astype('float32')
        for col in data.select_dtypes(include=['object']).columns:
            data[col] = data[col].astype('float32')

        symbol_data = data.values
        symbol_data = torch.tensor(symbol_data).float().unsqueeze(0).to(device)

        with torch.no_grad():
            three_pred = model(symbol_data)
        three_pred = three_pred.cpu().detach().numpy()[0][0][0]

        predict_result = {'symbol': symbol, 'endDate': int(endDate), 'zero': three_pred,
                          'dividend_persistence': float(np.clip(dividend, -CLIP_VALUE, CLIP_VALUE))}
        predict_list.append(predict_result)

    predict_data = pd.DataFrame(predict_list, columns=['symbol', 'endDate', 'zero', 'dividend_persistence'])
    predict_data = predict_data.merge(three_data, on=['symbol', 'endDate'], validate='one_to_one')
    predict_data = predict_data.loc[np.isfinite(predict_data['zero'].to_numpy(dtype=float))]
    predict_data = predict_data.sort_values('zero', ascending=False)
    predict_data = predict_data.reset_index(drop=True)

    _out = data_name + "/zero_predict.csv"
    print(f"[zero] {exchange} 完成：{len(predict_data)} 行 × {predict_data.shape[1]} 列 -> {os.path.relpath(_out, ROOT)}（{time.time()-t0:.1f}s）", flush=True)
    if VERBOSE: print(predict_data)
    if write:
        predict_data.to_csv(data_name + '/zero_predict.csv', index=False)
    return predict_data


def refresh_zero(market='CN', model_path=None, *, three_data=None, screen=True, write=True):
    t0 = time.time()          # 总计时（下面的 per-exchange t0 是局部变量，互不影响）
    exchanges = MARKET_EXCHANGES[market]
    frames = [get_exchange_zero(ex, market, model_path=model_path, three_data=three_data,
                                screen=screen, write=write) for ex in exchanges]

    predict_data = pd.concat(frames, axis=0)
    predict_values = latest_financial_scores(predict_data, 'zero').sort_values('zero', ascending=False)
    zero_predict_name = os.path.join(os.path.dirname(__file__), f'zero_predict{MARKET_SUFFIX[market]}.csv')
    print(f"[zero] 汇总：{len(predict_values)} 行 -> {os.path.relpath(zero_predict_name, ROOT)}"
          f"（{time.time()-t0:.1f}s）", flush=True)
    if VERBOSE: print(predict_values)
    if write:
        predict_values.to_csv(zero_predict_name, index=False)
    return predict_values


if __name__ == '__main__':
    refresh_zero()

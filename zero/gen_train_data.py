import os
import sys
import pandas as pd
import random
import numpy as np
from tqdm import tqdm
import shutil
from multiprocessing import cpu_count
from concurrent.futures import ProcessPoolExecutor, as_completed

from zero_features import (
    FEATURE_COLUMNS, LOOKBACK_QUARTERS, FUTURE_QUARTERS, DIV_EQUITY_COL, CLIP_VALUE,
)

# Windows 控制台默认 GBK，而本文件末尾会 print 一个 emoji（"🎉"）—— GBK 编不出来，
# 于是**在干完所有活之后**抛 UnicodeEncodeError、退出码 1。
# 2026-09-26 踩过：日志里已经写着 "Total HDF5 files created: 1765796"（数据全好了），
# 然后崩在一句庆祝打印上，编排脚本把它当成失败、中止了整条流水线。
# three/seven 的同类脚本本来就有这个 try 块，zero 漏了 —— 这里补齐。
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

pd.set_option('future.no_silent_downcasting', True)


# 2026-11-24 改：zero 标签从 negMdd 换成「未来 7 季 roe100 中位数」，不再依赖日线价格。
# 2026-11-25 改：标签再换成「未来 7 季 divEquity100 最大值」（股息/净资产）。
# worker 无需读 daily。任务参数里只剩 group_tuple（每股一组的 indicator 行）。
_W = {}


def _init_worker(train_folder, exchange):
    """每个 worker 进程启动时初始化一次（spawn 下父进程的内存不会被子进程继承）。"""
    _W['train_folder'] = train_folder
    _W['exchange'] = exchange.upper()


def process_group(group_tuple):
    """
    处理单个股票数据组并生成训练文件。
    这是一个独立的函数，适合在多进程中运行。
    """
    symbol = group_tuple[0]
    group = group_tuple[1]
    train_folder = _W['train_folder']

    # 1. 数据清洗和准备
    missing_columns = [col for col in FEATURE_COLUMNS + [DIV_EQUITY_COL] if col not in group.columns]
    if missing_columns:
        print(f"Skip {symbol}, missing feature columns: {missing_columns}")
        return 0

    group = group.sort_values('endDate').fillna(0).reset_index(drop=True)
    group_data_length = len(group)

    # 需要 3 个季度回看 + 7 个季度未来，才有样本
    if group_data_length < LOOKBACK_QUARTERS + FUTURE_QUARTERS:
        return 0

    group['endDate'] = group['endDate'].astype('int32')

    files_created = 0

    # 循环生成训练样本：j 是「当前样本的最新财务报告期」所在行
    for j in range(LOOKBACK_QUARTERS - 1, group_data_length - FUTURE_QUARTERS):
        endDate = group['endDate'].iloc[j]

        # 标签：未来 7 个季度 divEquity100 的最大值（先按 CLIP_VALUE 截断，防极端值）
        future_div = (group[DIV_EQUITY_COL]
                      .iloc[j + 1: j + 1 + FUTURE_QUARTERS]
                      .astype(float)
                      .clip(-CLIP_VALUE, CLIP_VALUE))
        label = float(np.max(future_div.values))

        # 截取 3 个季度的财务数据 (j-2, j-1, j)
        data = group.loc[j - LOOKBACK_QUARTERS + 1:j, FEATURE_COLUMNS].copy().reset_index(drop=True)
        if len(data) != LOOKBACK_QUARTERS:
            continue
        data = data.assign(divEquity100=label)
        data = data.fillna(0)
        data.replace([np.inf, -np.inf], 0, inplace=True)
        data[(data > CLIP_VALUE)] = CLIP_VALUE
        data[(data < -CLIP_VALUE)] = -CLIP_VALUE
        for col in data.columns:
            if data[col].dtype in ['int64', 'float64', 'object']:
                data[col] = data[col].astype('float32')

        # 保存为 HDF5
        data_basename = f"{_W['exchange']}_{symbol}_{endDate}.h5"
        data_name = os.path.join(train_folder, data_basename)
        data.to_hdf(data_name, key='data', mode='w')
        files_created += 1

    return files_created


def gen_exchange_zero_train_data(exchange):
    """
    加载数据，分割任务并使用多进程处理。
    """
    upper_exchange = exchange[0].upper() + exchange[1:]
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # 1. 加载数据（标签改为 divEquity100，不再需要 daily）
    indicator_path = os.path.join(current_dir, f'../data/{upper_exchange}/indicator_{exchange}.csv')

    print(f"Loading {exchange} data...")
    try:
        indicator_data = pd.read_csv(indicator_path, encoding="utf-8")
    except FileNotFoundError:
        print(f"Error: Data files not found for {exchange}.")
        return 0

    # 2. 分组并打乱顺序
    groups = list(indicator_data.groupby('symbol'))
    random.shuffle(groups)

    # 3. 设置多进程参数
    train_folder = os.path.join(current_dir, 'train')
    # 使用所有可用 CPU 核心，或根据需要设置一个固定值
    num_processes = cpu_count()
    print(f"Starting {num_processes} processes for {len(groups)} groups.")

    # 任务参数只传 group_tuple（每股一组的 indicator 行）
    task_args = list(groups)

    # 4. 运行多进程池
    total_files_created = 0
    try:
        # 用 ProcessPoolExecutor 而不是 Pool：worker 意外死掉时它会抛 BrokenProcessPool，
        # 被下面的 except 接住、记成"这个交易所失败"继续跑下一个所，而不是永远静默等下去。
        # 进度条改成 as_completed —— Pool.starmap 返回的是 list，原来那根条是结果全到手
        # 之后才瞬间刷完的（显示 100% / 00:00 那根全是假象）。
        with ProcessPoolExecutor(max_workers=num_processes, initializer=_init_worker,
                                 initargs=(train_folder, exchange)) as ex:
            futs = [ex.submit(process_group, t) for t in task_args]
            for fut in tqdm(as_completed(futs), total=len(futs), desc=f"Processing {exchange} groups"):
                total_files_created += fut.result()
        print(f"Finished {exchange}. Total files created: {total_files_created}")

    except Exception as e:
        print(f"An error occurred during multiprocessing for {exchange}: {e}")
        return 0

    return total_files_created


def gen_zero_train_data():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    train_folder = os.path.join(current_dir, 'train')

    # 清理和创建训练目录
    print("Clearing and creating 'train' folder...")
    shutil.rmtree(train_folder, ignore_errors=True)
    os.makedirs(train_folder, exist_ok=True)

    # 获取交易所列表：data/ 下全部交易所（已在上游过滤，不再套 num_symbols 阈值）
    data_dir = os.path.join(current_dir, '..', 'data')
    exchange_list = sorted(d for d in os.listdir(data_dir)
                           if os.path.isdir(os.path.join(data_dir, d)))

    failed_list = []
    total_files = 0

    for exchange in exchange_list:
        try:
            print(f"\n--- Starting processing for {exchange} ---")
            files_created = gen_exchange_zero_train_data(exchange)
            if files_created == 0:
                failed_list.append(exchange)
            total_files += files_created
        except Exception as e:
            print(f"FATAL error for exchange {exchange}: {e}")
            failed_list.append(exchange)

    print("\n--- Summary ---")
    print(f"Total HDF5 files created: {total_files}")
    if failed_list:
        print(f"Failed to process exchanges: {failed_list} ⚠️")
    else:
        print("All exchanges processed successfully! 🎉")


if __name__ == '__main__':
    gen_zero_train_data()

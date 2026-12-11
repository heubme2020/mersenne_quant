"""One-off backfill: re-pull cash flow for 601919.SS / 000338.SZ.

Fixes the off-by-one date mapping (2025-03-30 -> 20250331) introduced by the
get_quarter_end_date bug: re-upsert these two symbols from FMP into MySQL, then
regenerate the local CSVs from MySQL.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from write_stock_data import _write_financial_chunk
from get_stock_data import get_exchange_cashflow_data

TARGETS = {'601919.SS': 'SHH', '000338.SZ': 'SHZ'}


def main():
    for symbol, exchange in TARGETS.items():
        table = f'cashflow_{exchange.lower()}'
        print(f'=== backfill {symbol} -> {table} ===', flush=True)
        _write_financial_chunk('cashflow', table, [symbol], quarter_num=31)
    for exchange in dict.fromkeys(TARGETS.values()):
        print(f'=== regenerate local CSV for {exchange} ===', flush=True)
        get_exchange_cashflow_data(exchange)


if __name__ == '__main__':
    main()

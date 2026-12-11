"""Read and cache quarterly A-share income figures from original filings."""

import importlib.util
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.error import HTTPError

from quant_runtime import write_json


SELLING = 'sellingAndMarketingExpenses'
DOCUMENT_TYPES = {331: 'q1', 630: 'semiannual', 930: 'q3', 1231: 'annual'}
CHINA_TIME = timezone(timedelta(hours=8))
HEADING = re.compile(r'^\s*(?:[|#*\s]|\d+[、.．）)])*合并\s*(?:年初到报告期末\s*)?'
                     r'利润\s*表(?=\s|[|（(:：]|20|$)')
QUARTER_TABLE = re.compile(r'^\s*\|\s*项目\s*\|[^\n]*\b20\d{2}\s*年\s*第[一1]\s*季度')
NEXT_STATEMENT = re.compile(r'^\s*[|#*\s\d、.．]*'
                            r'(?:母公司\s*利润表|(?:合并|母公司)\s*(?:现金流量表|所有者权益变动表))')
UNIT = re.compile(r'单位\s*[：:]\s*(亿元|百万元|万元|千元|元)')
UNIT_SCALE = {'亿元': 1e8, '百万元': 1e6, '万元': 1e4, '千元': 1e3, '元': 1}
NUMBER = re.compile(r'[+\-−]?(?:\d+(?:,\d{3})+|\d+)(?:\.\d+)?')
LABELS = {'营业收入': 'revenue', '营业成本': 'costOfRevenue', '销售费用': SELLING}


class DataSinkingUnavailable(RuntimeError):
    """Requests should pause until network access or the API key is restored."""


def datasinking_client():
    key = os.getenv('DATASINKING_API_KEY')
    if not key and os.name == 'nt':
        import winreg

        try:
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, 'Environment') as environment:
                key, _ = winreg.QueryValueEx(environment, 'DATASINKING_API_KEY')
        except FileNotFoundError:
            pass
    path = Path.home() / '.agents' / 'skills' / 'datasinking-reports' / 'datasinking_client.py'
    if not key or not path.is_file():
        raise DataSinkingUnavailable('DataSinking 客户端或 API key 不可用')
    spec = importlib.util.spec_from_file_location('quant_datasinking_client', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.DataSinking(api_key=key)


def consolidated_income(content, *, first_quarter=False):
    lines = content.splitlines()
    matches = set()
    for index, line in enumerate(lines):
        if not HEADING.match(line) and not (first_quarter and QUARTER_TABLE.match(line)):
            continue
        unit = UNIT.search(' '.join(lines[max(0, index - 2):index + 15]))
        if not unit:
            continue
        fields = {}
        scale = UNIT_SCALE[unit[1]]
        for row in lines[index + 1:index + 115]:
            if NEXT_STATEMENT.match(row):
                break
            if not row.lstrip().startswith('|'):
                continue
            cells = row.strip().strip('|').split('|')
            labels = [position for position, cell in enumerate(cells)
                      if re.sub(r'\s+|^(?:(?:其中|加|减)[：:]|[一二三四五六七八九十]+[、.])', '', cell.strip()) in LABELS]
            if not labels:
                continue
            position = labels[0]
            label = re.sub(r'\s+|^(?:(?:其中|加|减)[：:]|[一二三四五六七八九十]+[、.])', '', cells[position].strip())
            # The report's current amount precedes the comparative amount.
            amounts = [cell.strip() for cell in cells[position + 1:] if NUMBER.fullmatch(cell.strip())]
            if len(amounts) >= 2:
                value = float(amounts[0].replace(',', '').replace('−', '-')) * scale
                fields.setdefault(LABELS[label], value)
            if len(fields) == len(LABELS):
                matches.add(tuple(fields[field] for field in LABELS.values()))
                break
    if len(matches) != 1:
        return None
    return dict(zip(LABELS.values(), matches.pop()))


def filed_income(doc, symbol, signal_date):
    try:
        period = int(doc['report_period'].replace('-', ''))
        announced = datetime.fromtimestamp(float(doc['announcement_time']) / 1000, CHINA_TIME)
        published = int(announced.strftime('%Y%m%d'))
    except (KeyError, TypeError, ValueError, OverflowError, OSError):
        return None
    if (doc.get('symbol') != symbol or not doc.get('source') or not doc.get('id')
            or doc.get('doc_type') != DOCUMENT_TYPES.get(period % 10000)
            or not period < published < signal_date):
        return None
    amounts = consolidated_income(doc.get('content') or '', first_quarter=period % 10000 == 331)
    if amounts is None:
        return None
    return {'endDate': period, 'published': published, 'doc_id': doc['id'], 'source': doc['source'], **amounts}


def previous_period(period):
    previous = {630: 331, 930: 630, 1231: 930}
    return None if period % 10000 == 331 else period // 10000 * 10000 + previous[period % 10000]


def quarterly_figures(documents, periods, signal_date):
    rows = []
    for period in periods:
        current = documents.get(str(period))
        prior_period = previous_period(period)
        prior = documents.get(str(prior_period)) if prior_period is not None else None
        if current is None or (prior_period is not None and prior is None):
            continue
        if any(row['published'] >= signal_date for row in (current, prior) if row is not None):
            continue
        revenue, cost, selling = [
            current[field] - (prior[field] if prior else 0)
            for field in ('revenue', 'costOfRevenue', SELLING)
        ]
        if revenue > 0 and cost >= 0 and selling >= 0:
            rows.append((period, revenue, revenue - cost, selling))
    return rows


class FilingIncomeCache:
    def __init__(self, data_dir):
        self.path = Path(data_dir) / 'datasinking_cn_income_v1.json'
        self.entries = json.loads(self.path.read_text(encoding='utf-8')) if self.path.exists() else {}
        self.feedback_path = self.path.with_name('datasinking_cn_feedback.json')
        self.feedback = (json.loads(self.feedback_path.read_text(encoding='utf-8'))
                         if self.feedback_path.exists() else {})
        self.feedback_attempted = set()
        self.next_feedback = 0.0
        self.feedback_paused = False
        self.client = None

    def submit_missing_report(self, symbol, missing_periods):
        key = f'{symbol}:{max(missing_periods)}'
        if key in self.feedback or key in self.feedback_attempted or self.feedback_paused:
            return
        self.feedback_attempted.add(key)
        code, suffix = symbol.rsplit('.', maxsplit=1)
        exchange = {'SZ': 'szse', 'SS': 'sse', 'BJ': 'bj'}.get(suffix)
        if exchange is None:
            return
        delay = self.next_feedback - time.monotonic()
        if delay > 0:
            time.sleep(delay)
        self.next_feedback = time.monotonic() + 3
        try:
            reply = self.client.submit_feedback(exchange, code)
        except (OSError, RuntimeError, ValueError) as error:
            if getattr(error, 'code', None) in (401, 403, 429) or type(error).__name__ == 'QuotaExceeded':
                self.feedback_paused = True
            print(f'[two] CN {symbol} DataSinking 补档反馈未成功（{type(error).__name__}）', flush=True)
            return
        if isinstance(reply, dict) and reply.get('id') is not None:
            self.feedback[key] = {'id': reply['id'], 'status': reply.get('status')}
            write_json(self.feedback_path, self.feedback)
            print(f'[two] CN {symbol} DataSinking 补档反馈 {reply.get("status") or "已受理"}', flush=True)

    def lookup(self, requests, signal_date):
        if self.client is None:
            self.client = datasinking_client()

        def fetch(item):
            symbol, periods = item
            documents = self.entries.get(symbol, {}).copy()
            needed = set(periods) | {previous_period(period) for period in periods}
            missing = needed - {None} - {int(period) for period in documents}
            absent = set()
            if missing:
                date_range = [str(day) for day in (min(missing), max(missing))]
                start, end = (f'{day[:4]}-{day[4:6]}-{day[6:]}' for day in date_range)
                try:
                    reports = self.client.get_stock_reports(symbol, period_from=start, period_to=end, limit=6)
                except HTTPError as error:
                    if error.code in (400, 404):
                        reports = []
                    else:
                        return (symbol, documents, quarterly_figures(documents, periods, signal_date), set(),
                                f'HTTP {error.code}')
                except (OSError, RuntimeError, ValueError) as error:
                    return (symbol, documents, quarterly_figures(documents, periods, signal_date), set(),
                            type(error).__name__)
                listed = {str(doc.get('report_period', '')).replace('-', '') for doc in reports
                          if doc.get('symbol') == symbol}
                absent = {period for period in missing if str(period) not in listed}
                for doc in reports:
                    filing = filed_income(doc, symbol, signal_date)
                    if filing and filing['endDate'] in needed:
                        documents[str(filing['endDate'])] = filing
            return symbol, documents, quarterly_figures(documents, periods, signal_date), absent, None

        with ThreadPoolExecutor(max_workers=5) as workers:
            results = list(workers.map(fetch, requests.items()))
        changed = False
        rows = {}
        failures = set()
        for symbol, documents, figures, absent, error in results:
            if documents != self.entries.get(symbol, {}):
                self.entries[symbol] = documents
                changed = True
            rows[symbol] = figures
            if absent:
                self.submit_missing_report(symbol, absent)
            if error:
                failures.add(error)
        if changed:
            write_json(self.path, self.entries)
        if failures:
            print(f'[two] CN DataSinking 跳过查询失败的报告（{", ".join(sorted(failures))}）', flush=True)
        if len(failures) == 1 and all(result[-1] and not result[2] for result in results):
            raise DataSinkingUnavailable(f'DataSinking {next(iter(failures))}')
        return rows

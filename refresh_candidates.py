import os

if os.environ.get('QUANT_DIRECT_INTERFACE'):
    from direct_network import use_direct_interface

    use_direct_interface(os.environ['QUANT_DIRECT_INTERFACE'])

import argparse
import shutil
import smtplib
import tempfile
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from email.header import Header
from pathlib import Path
import datetime
import importlib.util
import json
import sys
import pandas as pd
from buffett_valuation import BUFFETT_GP_CHANGE
from cash_flow_valuation import finite
from quant_runtime import ROOT, active_models, job_lock, run_id, sha256, write_json
from market_config import MARKET_EXCHANGES, MARKET_LABELS, MARKET_SUFFIX
from stock_selection import HORIZONS, VALUATION_POOL_SIZES, pick_candidates
from us_valuation import refresh_us_valuation, refresh_valuation, valuation_frame


base_dir = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, base_dir)     # 让 `from config_local import ...` 在任意 cwd 下都能解析

sys.path.append(os.path.join(base_dir, "schloss"))
sys.path.append(os.path.join(base_dir, "zero"))
sys.path.append(os.path.join(base_dir, "one"))
sys.path.append(os.path.join(base_dir, "two"))
sys.path.append(os.path.join(base_dir, "three"))
sys.path.append(os.path.join(base_dir, "seven"))

def import_from_path(module_name, file_path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

def update_data():
    from write_stock_data import update_exchange_data

    for market, exchanges in MARKET_EXCHANGES.items():
        for exchange in exchanges:
            print(f"更新 {MARKET_LABELS[market]} {exchange} 的财报和行情...", flush=True)
            update_exchange_data(exchange)

def append_data():
    from write_stock_data import append_exchange_data

    for market, exchanges in MARKET_EXCHANGES.items():
        for exchange in exchanges:
            print(f"更新 {MARKET_LABELS[market]} {exchange} 的行情...", flush=True)
            append_exchange_data(exchange)

def refresh_schloss(market='CN', target_date=None, *, us_valuation=None):
    # 当前路径
    base_dir = os.path.dirname(__file__)
    mod = import_from_path("refresh_schloss", os.path.join(base_dir, "schloss", "get_schloss.py"))
    print(f"更新schloss股票池（{market}）...")
    scores = mod.refresh_schloss(market, target_date=target_date, us_valuation=us_valuation)
    print(f"更新schloss股票池（{market}）结束")
    return scores

def refresh_zero_predict(market='CN', model_path=None):
    # 当前路径
    base_dir = os.path.dirname(__file__)
    mod = import_from_path("refresh_zero", os.path.join(base_dir, "zero", "get_zero_predict.py"))
    print(f"更新zero股票池（{market}）...")
    mod.refresh_zero(market, model_path=model_path)
    print(f"更新zero股票池（{market}）结束")

def refresh_three_predict(market='CN', model_path=None):
    # 当前路径
    base_dir = os.path.dirname(__file__)
    mod = import_from_path("refresh_growth_death", os.path.join(base_dir, "three", "get_three_predict.py"))
    print(f"更新three股票池（{market}）...")
    mod.refresh_growth_death(market, model_path=model_path)
    print(f"更新three股票池（{market}）结束")

def refresh_seven_predict(market='CN', model_path=None, *, us_valuation=None):
    # 当前路径
    base_dir = os.path.dirname(__file__)
    mod = import_from_path("refresh_dcf", os.path.join(base_dir, "seven", "get_seven_predict.py"))
    print(f"更新seven股票池（{market}）...")
    mod.refresh_dcf(market, model_path=model_path, us_valuation=us_valuation)
    print(f"更新seven股票池（{market}）结束")


def refresh_two_predict(market='CN', target_date=None, model_path=None, *, us_valuation=None):
    # 当前路径
    base_dir = os.path.dirname(__file__)
    mod = import_from_path("get_two_candidates", os.path.join(base_dir, "two", "get_two_predict.py"))
    print(f"更新two股票池（{market}）...")
    mod.get_two_candidates(market, target_date=target_date, model_path=model_path,
                           us_valuation=us_valuation)
    print(f"更新two股票池（{market}）结束")


def refresh_one_predict(market='CN', target_date=None, model_path=None):
    # 当前路径
    base_dir = os.path.dirname(__file__)
    mod = import_from_path("refresh_buy", os.path.join(base_dir, "one", "get_one_predict.py"))
    print(f"更新one股票池（{market}）...")
    mod.refresh_buy(market, target_date=target_date, model_path=model_path)
    print(f"更新one股票池（{market}）结束")


def refresh(target_date=None, *, model_paths=None, skip_data=False):
    if target_date is not None:
        return load_candidate_snapshot(target_date)
    if model_paths is None:
        _, model_paths = active_models(ROOT)
    if not skip_data:
        today = datetime.datetime.now().date()
        weekday = today.weekday()
        # 只在周六/周日拉财务数据（update_data，能抓到周末披露的财报）；周一~周五只追加日线。
        # 2026-12-04 改：周五不再 update_data，改成只追加日线；update 只在周六/周日两天跑。
        if weekday >= 5:
            update_data()
        else:
            append_data()
    audits = {
        'US': refresh_us_valuation(ROOT / 'data'),
        'EU': refresh_valuation('EU', ROOT / 'data'),
    }
    for market in MARKET_LABELS:
        refresh_market(market, model_paths, audits.get(market))
    return audits


def refresh_market(market, model_paths, audit=None):
    valuation = valuation_frame(audit) if audit is not None else None
    schloss = refresh_schloss(market, us_valuation=valuation)
    if schloss.empty:
        raise ValueError(f'{market} 当日没有净流动资产估值输入')
    target_date = int(schloss['date'].max())
    refresh_seven_predict(market, model_path=model_paths['seven'],
                          us_valuation=schloss if market == 'CN' else valuation)
    refresh_three_predict(market, model_path=model_paths['three'])
    refresh_zero_predict(market, model_path=model_paths['zero'])
    refresh_two_predict(market, target_date=target_date, model_path=model_paths['two'], us_valuation=valuation)
    refresh_one_predict(market, target_date=target_date, model_path=model_paths['one'])


def _send_mail(subject, body):
    from config_local import SMTP_SERVER, SMTP_PORT, MAIL_SENDER, MAIL_PASSWORD, MAIL_RECEIVERS

    # 邮箱配置（发件人/授权码/收件人名单都在 config_local.py —— **不入库**，见 .gitignore。
    # 2026-09-28 抽出来的：原来授权码与 6 个收件人邮箱是明文，推公开仓库会泄漏。）
    smtp_server, port = SMTP_SERVER, SMTP_PORT
    sender, password = MAIL_SENDER, MAIL_PASSWORD
    receiver_list = list(MAIL_RECEIVERS)

    message = MIMEMultipart()
    message["From"] = sender
    message["Subject"] = subject
    message.attach(MIMEText(body, "plain"))
    message["To"] = ", ".join(receiver_list)
    submitted = False
    try:
        with smtplib.SMTP_SSL(smtp_server, port, timeout=30) as server:
            server.login(sender, password)
            refused = server.sendmail(sender, receiver_list, message.as_string())
            submitted = True
    except smtplib.SMTPResponseException as e:
        if not submitted or e.smtp_code != -1:
            raise
    if refused:
        raise RuntimeError(f'邮件服务器拒绝了 {len(refused)} 位收件人')
    print(f'邮件服务器已接受 {len(receiver_list)} 位收件人的投递', flush=True)


def _market_section(label, picks):
    if not picks:
        return f"{label}:\n（无候选）"
    return '\n'.join([f'{label}:', *(f'{horizon}: {symbol or "—"}' for horizon, symbol in zip(HORIZONS, picks))])


def _buffett_breakdown(picks, frame):
    symbols = list(dict.fromkeys(symbol for symbol in picks if symbol))
    required = ['dcf', 'totalAssetsPerShare', 'close', 'schloss', 'buffett']
    coverage = ''
    if BUFFETT_GP_CHANGE in frame and len(frame) < VALUATION_POOL_SIZES[0]:
        coverage = f'Buffett 本次可排序候选 {len(frame)}/{VALUATION_POOL_SIZES[0]} 只。'
    if not symbols or not set(required).issubset(frame.columns):
        return coverage
    lines = ['Buffett 分项', '股票 | 预测自由现金流 | 净流动资产 | 毛利变化贡献（×31） | 总分']
    selected = frame.set_index('symbol').reindex(symbols)
    for symbol, row in selected.iterrows():
        cash_flow = row.dcf * row.totalAssetsPerShare / row.close if row.close > 0 else float('nan')
        values = (cash_flow, row.schloss, row.get(BUFFETT_GP_CHANGE, float('nan')), row.buffett)
        scores = ' | '.join(f'{value:.3f}' if finite(value) else '—' for value in values)
        lines.append(f'{symbol} | {scores}')
    if coverage:
        lines.append(coverage)
    return '\n'.join(lines)


def _picks_path():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'last_sent_picks.json')


def _load_last_picks():
    try:
        with open(_picks_path(), encoding='utf-8') as fp:
            return json.load(fp)
    except (FileNotFoundError, json.JSONDecodeError, OSError):
        return {}


def _save_last_picks(date, picks):
    write_json(Path(_picks_path()), {'date': str(date), 'valuation_method': 'buffett', 'picks': picks})


def _safe_picks(buy_data, market='US'):
    return pick_candidates(buy_data, distinct=market == 'EU')


def parse_date(value):
    date = datetime.datetime.strptime(value, '%Y%m%d').date()
    if date.strftime('%Y%m%d') != value:
        raise ValueError('日期应为 YYYYMMDD')
    return date


def load_candidate_snapshot(target_date):
    parse_date(target_date)
    folder = ROOT / 'candidate_runs' / target_date
    runs = sorted(path for path in folder.glob('*') if path.is_dir() and not path.name.startswith('.'))
    if not runs:
        raise FileNotFoundError(f'{target_date} 没有当日生成的候选快照，无法回放')
    snapshot = runs[-1]
    manifest = json.loads((snapshot / 'manifest.json').read_text(encoding='utf-8'))
    markets = set(manifest['markets'])
    if (manifest['as_of'] != target_date or manifest['id'] != snapshot.name or
            markets not in ({'CN', 'US'}, set(MARKET_SUFFIX))):
        raise ValueError(f'候选快照清单与目录不一致 {snapshot}')
    for market in markets:
        suffix = MARKET_SUFFIX[market]
        path = snapshot / f'buy_predict{suffix}.csv'
        if sha256(path) != manifest['markets'][market]['sha256']:
            raise ValueError(f'候选快照校验失败 {path}')
        audit_hash = manifest['markets'][market].get('valuation_sha256')
        if audit_hash is not None and sha256(snapshot / f'{market}_valuation.json') != audit_hash:
            raise ValueError(f'{market} 估值审计校验失败 {snapshot}')
        signals_hash = manifest['markets'][market].get('fcff_signals_sha256')
        if signals_hash is not None and sha256(snapshot / f'{market}_signals.csv') != signals_hash:
            raise ValueError(f'{market} FCFF 信号校验失败 {snapshot}')
        margin_hash = manifest['markets'][market].get('margin_scores_sha256')
        if margin_hash is not None and sha256(snapshot / f'{market}_margin_scores.csv') != margin_hash:
            raise ValueError(f'{market} 安全边际估值校验失败 {snapshot}')
    return snapshot, manifest


def archive_candidates(frames, model_release, model_hashes, subject, body, audits, *, picks=None):
    completed = datetime.datetime.now().astimezone()
    as_of = completed.strftime('%Y%m%d')
    identifier = run_id()
    folder = ROOT / 'candidate_runs' / as_of
    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder, prefix='.tmp-') as temporary:
        staging = Path(temporary)
        markets = {}
        for market, suffix in MARKET_SUFFIX.items():
            frame = frames[market]
            dates = sorted({int(value) for value in frame['date']})
            if len(dates) > 1 or any(value > int(as_of) for value in dates):
                raise ValueError(f'{market} 的候选交易日期异常 {dates}')
            filename = f'buy_predict{suffix}.csv'
            path = staging / filename
            shutil.copyfile(ROOT / filename, path)
            markets[market] = {'date': dates[0] if dates else None, 'rows': len(frame),
                               'sha256': sha256(path)}
        for market, audit in audits.items():
            if markets[market]['date'] not in (None, audit['date']):
                raise ValueError(f'{market} 估值审计与候选交易日不一致')
            audit_path = staging / f'{market}_valuation.json'
            write_json(audit_path, audit)
            markets[market]['valuation_sha256'] = sha256(audit_path)
        write_json(staging / 'manifest.json', {
            'id': identifier, 'as_of': as_of, 'completed_at': completed.isoformat(),
            'model_release': model_release, 'model_sha256': model_hashes, 'valuation_method': 'buffett',
            'markets': markets, 'subject': subject, 'body': body, 'picks': picks,
        })
        snapshot = folder / identifier
        staging.rename(snapshot)
    return snapshot


def send_candidates(target_date=None, *, no_mail=False, skip_data=False):
    if target_date is not None:
        snapshot, manifest = refresh(target_date)
        print(f'快照 {snapshot}', flush=True)
        print(manifest['subject'])
        print(manifest['body'])
        return
    with job_lock(ROOT / '.quant_locks' / 'market_data.lock'):
        refresh_and_send(no_mail, skip_data=skip_data)


def refresh_and_send(no_mail, skip_data=False):
    today = datetime.datetime.now().date()
    is_weekend = today.weekday() in (5, 6)
    model_release, paths = active_models(ROOT)
    model_hashes = {name: sha256(path) for name, path in paths.items()}
    audits = refresh(model_paths=paths, skip_data=skip_data)
    frames = {market: pd.read_csv(ROOT / f'buy_predict{suffix}.csv') for market, suffix in MARKET_SUFFIX.items()}
    if all(frame.empty for frame in frames.values()):
        raise RuntimeError(
            "各市场的候选文件都为空。通常是 one 股票池没产出"
            "（多为 schloss/two 未随日线数据刷新导致的日期错位，详见 get_one_predict.py 的报错）。"
        )
    # subject 用 A 股日期为主（美股可能滞后一天）
    date = next(frames[market]['date'].iloc[0] for market in ('CN', 'US', 'EU') if not frames[market].empty)

    subject = f'{date}:推的票'
    picks = {market: _safe_picks(frame, market) for market, frame in frames.items()}
    sections = []
    for market, label in MARKET_LABELS.items():
        section = _market_section(label, picks[market])
        breakdown = _buffett_breakdown(picks[market], frames[market])
        sections.append('\n'.join(filter(None, (section, breakdown))))
    body = '\n\n'.join(sections)
    snapshot = archive_candidates(frames, model_release, model_hashes, subject, body, audits, picks=picks)
    print(f'候选快照 {snapshot}', flush=True)
    if no_mail:
        print(body)
        return

    # 周末：先比对上轮推荐，没变就不发邮件（避免周末空跑还刷屏）。
    if is_weekend:
        last = _load_last_picks()
        last_method = last.get('valuation_method', 'buffett')
        last_picks = last.get('picks', {market: last.get(market.lower()) for market in MARKET_LABELS})
        if last_method == 'buffett' and last_picks == picks:
            print(f"[周末] 推荐与上轮（{last.get('date', '无')}）一致，跳过发邮件", flush=True)
            return
        print('[周末] 推荐有更新，发送邮件', flush=True)

    print(body)
    _send_mail(subject, body)
    _save_last_picks(date, picks)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='生成每日候选或回放已归档的历史候选')
    parser.add_argument('date', nargs='?', help='按 YYYYMMDD 回放当日已归档的候选')
    parser.add_argument('--no-mail', action='store_true', help='生成并归档候选，跳过邮件')
    parser.add_argument('--skip-data', action='store_true', help='跳过财报/行情拉取，只用本地已有数据跑预测')
    # Accept the old scheduler flag during the switch to Buffett-only delivery.
    parser.add_argument('--valuation-method', choices=('buffett', 'both'), help=argparse.SUPPRESS)
    args = parser.parse_args()
    try:
        send_candidates(args.date, no_mail=args.no_mail, skip_data=args.skip_data)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')

"""一键重训 5 个模型（one / two / three / seven / zero）：数据 → 训练 → 部署 → 记指标。

## 本文件是三个脚本合并而成（2026-09-28）

    full_retrain.py    数据编排：MySQL 导出 CSV → 重生各模型 h5
    retrain_all.py     训练编排：五个模型续训 / 部署 / 解析验证与测试指标
    refresh_model.py   ← 更早的"数据+训练一把梭"（**注意是单数的旧名**，2026-09 已失效：
                       模块级裸导入直接 ImportError、缺 two、训练在同进程里跑）。
                       本次把它们三个重写成**复数**的 refresh_models.py（本文件）。

## 三个步骤（用 `--stage` 单独跑，默认 all）

    data   ① MySQL -> data/{EX}/*.csv                       (get_stock_data.get_data)
           ② 重生 h5：one / three / seven / zero / two       (各自的 gen_train_data.py)
    train  基于现有样本训练、校验并发布模型版本
    all    导出 CSV 后逐个生成样本并训练，最后统一发布

⚠️ two 的 h5 全量重生是**全链最贵的一步：≈5~6 小时**（24 个所实测 4.4 小时 / 1,697,296 个
文件 / 234GB），比另外四个加起来还长，所以排在 H5_JOBS 最后。

## 导出前的安全检查

`get_data()` 是**覆盖写** `data/{EX}/*.csv`。它从 MySQL 重新导出，所以理论上只会变多；
但万一库里少了行，CSV 会**静默缩小**、后面全部模型都跟着退化。
所以本脚本在导出前后各记一次每个 CSV 的（大小, mtime），**任何文件缩小超过 5% 就大声报警**。

## 用法

    python refresh_models.py                 # 全套：MySQL导出 -> 重生全部数据 -> 续训5个模型 -> 部署 -> 记指标
    python refresh_models.py --dry-run       # 只打印要执行什么，不改任何东西（建议第一次先跑这个）

跑完看两个地方：

    retrain_logs/            每一步的完整日志（本脚本自己的 run_*.log + 各子任务/各模型各一份）
    retrain_results.csv      5 个模型的验证指标 + 测试指标

**出问题时才需要的细粒度开关**（日常不用管）：

    --stage export|data|train|all    只跑某一段（默认 all = 全套）
    --skip-export                    跳过 MySQL->CSV（导出已单独跑过时用）
    --data-only zero                 只重生指定模型的 h5（配 --stage data --skip-export）
    --only one two                   只训指定模型
    --activate VERSION               切换到指定已发布版本

## 跑之前的状态前提

* **测试集已固定**：one/three/seven/zero 的 train.py 会**沿用已有的 `test_symbols.txt`**
  （各 889 只），不再按股票全集重抽 —— 所以新数据只会更新测试的**行**，不会换测试的**股票**。
  名单里若有个别股票在新数据中消失，会打警告并剔出。
* **续训起点**来自当前生效版本。子进程写入新目录，校验完整版本后切换 `active.json`。
* 每次训练生成新的训练和验证随机种子，测试种子沿用原配置。运行参数和样本字段收录在版本清单。
* 可通过 `--activate` 切回历史版本或 `legacy` 初始版本。
"""
import argparse
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import time
from contextlib import nullcontext
from pathlib import Path

from quant_runtime import MODEL_NAMES, active_models, job_lock, release_paths, run_id, sha256, write_json

# Windows 控制台默认 GBK：本文件会打印 `⚠️`（U+26A0，GBK 编不出来）—— 走到告警分支时
# （warm start 没加载上、指标没解析出来、训练失败、CSV 缩小……）正好是最需要看到那句话的时候。
# 装了 _Tee 之后不会崩（Tee 的 write 逐个流 try/except），但**会被静默吞掉**——
# 控制台上什么都不显示，只有日志里有。这里统一成 UTF-8，与其它脚本同一套修法。
try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except Exception:
    pass

ROOT = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
LOG_DIR = os.path.join(ROOT, 'retrain_logs')
DATA_DIR = os.path.join(ROOT, 'data')
RESULTS = os.path.join(ROOT, 'retrain_results.csv')

# ---- h5 数据生成（one 需要显式参数；其余四个是写死的配置，无参数）----
H5_JOBS = [
    ('one',   [PY, 'one/gen_train_data.py', '--folder', 'train']),
    ('three', [PY, 'three/gen_train_data.py']),
    ('seven', [PY, 'seven/gen_train_data.py']),
    ('zero',  [PY, 'zero/gen_train_data.py']),
    ('two',   [PY, 'two/gen_train_data.py']),
]

# ---- 测试指标的抓取方式（2026-09-27 修；2026-10-02 起 IC/ICIR 一起抓）----
# 以前 one/three/seven 用的是 `icir_combined=([0-9.]+)` 这类正则，但**全仓没有任何脚本会打印
# 那个串** —— `icir_*_combined` 只是 evaluate.py 写进 `eval_results/history.csv` 的**列名**，
# 控制台里它出现在一张表的一行上：
#
#     horizon            IC     ICIR         t  n_dates         MSE
#     ...
#     combined       0.1437    0.477     29.48     3813      0.7613   <- 实际排序分数   (one)
#     gd/combined    0.2909    2.293     19.18       70      1.7334                    (three)
#     fcf/combined   0.5862    3.701     31.62       73      8.2143   <- 实际排序用的分数  (seven)
#
# 现在每条 test_re 抓**两个组**：组1 = IC、组2 = ICIR（即上表第 1/2 两个数值列）。
# ⚠️ 不能用 `^` 裸锚定：下面 re.findall 不带 flags，`^` 只会匹配整个字符串的开头 ——
# 所以模式里自带 `(?m)`。
# （three/seven 的分支表里还有 dividend/netasset 的 combined 行，取各自的 gd/fcf 那行才对。）
# two/zero 不打印这张表，各自在 train.py 里打一行 `[TEST] 逐日IC=.. 逐日ICIR=..`
#（逐日截面 IC 均值 / 均值÷标准差，与上表的 IC/ICIR 同口径），正则见各模型的 test_re。
TEST_RE_ONE = r'(?m)^combined\s+([+-]?[0-9.]+)\s+([+-]?[0-9.]+)'
TEST_RE_THREE = r'(?m)^gd/combined\s+([+-]?[0-9.]+)\s+([+-]?[0-9.]+)'
TEST_RE_SEVEN = r'(?m)^fcf/combined\s+([+-]?[0-9.]+)\s+([+-]?[0-9.]+)'

# ---- 每个模型的「部署配方」—— 必须和线上推理读的东西一致，改错就等于换了模型 ----
MODELS = {
    'one': dict(
        cmd=[PY, 'one/train.py', 'pearson', 'global'],      # LOSS_MODE=pearson, DATA_MODE=global
        env={'FACTOR_MODE': 'new24', 'TRAIN_DIR': 'train'},
        val_re=r'validate loss:\s*([0-9.]+)', val_better='lower', val_name='val_loss',
        test_re=TEST_RE_ONE, test_name='ic_combined', test2_name='icir_combined',
        warm_mark='loaded existing model:',
    ),
    # two 使用 u9 的三个 meddiff 输出头。
    'two': dict(
        cmd=[PY, 'two/train.py', '--epochs', '7'],
        env={},                                              # 不给 --val-seed -> 验证划分每次随机
        # 验证 IC 每个 epoch 打一行 -> 取最大值（train.py 存的也是验证最优那个）
        val_re=r'验证 mean IC=([+-]?[0-9.]+)', val_better='higher', val_name='val_ic',
        test_re=r'\[TEST\]\s*逐日IC=([+-]?[0-9.]+)\s*逐日ICIR=([+-]?[0-9.]+)',
        test_name='ic_daily', test2_name='icir_daily',
        warm_mark='loaded existing TWO model:',
    ),
    'three': dict(
        cmd=[PY, 'three/train.py'], env={},
        val_re=r'validate loss:\s*([0-9.]+)', val_better='lower', val_name='val_loss',
        test_re=TEST_RE_THREE, test_name='ic_gd_combined', test2_name='icir_gd_combined',
        warm_mark='loaded existing THREE model:',
    ),
    'seven': dict(
        cmd=[PY, 'seven/train.py'], env={},
        val_re=r'validate loss:\s*([0-9.]+)', val_better='lower', val_name='val_loss',
        test_re=TEST_RE_SEVEN, test_name='ic_fcf_combined', test2_name='icir_fcf_combined',
        warm_mark='loaded existing SEVEN model:',
    ),
    'zero': dict(
        cmd=[PY, 'zero/train.py'], env={},
        # val 与 one/three/seven 同一口径（validate loss，而不是 best_val_loss —— 后者只在
        # "有改善才保存"的 epoch 打，从头到尾没改善就抓不到、报 None）。
        # test 从 MSE loss 改成 Spearman IC；2026-10-02 起再细分到「逐日截面 IC / ICIR」
        #（zero/train.py 打 `[TEST] 逐日IC=.. 逐日ICIR=..`），与另外四个模型同口径、可横向比
        #（loss 数值不可横向比；整体 IC 是 pooled、逐日 IC 才是和 one/three/seven 同一把尺）。
        val_re=r'validate loss:\s*([0-9.]+)', val_better='lower', val_name='val_loss',
        test_re=r'\[TEST\]\s*逐日IC=([+-]?[0-9.]+)\s*逐日ICIR=([+-]?[0-9.]+)',
        test_name='ic_daily', test2_name='icir_daily',
        warm_mark='loaded existing ZERO model:',
    ),
}


class _Tee:
    """把本脚本自己的 stdout 同时写到控制台和一份日志。

    动机（2026-09-26）：子进程的输出本来就各自落盘，但**本脚本自己**的阶段横幅、
    "导出后比对：…缩小>5% N 个"这类关键结论以前只打在控制台 —— 事后无从复查，
    而这些恰恰是最该留痕的判据。
    """

    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            try:
                st.write(s)
                st.flush()
            except Exception:
                pass

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


# ---- 子进程停滞看门狗 ----------------------------------------------------------
# 2026-09-29：three 卡在 TSX —— multiprocessing.Pool 有个 worker 内存不足猝死，而 Pool
# **不会因为 worker 死掉而报错**，只是永远等那个丢掉的返回值；原来的 subprocess.run 也就一直
# 等下去，整条流水线静默躺了 4 小时 25 分（19:01:31 之后日志再无写入、父进程 CPU 增量恰好
# 0.00 秒），没人知道。下面这个看门狗把"静默"变成"报错"。
STALL_MINUTES = 20


def _tree_cpu(proc, kids):
    """整个进程树的累计 CPU 秒数；量不到就返回 None（"判断不了"，**不是** 0）。

    ⚠️ 千万不能把"量不到"当成 0：子进程结束的瞬间 cpu_times() 会抛 NoSuchProcess，若吞掉
    异常返回 0.0，就会被当成"CPU 没涨"→ 把**一个刚刚正常跑完的步骤**报成"死锁强杀 rc=-9"。
    自测时真踩到了：一个烧满 90 秒 CPU、自己退出的子进程被报成死锁强杀。
    """
    tot = 0.0
    for q in [proc] + list(kids):
        try:
            t = q.cpu_times()
            tot += t.user + t.system
        except Exception:
            return None
    return tot


def _watch(p, log, poll=30):
    """等子进程 p 结束，顺便盯着它有没有死锁。返回 (退出码, 是否被强杀)。

    判据是"日志不再增长" **且** "进程树 CPU 不再增长"，两个都必须看：
      · 只看日志会误判 —— Python 的 stdout 写文件是块缓冲的，一个交易所跑很久可能一个字都
        没落盘；
      · 只看 CPU 也会误判 —— 真在算的进程 CPU 一直在涨。
    两个都停 = 死锁。psutil 不在时装不了看门狗，会明说（而不是假装在保护）。
    """
    try:
        import psutil
    except ImportError:
        print('  ⚠️ 没有 psutil，装不了停滞看门狗 —— 子进程真卡住时会像以前一样无限等下去',
              flush=True)
        return p.wait(), False

    proc = psutil.Process(p.pid)
    last_size = os.path.getsize(log) if os.path.exists(log) else 0
    last_cpu = _tree_cpu(proc, [])
    if last_cpu is None:
        last_cpu = 0.0
    # ⚠️ 必须从"现在"起算，不能写 0.0 —— 否则第一个检查点万一没检出增长，静默时长会从
    #    纪元时间（1970）算起，不管 --stall-minutes 设多大都会当场误杀。
    last_move = last_report = time.time()
    while True:
        # 先看它是不是已经结束了 —— 结束就如实返回它的退出码（别把"刚退出"误判成死锁）
        rc = p.poll()
        if rc is not None:
            return rc, False
        try:
            p.wait(timeout=poll)
        except subprocess.TimeoutExpired:
            pass
        rc = p.poll()
        if rc is not None:
            return rc, False
        try:
            kids = proc.children(recursive=True)
        except psutil.Error:
            kids = []
        size = os.path.getsize(log) if os.path.exists(log) else 0
        cpu = _tree_cpu(proc, kids)
        if cpu is None:
            # 量不到（多半是刚好在这两步之间退出了）—— 判断不了就不杀，重新计时等下一轮
            last_move, last_report = time.time(), 0.0
            continue
        if size != last_size or cpu > last_cpu:
            last_size, last_cpu, last_move, last_report = size, cpu, time.time(), 0.0
            continue
        stuck = (time.time() - last_move) / 60
        if stuck >= STALL_MINUTES > 0:
            print(f'  ⚠️ 已经 {stuck:.0f} 分钟没有任何动静（日志没长、CPU 没涨）—— 判定死锁，'
                  f'强杀整个进程树（{len(kids)} 个子进程）', flush=True)
            for q in kids:
                try:
                    q.kill()
                except Exception:
                    pass
            try:
                proc.kill()
            except Exception:
                pass
            try:
                p.wait(timeout=60)
            except Exception:
                pass
            return -9, True
        if STALL_MINUTES > 0 and stuck - last_report >= 5:
            print(f'  … 静默 {stuck:.0f} 分钟（日志和 CPU 都没动；到 {STALL_MINUTES:.0f} 分钟强杀）',
                  flush=True)
            last_report = stuck


def sh(cmd, log_name, dry=False):
    """跑一个子进程，stdout+stderr 落盘。返回 (退出码, 耗时秒, 日志路径)。"""
    log = os.path.join(LOG_DIR, f'{log_name}_{time.strftime("%Y%m%d_%H%M%S")}.log')
    print(f'  命令: {" ".join(cmd)}', flush=True)
    print(f'  日志: {os.path.relpath(log, ROOT)}', flush=True)
    if dry:
        print('  [dry-run] 不执行'); return 0, 0.0, log
    t0 = time.time()
    # ⚠️ 必须给子进程设 PYTHONIOENCODING=utf-8。默认在 Windows 上子进程 stdout 走 GBK，
    #    而好几个脚本末尾会 print 一个 emoji（如 zero/gen_train_data.py 的 "🎉"）——
    #    GBK 编不出来 → **在干完所有活之后**抛 UnicodeEncodeError → 退出码 1
    #    → 编排脚本当成失败、中止整条流水线。2026-09-26 的 zero 就是这么"失败"的：
    #    日志里已经写着 "Total HDF5 files created: 1765796"，然后崩在一句庆祝打印上。
    #    顺带这也让子进程日志统一成 UTF-8（否则中文按 GBK 落盘、读回来乱码）。
    env = dict(os.environ)
    env['PYTHONIOENCODING'] = 'utf-8'
    with open(log, 'w', encoding='utf-8', errors='replace') as fp:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fp, stderr=subprocess.STDOUT)
        rc, killed = _watch(p, log)
    dt = time.time() - t0
    print(f'  退出码 {rc}{"（死锁强杀）" if killed else ""}  用时 {dt / 60:.1f} 分钟', flush=True)
    if rc != 0:
        print('  ⚠️ 失败，tail:')
        txt = Path(log).read_text(encoding='utf-8', errors='replace').splitlines()
        print('\n'.join('    ' + l for l in txt[-15:]))
    return rc, dt, log


def failed_exchanges(log_path):
    """从 gen 的子进程日志里读 `Failed to process exchanges: [...]` 那行，返回名单（空 = 全成功）。

    为什么需要它：**五个 gen 脚本都是"某个交易所出错只记一笔、照常退 0"**
    （`get_data()` 和各个 gen 都用 `except: failed_list.append(ex)`）—— 所以只看退出码
    发现不了"数据缺了一两个交易所"，而缺数据会一路静默传到训练段（拿缺的数据训 5 小时）。
    two 的日志里这行只在有失败时出现；one 的是无条件打印（成功时是 `[]`），所以按内容判空。

    ⚠️ 这行**不等于出错**：交易所进了这个名单，也可能是"它的数据天生凑不出样本"。实测
    seven 每次都会有 KLS/KOE/SAU/TLV 进名单 —— 那四个市场在 indicator+127 特征合并、并按
    mean/std 起始日（20120331）截断后，每只股票最多 58 行季度数据，而 seven 的标签要
    31 行过去 + 31 行未来（`if group_data_length < 62: return 0`）→ 全所 0 个文件、无异常。
    three 只要 31 行、zero 只要 3 行，所以同样四个所它们照常出文件。见调用点的打印。
    """
    try:
        txt = Path(log_path).read_text(encoding='utf-8', errors='replace')
    except Exception:
        return []
    m = re.findall(r'Failed to process exchanges:\s*(\[[^\]]*\])', txt)
    if not m:
        return []
    try:
        return json.loads(m[-1].replace("'", '"'))
    except Exception:                     # 解析不了就原样报出来，别装作没事
        return [m[-1][:80]]


def csv_inventory():
    """记录每个 CSV 的（大小, mtime）。导出前后各调一次，用于发现"静默缩小"。"""
    inv = {}
    if not os.path.isdir(DATA_DIR):
        return inv
    for ex in sorted(os.listdir(DATA_DIR)):
        d = os.path.join(DATA_DIR, ex)
        if not os.path.isdir(d):
            continue
        for f in sorted(os.listdir(d)):
            if f.endswith('.csv'):
                p = os.path.join(d, f)
                st = os.stat(p)
                inv[f'{ex}/{f}'] = (st.st_size, st.st_mtime_ns)
    return inv


def compare_inventory(before, after):
    """导出后比对。返回是否一切正常。"""
    shrank, grew, gone, new = [], [], [], []
    for k, (sz0, _) in before.items():
        if k not in after:
            gone.append(k); continue
        sz1 = after[k][0]
        if sz1 < sz0 * 0.95:
            shrank.append((k, sz0, sz1))
        elif sz1 > sz0:
            grew.append((k, sz0, sz1))
    for k in after:
        if k not in before:
            new.append(k)
    print(f'  导出后比对：变大 {len(grew)} 个 / 新出现 {len(new)} 个 / 消失 {len(gone)} 个 '
          f'/ **缩小>5% {len(shrank)} 个**')
    for k, a, b in grew[:6]:
        print(f'    ↑ {k}: {a/1048576:.1f} -> {b/1048576:.1f} MB')
    if gone:
        print(f'  ⚠️ 消失的文件: {gone}')
    if shrank:
        print('  ⚠️⚠️ 以下文件缩小超过 5% —— MySQL 里可能少了数据，别继续，先查库：')
        for k, a, b in shrank:
            print(f'    ↓ {k}: {a/1048576:.1f} -> {b/1048576:.1f} MB ({b/a-1:+.1%})')
    return not shrank and not gone


def stage_export(a):
    """只做 MySQL -> CSV 这一步，并检查有没有文件被"导出没了"。"""
    lock = nullcontext() if a.dry_run else job_lock(Path(ROOT) / '.quant_locks' / 'market_data.lock')
    with lock:
        return export_csv(a.dry_run)


def export_csv(dry_run):
    print(f'\n{"="*100}\n  阶段 1/3：MySQL -> CSV\n{"="*100}', flush=True)
    before = csv_inventory()
    print(f'  导出前：{len(before)} 个 CSV，合计 {sum(v[0] for v in before.values())/2**30:.2f} GB')
    rc, _, _ = sh([PY, 'get_stock_data.py'], 'data_export', dry=dry_run)
    if rc != 0:
        return False
    if dry_run:
        return True
    ok = compare_inventory(before, csv_inventory())
    if not ok:
        print('\n⛔ 导出后 CSV 出现缩小/消失 —— 停下，先查 MySQL，不要继续重生数据。')
        print('   备份在 _snapshot_20260926/data_csv/，可直接复制回去。')
    return ok


def gen_h5(name, cmd, dry=False):
    """生成单个模型的 h5。返回是否成功（供逐模型流水线决定是否继续训练该模型）。"""
    print(f'\n───── [{name}] 重生 h5', flush=True)
    rc, _, log = sh(cmd, f'gendata_{name}', dry=dry)
    if rc != 0:
        print(f'  ⚠️ {name} 的 h5 重生失败 —— 该模型将跳过训练。')
        return False
    if not dry:
        d = os.path.join(ROOT, name, 'train')
        n = len(os.listdir(d)) if os.path.isdir(d) else 0
        print(f'  {name}/train 现有 {n:,} 个 h5', flush=True)
        _bad = failed_exchanges(log)
        if _bad:
            print(f'  ⚠️ {name} 有 {len(_bad)} 个交易所产出 0 个文件：{_bad}')
            print(f'      （这行是【报告】不是报错：gen 吞掉单所异常、照常退 0，所以只看'
                  f'退出码发现不了。但如果上次它们有产出、这次归零，那就是真出问题了。）')
            print(f'      已知的正常例子：seven 的 KLS/KOE/SAU/TLV —— 四个市场历史不足 62 季，'
                  f'装不下 31 过去 + 31 未来的标签窗口（three 只要 31 季、zero 只要 3 季，'
                  f'所以它们照常出文件）。')
    return True


def stage_data(a):
    if a.skip_export:
        print(f'\n{"="*100}\n  （--skip-export：跳过 MySQL 导出，直接用现有 data/ 重生）\n{"="*100}',
              flush=True)
    elif not stage_export(a):
        return False

    if a.skip_h5:
        print(f'\n{"="*100}\n  阶段 2/3：重生 h5（--skip-h5：跳过）\n{"="*100}', flush=True)
        print('  （--skip-h5：跳过 h5 重生）', flush=True)
    else:
        jobs = [(n, c) for n, c in H5_JOBS if a.data_only is None or n in a.data_only]
        # 横幅里列**实际会跑的那几个**（--data-only 时只跑一个，别让人以为五个都在跑）
        print(f'\n{"="*100}\n  阶段 2/3：重生 h5（{" / ".join(n for n, _ in jobs)}）\n{"="*100}',
              flush=True)
        if a.data_only:
            print(f'  （--data-only：只跑 {[n for n, _ in jobs]}）', flush=True)
        unknown = sorted(set(a.data_only or []) - {n for n, _ in H5_JOBS})
        if unknown:
            print(f'  ⚠️ --data-only 里有未知模型（已忽略）：{unknown}', flush=True)
        for name, cmd in jobs:
            if not gen_h5(name, cmd, a.dry_run):
                return False
    return True


def _fmt(x):
    """汇总表里把 None 显示成占位符，数值固定 4 位小数。"""
    return '—' if x is None else f'{x:.4f}'


def training_schema(name, directory):
    import pandas as pd

    with os.scandir(directory) as entries:
        sample = next((entry.path for entry in entries
                       if entry.name.endswith('.h5') and entry.is_file()), None)
    if sample is None:
        raise ValueError(f'训练样本目录为空 {directory}')
    features = pd.read_hdf(sample, key='data').columns.tolist()
    if name == 'two':
        labels = pd.read_hdf(sample, key='label').columns.tolist()
    elif name == 'one':
        labels = [f'close_{horizon}' for horizon in (1, 3, 7, 31, 127)]
    else:
        label_count = {'three': 6, 'seven': 9, 'zero': 1}[name]
        features, labels = features[:-label_count], features[-label_count:]
    return {'example_h5': os.path.basename(sample), 'features': features, 'labels': labels}


def run_one(name, cfg, seed, output, dry=False):
    """Train into a fresh path and validate the staged checkpoint."""
    env = dict(os.environ)
    env.update(cfg['env'])
    # 同 sh() 的理由：Windows 下子进程 stdout 默认 GBK，脚本里任何非 GBK 字符（emoji 等）
    # 都会让它在【干完活之后】崩掉、退出码 1 —— 而这里会把退出码 1 当成"训练失败"，
    # 于是**跳过部署、几小时的训练白跑**。这一行是防这个的。
    env['PYTHONIOENCODING'] = 'utf-8'
    # 无缓冲输出：训练脚本每步一行 print，靠这个才能让日志持续落盘，训练段看门狗（_watch）才能
    # 用"日志还在长"判断没卡死。否则块缓冲会让日志一段时间不涨，和 CUDA 训练 CPU 闲置叠加，
    # 容易被误判成死锁。
    env['PYTHONUNBUFFERED'] = '1'
    # 训练/验证划分打乱：只影响 val，不影响测试集（各 train.py 的 TEST_SEED 保持默认）
    env['VAL_SPLIT_SEED'] = str(random.randrange(10 ** 9))
    env['QUANT_TRAIN_SEED'] = str(seed)
    env['QUANT_TRAIN_OUTPUT'] = str(output)
    log = os.path.join(LOG_DIR, f'{name}_{time.strftime("%Y%m%d_%H%M%S")}.log')
    print(f'\n{"="*100}\n  [{name}] {cfg["cmd"][1]}   (VAL_SPLIT_SEED={env["VAL_SPLIT_SEED"]}'
          f'{", " + str(cfg["env"]) if cfg["env"] else ""})\n{"="*100}', flush=True)
    if dry:
        print(f'  命令: {" ".join(cfg["cmd"])}')
        print(f'  起点: {seed}\n  暂存: {output}')
        print('  [dry-run] 不执行'); return None
    if output.exists():
        raise FileExistsError(f'暂存权重路径已存在 {output}')
    training_seed = random.randrange(1, 10 ** 9)
    env['QUANT_TRAIN_RANDOM_SEED'] = str(training_seed)
    t0 = time.time()
    # 训练段也挂停滞看门狗（和数据段同一个 _watch）：训练脚本每步打一行、日志持续增长；
    # 一旦卡住（DataLoader worker 猝死 / GPU 死锁等）日志不再长 -> 强杀报失败，而不是永久挂起。
    # 判据是"日志不长 **且** CPU 不长"——日志每步都在长，所以 CUDA 训练 CPU 短暂闲置不会误杀。
    with open(log, 'w', encoding='utf-8', errors='replace') as fp:
        p = subprocess.Popen(cfg['cmd'], cwd=ROOT, env=env, stdout=fp, stderr=subprocess.STDOUT)
        rc, killed = _watch(p, log)
    txt = Path(log).read_text(encoding='utf-8', errors='replace')
    print(f'  退出码 {rc}{"（死锁强杀）" if killed else ""}  用时 {(time.time()-t0)/60:.1f} 分钟  日志 {os.path.relpath(log, ROOT)}')
    if rc != 0:
        print('  ⚠️ 训练失败，tail:'); print('\n'.join(txt.splitlines()[-12:])); return None
    # warm start 自检：日志里必须出现各 train.py 的加载标记。不加这道校验的话，
    # 「找不到 .pt 于是从零训」是完全静默的 —— 结果照出，但模型换了血统。
    _warm = cfg.get('warm_mark')
    if _warm and _warm not in txt:
        print(f'  ⚠️ 没在日志里找到 warm start 标记 {_warm!r} —— 这个模型可能是【从零训】的，'
              f'结果不可与其它模型横向比较')
    # 解析验证指标（取最优方向上的那个）
    vals = [float(v) for v in re.findall(cfg['val_re'], txt)]
    val = (max if cfg['val_better'] == 'higher' else min)(vals) if vals else None
    # 解析测试指标：test_re 现在抓两个组（组1 = IC，组2 = ICIR）
    tests = re.findall(cfg['test_re'], txt)
    test_ic = float(tests[-1][0]) if tests else None
    test_icir = float(tests[-1][1]) if tests else None
    if not all(value is not None and math.isfinite(value) for value in (val, test_ic, test_icir)):
        print(f'  验证指标缺失或异常：{val}, {test_ic}, {test_icir}', flush=True)
        return None
    if not output.is_file():
        print(f'  训练未生成权重 {output}', flush=True)
        return None
    rc, _, _ = sh([PY, 'check_model.py', name, str(output)], f'check_{name}')
    if rc != 0:
        return None
    train_dir = Path(ROOT) / name / 'train'
    schema = training_schema(name, train_dir)
    print(f'  验证 {cfg["val_name"]} = {val}    IC = {test_ic}    ICIR = {test_icir}')
    # 训练和权重验证完成：删掉该模型的训练样本腾空间（2026-10-27 用户定：训完一个删一个，
    # 否则 5 个模型的全球 h5 同时占盘几百 GB；two 最贵 ≈280GB，训完立刻删最划算）。
    if train_dir.resolve().parent == train_dir.parent.resolve():
        try:
            shutil.rmtree(train_dir)
            print(f'  已删除训练样本: {os.path.relpath(train_dir, ROOT)}（腾空间）')
        except OSError as error:
            print(f'  清理训练样本失败 {error}', flush=True)
    return dict(model=name, val_name=cfg['val_name'], val=val,
                ic_name=cfg['test_name'], ic=test_ic,
                icir_name=cfg['test2_name'], icir=test_icir,
                log=os.path.relpath(log, ROOT), sha256=sha256(output),
                validation_seed=int(env['VAL_SPLIT_SEED']), training_seed=training_seed,
                test_seed=int(env.get('TEST_SEED', '42')),
                warm_start=bool(_warm and _warm in txt),
                command=cfg['cmd'][1:], config=cfg['env'], schema=schema)


def _report(rows, failed, dry=False):
    """把本轮训练结果写进 retrain_results.csv 并打印汇总。返回整体是否成功。"""
    if rows:
        header = 'timestamp,model,val_metric,val,ic_metric,ic,icir_metric,icir,log\n'
        # 迁移旧 7 列格式（test_metric/test）→ 新 9 列格式（ic/icir）：列数对不上会把
        # retrain_results.csv 静默写成错位，所以检测到旧表头就先把旧文件挪走、另起新文件。
        if os.path.exists(RESULTS):
            with open(RESULTS, encoding='utf-8') as fp:
                _old = fp.readline()
            if _old.strip() != header.strip():
                _bak = RESULTS + '.old'
                os.replace(RESULTS, _bak)
                print(f'  （检测到旧格式的 retrain_results.csv，已另存为 {os.path.basename(_bak)}）')
        new = not os.path.exists(RESULTS)
        with open(RESULTS, 'a', encoding='utf-8') as fp:
            if new:
                fp.write(header)
            ts = time.strftime('%Y-%m-%d %H:%M:%S')
            for r in rows:
                fp.write(f'{ts},{r["model"]},{r["val_name"]},{r["val"]},'
                         f'{r["ic_name"]},{r["ic"]},{r["icir_name"]},{r["icir"]},{r["log"]}\n')
        print(f'\n{"="*100}\n  汇总（已追加到 {os.path.relpath(RESULTS, ROOT)}）\n{"="*100}')
        print(f'  {"模型":8s}{"验证指标":>16s}{"验证":>12s}{"IC":>10s}{"ICIR":>10s}')
        for r in rows:
            print(f'  {r["model"]:8s}{r["val_name"]:>16s}{r["val"]:>12}'
                  f'{_fmt(r["ic"]):>10}{_fmt(r["icir"]):>10}')
    if dry:
        return True
    if failed or not rows:
        print(f'\n  有模型失败：{failed or "没有训练产出"}。当前版本继续生效，详见 retrain_logs/')
        return False
    print(f'\n  训练产物已通过校验，指标见 {os.path.relpath(RESULTS, ROOT)}', flush=True)
    return True


def training_csv_inventory():
    prefixes = ('income_', 'balance_', 'cashflow_', 'indicator_', 'mean_', 'std_', 'daily_')
    return {path: info for path, info in csv_inventory().items()
            if os.path.basename(path).startswith(prefixes)}


def stage_training(a):
    generate = a.stage == 'all' and not a.skip_h5
    if a.stage == 'all' and not a.skip_export and not stage_export(a):
        return False

    root = Path(ROOT)
    releases = root / 'model_releases'
    base_release, seeds = active_models(root)
    release_id = run_id()
    staging = releases / f'.staging-{release_id}'
    gen_jobs = dict(H5_JOBS)
    names = list(dict.fromkeys(a.only or (list(gen_jobs) if generate else list(MODELS))))
    print(f'  训练模型：{" ".join(names)}，基于版本 {base_release}', flush=True)
    if not a.dry_run:
        staging.mkdir(parents=True)

    rows, failed = [], []
    for name in names:
        source_data = {'kind': 'preexisting_h5'}
        if generate:
            before = training_csv_inventory() if not a.dry_run else None
            if not gen_h5(name, gen_jobs[name], a.dry_run):
                failed.append(name)
                continue
            if not a.dry_run and before != training_csv_inventory():
                print(f'  {name} 样本生成期间源 CSV 发生变化，跳过本次训练', flush=True)
                failed.append(name)
                continue
            source_data = {'kind': 'generated_h5', 'csv_inventory': before}
        r = run_one(name, MODELS[name], seeds[name], staging / f'{name}.pt', dry=a.dry_run)
        if r:
            r['data'] = source_data
            rows.append(r)
        elif not a.dry_run:
            failed.append(name)
    if not _report(rows, failed, a.dry_run):
        print(f'  暂存目录 {staging}', flush=True)
        return False
    if a.dry_run:
        print(f'  校验通过后整组发布到 {releases / release_id}', flush=True)
        return True

    models = {row['model']: row for row in rows}
    for name, seed in seeds.items():
        if name in models:
            continue
        target = staging / f'{name}.pt'
        shutil.copyfile(seed, target)
        rc, _, _ = sh([PY, 'check_model.py', name, str(target)], f'check_{name}')
        if rc != 0:
            print(f'  {name} 权重校验失败，当前版本继续生效', flush=True)
            return False
        models[name] = {'sha256': sha256(target), 'inherited_from': base_release}

    write_json(staging / 'manifest.json', {
        'id': release_id, 'base_release': base_release, 'models': models,
    })
    staging.rename(releases / release_id)
    write_json(releases / 'active.json', {'id': release_id})
    print(f'  模型版本已发布 {release_id}', flush=True)
    return True


def activate_release(root, identifier):
    releases = root / 'model_releases'
    if identifier == 'legacy':
        for name in MODEL_NAMES:
            if not (root / name / f'{name}.pt').is_file():
                raise FileNotFoundError(f'仓库初始版本缺少 {name} 权重')
    else:
        release_paths(releases, identifier)
    releases.mkdir(exist_ok=True)
    write_json(releases / 'active.json', {'id': identifier})
    print(f'  当前模型版本 {identifier}', flush=True)


def execute(a):
    if a.activate:
        activate_release(Path(ROOT), a.activate)
        return True
    if a.stage == 'export':
        return stage_export(a)
    if a.stage == 'data':
        return stage_data(a)
    return stage_training(a)


def main():
    global STALL_MINUTES
    ap = argparse.ArgumentParser(
        description='一键重训 5 个模型：数据（MySQL→CSV→h5）→ 训练（warm start）→ 部署 → 记指标')
    ap.add_argument('--stage', choices=['export', 'data', 'train', 'all'], default='all',
                    help='export=只做 MySQL->CSV（含"有没有导出没"的检查）；'
                         'data=export + 重生全部数据；train=只训练；all=全套（默认）')
    ap.add_argument('--skip-h5', action='store_true',
                    help='跳过 h5 重生（one/three/seven/zero/two）。配合 --stage data --skip-export '
                         '就等于只做 MySQL->CSV。')
    ap.add_argument('--skip-export', action='store_true',
                    help='跳过 MySQL->CSV，直接用现有 data/ 重生（导出已单独跑过时用）')
    ap.add_argument('--only', nargs='+', choices=list(MODELS), default=None,
                    help='只训指定的模型（与 --stage train 配合）')
    ap.add_argument('--data-only', nargs='+', default=None,
                    help='只重生这些模型的 h5，例如 `--data-only zero`（其余步骤照常跳过）。'
                         '配合 --stage data --skip-export 就能一个模型一个模型地跑。')
    ap.add_argument('--stall-minutes', type=float, default=STALL_MINUTES,
                    help=f'子进程日志和 CPU 都停滞这么多分钟就判定死锁、强杀并报失败'
                         f'（默认 {STALL_MINUTES}）。设 0 关闭看门狗。')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--activate', metavar='VERSION', help='切换到已发布的版本，或 legacy 初始版本')
    a = ap.parse_args()
    STALL_MINUTES = a.stall_minutes

    if a.activate and a.dry_run:
        ap.error('--activate 与 --dry-run 不能一起使用')
    t0 = time.time()
    print(f'{"="*100}\n  模型管理（stage={a.stage}）  开始 {time.strftime("%Y-%m-%d %H:%M:%S")}\n{"="*100}')
    try:
        if a.dry_run:
            ok = execute(a)
        else:
            with job_lock(Path(ROOT) / '.quant_locks' / 'training.lock'):
                os.makedirs(LOG_DIR, exist_ok=True)
                with open(os.path.join(LOG_DIR, f'run_{run_id()}.log'),
                          'w', encoding='utf-8', errors='replace') as run_log:
                    original = sys.stdout
                    sys.stdout = _Tee(original, run_log)
                    try:
                        ok = execute(a)
                    finally:
                        sys.stdout = original
    except (OSError, ValueError, RuntimeError) as error:
        print(error, file=sys.stderr)
        ok = False

    print(f'\n  总用时 {(time.time()-t0)/60:.1f} 分钟   结果 {"成功" if ok else "失败"}')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()

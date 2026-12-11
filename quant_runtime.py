"""Versioned artifacts shared by the training and candidate entry points."""

import hashlib
import json
import os
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4


ROOT = Path(__file__).resolve().parent
MODEL_NAMES = ('one', 'two', 'three', 'seven', 'zero')


def run_id():
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    return f'{stamp}-{uuid4().hex[:8]}'


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def write_json(path, value):
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent,
                                     prefix='.tmp-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write('\n')
            stream.close()
            os.replace(temporary, path)
        finally:
            stream.close()
            temporary.unlink(missing_ok=True)


@contextmanager
def job_lock(path):
    """Fail immediately on overlap. The OS releases the lock if a job exits."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as stream:
        stream.seek(0)
        try:
            if os.name == 'nt':
                import msvcrt

                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise RuntimeError(f'另一个任务正在使用 {path.stem}') from error
        yield


def release_paths(directory, release_id):
    if not isinstance(release_id, str) or not release_id or not release_id.replace('-', '').isalnum():
        raise ValueError(f'无效的模型版本号 {release_id!r}')
    folder = directory / release_id
    manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
    if manifest['id'] != release_id or set(manifest['models']) != set(MODEL_NAMES):
        raise ValueError(f'模型版本清单不完整 {folder}')
    paths = {name: folder / f'{name}.pt' for name in MODEL_NAMES}
    for name, path in paths.items():
        if sha256(path) != manifest['models'][name]['sha256']:
            raise ValueError(f'模型权重校验失败 {path}')
    return paths


def active_models(root=ROOT):
    directory = root / 'model_releases'
    try:
        pointer = (directory / 'active.json').read_text(encoding='utf-8')
    except FileNotFoundError:
        pointer = '{"id": "legacy"}'
    release_id = json.loads(pointer)['id']
    if release_id == 'legacy':
        return release_id, {name: root / name / f'{name}.pt' for name in MODEL_NAMES}
    return release_id, release_paths(directory, release_id)

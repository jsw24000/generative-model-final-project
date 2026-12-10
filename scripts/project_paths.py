"""Storage checks shared by downloads and inference. No system-disk fallback."""
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

DEFAULT_ROOT = Path('/data/generative-model-final-project')


def data_root(value=None, min_free_gib=1):
    root = Path(value or os.environ.get('PIXART_DATA_ROOT', DEFAULT_ROOT)).resolve()
    if root == Path('/data') or Path('/data') not in root.parents:
        raise RuntimeError('PIXART_DATA_ROOT must be a dedicated directory below /data')
    if not root.is_dir():
        raise RuntimeError(f'Create a writable project directory first: {root}')
    mount = json.loads(subprocess.check_output(
        ['findmnt', '--json', '--target', str(root), '--output', 'TARGET,SOURCE,FSTYPE,OPTIONS'],
        text=True))['filesystems'][0]
    if mount['target'] != '/data' or 'rw' not in mount['options'].split(','):
        raise RuntimeError(f'/data must be a separate writable mount; observed {mount}')
    if shutil.disk_usage(root).free < min_free_gib * 1024**3:
        raise RuntimeError(f'Less than {min_free_gib} GiB free on /data')
    with tempfile.TemporaryFile(dir=root) as probe:
        probe.write(b'storage probe')
        probe.flush()
    directories = ['cache/huggingface', 'cache/pip', 'cache/torch', 'cache/xdg',
                   'tmp', 'models', 'datasets', 'outputs', 'manifests', 'logs']
    for directory in directories:
        (root / directory).mkdir(parents=True, exist_ok=True)
    for key, relative in {
        'HF_HOME': 'cache/huggingface', 'HF_HUB_CACHE': 'cache/huggingface/hub',
        'HF_DATASETS_CACHE': 'cache/huggingface/datasets',
        'PIP_CACHE_DIR': 'cache/pip', 'TORCH_HOME': 'cache/torch',
        'XDG_CACHE_HOME': 'cache/xdg', 'TMPDIR': 'tmp',
    }.items():
        os.environ[key] = str(root / relative)
    os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '120')
    os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '60')
    return root


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for chunk in iter(lambda: handle.read(8 * 1024**2), b''):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    def normalize(item):
        if isinstance(item, float) and not math.isfinite(item):
            return str(item)
        if isinstance(item, dict):
            return {key: normalize(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [normalize(val) for val in item]
        return item
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(normalize(value), indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)

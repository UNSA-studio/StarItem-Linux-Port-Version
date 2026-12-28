"""Private Kaggle pilot. No credentials in the dataset, kernel or local job record."""
from __future__ import annotations

import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from bridge import digest

HERE = Path(__file__).resolve().parent
INPUTS = ('mo.npz', 'pairs.npz')
NOTICES = ('LICENSE-MODEL.md', 'DATA_SOURCES.md')
RESULTS = ('patch.npz', 'metrics.json', 'before.png', 'after.png', 'provenance.json')


def cli(*args, timeout=90):
    # Capture errors: neither authentication details nor signed upload URLs go in logs.
    proc = subprocess.run(['kaggle', *map(str, args)], capture_output=True, text=True, timeout=timeout)
    if proc.returncode:
        log = (proc.stdout + proc.stderr).lower()
        flags = [s for s in ('ssl', 'timeout', 'connection', 'authentication required', '401', '403',
                 '404', '409', '429', '500', '502', '503', 'phone', 'verification', 'already in use',
                 'quota', 'permission denied', 'invalid', 'not found', 'accelerator', 'license') if s in log]
        raise RuntimeError(f'kaggle {args[0]} {args[1]}: {proc.returncode} {flags}; check the CLI privately')
    return proc.stdout.strip()


def owner():
    with tempfile.TemporaryDirectory() as directory:
        cli('datasets', 'init', '-p', directory)
        name = json.loads((Path(directory) / 'dataset-metadata.json').read_text())['id'].split('/')[0]
        if not re.fullmatch('[a-z0-9_-]{2,50}', name) or name.startswith('insert_'):
            raise ValueError('Kaggle login required')
        return name


def write_json(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    tmp.replace(path)


def data_id(work, user):
    import numpy as np
    paths = [work / f for f in INPUTS]
    if any(p.is_symlink() or not p.is_file() for p in paths):
        raise ValueError('Run bridge.py prepare first; inputs must be regular files')
    with np.load(paths[0], allow_pickle=False) as z:
        if len(z.files) != 502 or not all(k.endswith(('.weight', '.bias')) for k in z.files):
            raise ValueError('Expected Mo weights')
    with np.load(paths[1], allow_pickle=False) as z:
        if set(z.files) != {'images', 'indices', 'captions', 'mask', 'holdout', 'swap', 'ctx'}:
            raise ValueError('Unexpected dataset columns')
    hashes = {p.name: digest(p) for p in paths}
    key = hashlib.sha256(''.join(hashes.values()).encode()).hexdigest()[:10]
    return {'dataset': f'{user}/sic-native-pairs-{key}', 'inputs': hashes}


def stage_dataset(work, meta, dest):
    dest.mkdir()
    for name in INPUTS:
        shutil.copyfile(work / name, dest / name)
        if digest(dest / name) != meta['inputs'][name]:
            raise ValueError('Input changed during staging')
    for name in NOTICES:
        shutil.copyfile(HERE.parent / name, dest / name)
    write_json(dest / 'dataset-metadata.json', {
        'id': meta['dataset'], 'title': 'SIC Native Pairs ' + meta['dataset'].split('-')[-1],
        'licenses': [{'name': 'CC-BY-NC-SA-4.0'}],
        'description': 'Private noncommercial pilot. TheFlareStar SIC-1.2 Mo weights converted from ONNX '
                       'to NumPy, plus original native 16px sprites and bilingual caption embeddings. '
                       'https://github.com/TheFlareStar-Re/StarItem — https://creativecommons.org/licenses/by-nc-sa/4.0/'})
    if set(p.name for p in dest.iterdir()) != set(INPUTS + NOTICES + ('dataset-metadata.json',)):
        raise RuntimeError('Unexpected upload contents')


def script(meta, steps, batch, objective='baseline'):
    # Kaggle script kernels accept one code file. Inline local definitions; no network or pip.
    code = ['# TheFlareStar / StarItem, MIT. Training changes: StarItem Linux port.',
            repr((HERE / 'LICENSE.upstream').read_text()), 'from __future__ import annotations']
    for name in ('model.py', 'diffusion.py', 'fit.py'):
        tree = ast.parse((HERE / name).read_text(encoding='utf-8'))
        for node in tree.body:
            if isinstance(node, ast.ImportFrom) and node.module in ('__future__', 'model', 'diffusion'):
                continue
            if isinstance(node, ast.If) and '__name__' in ast.unparse(node.test):
                continue
            code.append(ast.unparse(node))
    code.append('import hashlib')
    code.append(f'EXPECTED = {meta["inputs"]!r}')
    code.append(f'STEPS, BATCH, OBJECTIVE = {steps}, {batch}, {objective!r}')
    code.append('''
def checksum(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()

def launch(root, out, smoke=False):
    src, = [p.parent for p in root.rglob('mo.npz') if (p.parent / 'pairs.npz').is_file()]
    for name, expected in EXPECTED.items():
        if checksum(src / name) != expected:
            raise ValueError('Wrong Kaggle input: ' + name)
    if not smoke:
        print('GPU:', torch.cuda.get_device_name(0), 'torch', torch.__version__, flush=True)
    run(src, out, steps=STEPS, batch=BATCH, smoke=smoke, objective=OBJECTIVE)
    result = {'inputs': EXPECTED, 'steps': 1 if smoke else STEPS, 'batch': 2 if smoke else BATCH,
              'objective': OBJECTIVE, 'patch_sha256': checksum(out / 'patch.npz'), 'base': 'TheFlareStar SIC-1.2 Mo',
              'license': 'CC BY-NC-SA 4.0', 'source': 'https://github.com/TheFlareStar-Re/StarItem'}
    (out / 'provenance.json').write_text(json.dumps(result, indent=2))

if __name__ == '__main__':
    launch(Path('/kaggle/input'), Path('/kaggle/working'))
''')
    text = '\n\n'.join(code)
    compile(text, 'pilot.py', 'exec')
    return text


def stage_kernel(meta, dest, steps, batch, objective='baseline'):
    if not 1 <= steps <= 3000 or not 2 <= batch <= 64 or batch % 2:
        raise ValueError('Choose 1..3000 steps and an even batch in 2..64')
    text = script(meta, steps, batch, objective)
    key = hashlib.sha256(text.encode()).hexdigest()[:10]
    user = meta['dataset'].split('/')[0]
    ref = f'{user}/sic-pixel-pilot-{key}'
    dest.mkdir()
    (dest / 'pilot.py').write_text(text, encoding='utf-8')
    write_json(dest / 'kernel-metadata.json', {
        'id': ref, 'title': f'SIC Pixel Pilot {key}', 'code_file': 'pilot.py',
        'language': 'python', 'kernel_type': 'script', 'is_private': True, 'enable_gpu': True,
        'enable_tpu': False, 'enable_internet': False, 'dataset_sources': [meta['dataset']],
        'competition_sources': [], 'kernel_sources': [], 'model_sources': []})
    return ref


def check_download(folder, job):
    if not all((folder / f).is_file() for f in RESULTS):
        raise ValueError('Incomplete output; download again after the task finishes')
    actual = json.loads((folder / 'provenance.json').read_text())
    metrics = json.loads((folder / 'metrics.json').read_text())
    if (actual['inputs'] != job['inputs'] or actual['patch_sha256'] != digest(folder / 'patch.npz')
            or metrics['smoke'] or any(actual[k] != job[k] or metrics[k] != job[k] for k in ('steps', 'batch'))):
        raise ValueError('Unexpected job, smoke output or damaged patch')
    if any(x.get('objective', 'baseline') != job.get('objective', 'baseline') for x in (actual, metrics)):
        raise ValueError('Unexpected training objective')
    return metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('action', choices=('upload', 'push', 'status', 'pull', 'local-test'))
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--steps', type=int, default=600)
    ap.add_argument('--batch', type=int, default=24)
    ap.add_argument('--objective', choices=('baseline', 'paired'), default='baseline')
    ap.add_argument('--record', default='kaggle-job.json')
    args = ap.parse_args()
    if not re.fullmatch(r'kaggle-job(?:-[a-z0-9-]+)?\.json', args.record):
        ap.error('Invalid job record filename')
    work = args.work.resolve()
    record = work / args.record
    if args.action == 'local-test':
        import runpy
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'kernel'
            stage_kernel(data_id(work, 'offline'), folder, args.steps, args.batch, args.objective)
            app = runpy.run_path(str(folder / 'pilot.py'))
            app['launch'](work, work / ('local-test' if args.objective == 'baseline' else 'local-test-paired'), smoke=True)
        return
    if args.action == 'upload':
        if record.exists():
            raise SystemExit('Job already recorded. Use status or push instead.')
        job = data_id(work, owner())
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'input'
            stage_dataset(work, job, folder)
            print('Submitting private training inputs:', job['dataset'], flush=True)
            # Private by default; never pass -u / --public. No directory recursion.
            cli('datasets', 'create', '-p', folder, '-t', '-q', timeout=1200)
            write_json(record, job)
            print('Private dataset submitted.')
        return
    if args.action == 'push' and not record.exists() and args.record != 'kaggle-job.json':
        previous = json.loads((work / 'kaggle-job.json').read_text(encoding='utf-8'))
        job = {key: previous[key] for key in ('dataset', 'inputs')}
    else:
        job = json.loads(record.read_text(encoding='utf-8'))
    if args.action == 'push':
        if 'kernel' in job:
            raise SystemExit('Kernel already recorded. Check status before creating a new one.')
        if job != data_id(work, owner()):
            raise SystemExit('Account or input mismatch')
        for _ in range(15):
            state = cli('datasets', 'status', job['dataset']).lower().strip()
            if state == 'ready':
                break
            if state not in ('pending', 'processing', 'queued'):
                raise RuntimeError('Input not ready; use status')
            time.sleep(4)
        else:
            raise SystemExit('Dataset still pending; push later.')
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'kernel'
            ref = stage_kernel(job, folder, args.steps, args.batch, args.objective)
            job.update(kernel=ref, steps=args.steps, batch=args.batch, objective=args.objective)
            # Write before sending: an ambiguous network failure must not launch a second GPU job.
            write_json(record, job)
            print('Private GPU job, 1800 s limit: https://www.kaggle.com/code/' + ref, flush=True)
            msg = cli('kernels', 'push', '-p', folder, '-t', 1800, timeout=150)
            if 'successfully pushed' not in msg.lower():
                raise RuntimeError('Unconfirmed submission: use status, do not automatically resubmit')
            print('Kaggle accepted the job.')
        return
    if 'kernel' not in job:
        print('Dataset:', cli('datasets', 'status', job['dataset']))
        return
    status = cli('kernels', 'status', job['kernel'])
    print(status.splitlines()[0])
    if args.action == 'pull':
        if not re.search(r'\bcomplete\b', status.lower()):
            raise SystemExit('Kernel not complete')
        dest = work / job['kernel'].split('/')[-1]
        if not dest.exists():
            with tempfile.TemporaryDirectory(dir=work) as tmp:
                folder = Path(tmp) / 'outputs'
                folder.mkdir()
                pattern = '^(?:' + '|'.join(map(re.escape, RESULTS)) + ')$'
                cli('kernels', 'output', job['kernel'], '-p', folder, '--file-pattern', pattern, '-q', timeout=300)
                check_download(folder, job)
                folder.rename(dest)
        metrics = check_download(dest, job)
        print('Verified:', dest)
        for when in ('before', 'after'):
            print(when, metrics[when])


if __name__ == '__main__':
    main()

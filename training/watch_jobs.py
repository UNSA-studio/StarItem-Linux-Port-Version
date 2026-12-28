"""Check local Kaggle job records; notify the agent once per terminal job."""
import argparse
import json
from pathlib import Path
import subprocess


def write(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    temp.replace(path)


def check(work, ack=False):
    state_file = work / 'watch-reviewed.json'
    pending_file = work / 'watch-pending.json'
    state = json.loads(state_file.read_text()) if state_file.exists() else {}
    if ack:
        pending = json.loads(pending_file.read_text()) if pending_file.exists() else {}
        state.update(pending)
        write(state_file, state)
        write(pending_file, {})
        print('ACKNOWLEDGED', len(pending))
        return
    pending = {}
    messages = []
    for record in sorted(work.glob('kaggle-job*.json')):
        job = json.loads(record.read_text())
        kernel = job.get('kernel')
        if not kernel or kernel in state:
            continue
        try:
            proc = subprocess.run(['kaggle', 'kernels', 'status', kernel], capture_output=True, text=True, timeout=18)
            if proc.returncode:
                continue
            text = proc.stdout.upper()
            status = next((s for s in ('COMPLETE', 'ERROR', 'FAILED', 'CANCELLED', 'CANCELED')
                           if 'KERNELWORKERSTATUS.' + s in text), None)
            if status is None:
                continue
            pending[kernel] = status
            messages.append({'record': record.name, 'kernel': kernel, 'status': status})
        except subprocess.TimeoutExpired:
            continue
    write(pending_file, pending)
    if messages:
        print('NEED_REVIEW: Kaggle training tasks ended. Inspect these saved records:')
        print(json.dumps(messages, ensure_ascii=False))
        print('Work directory: ' + str(work))
        print('Download with training/kaggle_pilot.py pull --work WORK --record RECORD. Validate hashes and compare metrics; do not promote a regressed model. Report results in Chinese. Do not launch more training or change this workflow automatically.')
    else:
        print('IDLE: no newly finished unreviewed jobs')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--work', type=Path, required=True)
    parser.add_argument('--ack', action='store_true')
    args = parser.parse_args()
    check(args.work.resolve(), ack=args.ack)

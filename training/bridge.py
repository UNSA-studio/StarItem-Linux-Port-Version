"""Bridge the original SIC-1.2 Mo graph to/from training; no pickle, no ONNX re-export."""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import numpy as np

BASE = {
    'unet.onnx': 'addbb7a4f2fb0f3c5a09524d736be5eb9fc6eb47719dd330478fb63b69b43e06',
    'text_encoder.onnx': 'ecfb0aba159c04b92225bfb606b4baf2e499ff14917c8b5a2e08cc7507f2ed74',
    'tokenizer.json': '89a865f026735dfeb9060d79fa7703f4096fef7c244fe9b587a2dbbcfcbbb608',
}


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check_base(folder):
    for name, expected in BASE.items():
        if digest(folder / name) != expected:
            raise ValueError(f'Not the original SIC-1.2 file: {name}')


def binding(graph):
    """normalized name -> (ONNX initializer, layout); export folds GN and linear layers."""
    tensors = {i.name: i for i in graph.initializer}
    result = {name: (v, 'direct') for name, v in tensors.items() if not name.startswith('onnx::')}
    for n in graph.node:
        if len(n.input) != 2 or not n.input[1].startswith('onnx::') or n.input[1] not in tensors:
            continue
        if n.name in ('/Mul_1', '/Mul_2'):
            key, kind = 'src_emb.' + n.name[-1], 'source'
        else:
            # PyTorch's sequential modules include both /ff/ and /ff.0/ in a path.
            path = n.name.strip('/').split('/')[:-1]
            parts = [a for i, a in enumerate(path) if i + 1 == len(path) or not path[i+1].startswith(a + '.')]
            kind = {'Add': 'vector', 'Mul': 'vector', 'MatMul': 'transpose'}[n.op_type]
            key = '.'.join(parts + ['bias' if n.op_type == 'Add' else 'weight'])
        if key in result:
            raise ValueError(f'ambiguous mapping: {key}')
        result[key] = (tensors[n.input[1]], kind)
    if len(result) != len(tensors) or {i.name for i, _ in result.values()} != set(tensors):
        raise ValueError('Incomplete initializer map')
    return result


def unpack(original, output):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(original)
    weights = {}
    for key, (tensor, layout) in binding(m.graph).items():
        x = numpy_helper.to_array(tensor)
        if layout == 'vector':
            x = x.reshape(-1)
        elif layout == 'transpose':
            x = x.T
        weights[key] = x
    weights['src_emb.weight'] = np.stack([weights.pop('src_emb.1'), weights.pop('src_emb.2')])
    print(f'Mo: {len(weights)} tensors, {sum(x.size for x in weights.values()):,} parameters', flush=True)
    np.savez(output, **weights)


def session(path):
    import onnxruntime as ort
    ort.set_default_logger_severity(3)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), opts, providers=['CPUExecutionProvider'])


def encode(folder, prompts, batch=12):
    from tokenizers import Tokenizer
    tokenizer = Tokenizer.from_file(str(folder / 'tokenizer.json'))
    encoder = session(folder / 'text_encoder.onnx')
    features = np.empty((len(prompts), 32, 384), dtype=np.float32)
    masks = np.empty((len(prompts), 32), dtype=bool)
    for start in range(0, len(prompts), batch):
        texts = prompts[start:start+batch]
        codes = tokenizer.encode_batch([p.strip().lower() for p in texts])
        for code, text in zip(codes, texts):
            if code.overflowing or len(code.ids) != 32:
                raise ValueError(f'Caption exceeds SIC length (32 tokens): {text}')
        ids = np.array([s.ids for s in codes], np.int64)
        att = np.array([s.attention_mask for s in codes], np.int64)
        block = slice(start, start+len(codes))
        masks[block] = att
        features[block] = encoder.run(['last_hidden_state'], {'input_ids': ids, 'attention_mask': att})[0]
    return features, masks


def verify(folder, state, graph_path, patch=None):
    # Don't keep ORT's full U-Net and torch's full U-Net in memory together on phones.
    prompts = ['', '红色剑刃，蓝色剑柄', 'a blue blade with a red grip']
    features, masks = encode(folder, prompts, batch=1)
    inputs = dict(x=np.random.default_rng(41).normal(size=(3, 4, 16, 16)).astype('f'),
                  t=np.array([999, 475, 25], np.int64), ctx=features, mask=masks,
                  size_idx=np.zeros(3, np.int64), src_mix=np.array([0., 0.5, 1.], 'f'))
    ref = session(graph_path).run(None, inputs)[0]
    gc.collect()
    import torch
    from fit import load_net
    net = load_net(state, patch).eval()
    with torch.no_grad():
        pred = net(*(torch.from_numpy(x) for x in inputs.values())).numpy()
    error = np.abs(pred - ref)
    print(f'ONNX vs PyTorch: max={error.max():.3g} mean={error.mean():.3g}', flush=True)
    if not np.isfinite(error).all() or error.max() > 5e-4 or error.mean() > 5e-5:
        raise ValueError('Parity test failed; stopping')


def apply_patch(base, patch, dest):
    import onnx
    from onnx import numpy_helper
    m = onnx.load(base)
    lookup = binding(m.graph)
    with np.load(patch, allow_pickle=False) as z:
        for k in z.files:
            tensor, layout = lookup[k]
            arr = z[k]
            if arr.dtype != np.float32 or not np.isfinite(arr).all():
                raise ValueError('Invalid tensor: ' + k)
            if layout == 'transpose':
                arr = arr.T
            elif layout == 'vector':
                arr = arr.reshape(-1, 1, 1)
            if tuple(tensor.dims) != arr.shape:
                raise ValueError('Wrong shape: ' + k)
            tensor.CopyFrom(numpy_helper.from_array(np.ascontiguousarray(arr), name=tensor.name))
    onnx.save(m, dest)


def export(folder, state, patch, dest):
    if dest.exists():
        raise FileExistsError('Choose a new model directory (base files must not be overwritten)')
    dest.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        out = Path(tmp) / 'bundle'
        out.mkdir()
        apply_patch(folder / 'unet.onnx', patch, out / 'unet.onnx')
        gc.collect()
        verify(folder, state, out / 'unet.onnx', patch)
        manifest = json.loads((folder / 'manifest.json').read_text())
        manifest['source'] = 'TheFlareStar SIC-1.2 Mo + native pixel fine-tune (CC BY-NC-SA 4.0)'
        manifest['text'].pop('names_output', None)
        manifest['files'] = {}
        for name in BASE:
            if name != 'unet.onnx':
                shutil.copyfile(folder / name, out / name)
            manifest['files'][Path(name).stem] = {'name': name, 'size': (out / name).stat().st_size,
                                                  'sha256': digest(out / name)}
        (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
        for name in ['LICENSE-MODEL.md', 'DATA_SOURCES.md', 'NOTICE.md']:
            shutil.copyfile(Path(__file__).resolve().parents[1] / name, out / name)
        (out / 'ADAPTATION.txt').write_text(manifest['source'] + '\nhttps://github.com/TheFlareStar-Re/StarItem\n'
                                            'Changed weights: ' + digest(patch) + '\n')
        out.rename(dest)
    print('New model directory:', dest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['check', 'prepare', 'export'])
    parser.add_argument('--models', type=Path, required=True, help='Original SIC-1.2 bundle')
    parser.add_argument('--work', type=Path, required=True, help='Local working folder, outside Git')
    parser.add_argument('--patch', type=Path)
    parser.add_argument('--out', type=Path)
    args = parser.parse_args()
    check_base(args.models)
    args.work.mkdir(exist_ok=True, parents=True)
    state = args.work / 'mo.npz'
    if args.action == 'export':
        if not args.patch or not args.out:
            parser.error('export requires --patch and --out')
        export(args.models, state, args.patch, args.out)
        return
    unpack(args.models / 'unet.onnx', state)
    gc.collect()
    verify(args.models, state, args.models / 'unet.onnx')
    if args.action == 'prepare':
        from sprites import prepare
        prepare(args.work, lambda captions: encode(args.models, captions))


if __name__ == '__main__':
    main()

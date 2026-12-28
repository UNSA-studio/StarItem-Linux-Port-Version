"""Auditable local texture/model dataset builder (Java 1.21.1 JSON subset).

No network, class loading, code execution, archive extraction or inferred permissions.
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
from contextlib import ExitStack
import copy
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import stat
import tempfile
import warnings
import zipfile

from PIL import Image

SCHEMA = 'sic-joint-dataset-v1'
MAX_FILE = 16 * 1024 * 1024
MAX_TOTAL = 512 * 1024 * 1024
MAX_ENTRIES = 100_000
MAX_MODELS = 30_000
MAX_JSON = 1024 * 1024
MAX_OUTPUT = 512 * 1024 * 1024
DIRECTIONS = {'down', 'up', 'north', 'south', 'west', 'east'}
FLAT = {'minecraft:item/generated', 'minecraft:item/handheld', 'minecraft:item/handheld_rod',
        'minecraft:builtin/generated'}
RESOURCE = re.compile(r'[a-z0-9_.-]+:[a-z0-9_./-]+\Z')


class DatasetError(ValueError):
    pass


def encoded(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(',', ':')) + '\n').encode('utf-8')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def safe_name(name):
    if not isinstance(name, str) or not name or '\\' in name or '\x00' in name:
        raise DatasetError('Unsafe resource path')
    parts = name.rstrip('/').split('/')
    if name.startswith('/') or any(p in ('', '.', '..') or ':' in p for p in parts):
        raise DatasetError('Unsafe resource path: ' + name[:120])
    return name.rstrip('/')


def resource_id(value):
    if not isinstance(value, str):
        raise DatasetError('Resource reference must be a string')
    value = value if ':' in value else 'minecraft:' + value
    if not RESOURCE.fullmatch(value):
        raise DatasetError('Invalid resource identifier: ' + value[:120])
    safe_name(value.split(':', 1)[1])
    return value


def unique_object(items):
    obj = {}
    for k, v in items:
        if k in obj:
            raise DatasetError('Duplicate JSON key: ' + k[:120])
        obj[k] = v
    return obj


def finite_float(text):
    value = float(text)
    if not math.isfinite(value):
        raise DatasetError("Non-finite JSON number")
    return value


def parse(data):
    try:
        return json.loads(data, object_pairs_hook=unique_object, parse_float=finite_float,
                          parse_constant=lambda s: (_ for _ in ()).throw(DatasetError('Non-finite JSON')))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise DatasetError('Invalid JSON: ' + str(exc)[:180]) from exc


def relevant(name):
    return bool(re.fullmatch(r'assets/[a-z0-9_.-]+/(?:models/.+\.json|textures/.+\.png(?:\.mcmeta)?|lang/(?:en_us|zh_cn)\.json)', name))


class Source:
    """Read bounded, selected members without extracting or following symlinks."""
    def __init__(self, entry, base):
        if not isinstance(entry, dict):
            raise DatasetError('Source must be an object')
        self.id = entry.get('id', '')
        self.group = entry.get('group', self.id)
        if not isinstance(self.id, str) or not isinstance(self.group, str) or not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', self.id) or not re.fullmatch(r'[a-zA-Z0-9_.-]{1,120}', self.group):
            raise DatasetError('Invalid source id or group')
        raw = entry.get('path')
        if not isinstance(raw, str) or not raw:
            raise DatasetError('Source path is required')
        path = Path(raw).expanduser()
        if not path.is_absolute():
            path = base / path
        if path.is_symlink():
            raise DatasetError('Symlink sources are not accepted')
        self.path = path.resolve(strict=True)
        self.entry = entry
        self.zip = None
        self.members = {}
        self.approved = False
        self.evidence = b''

    def __enter__(self):
        try:
            return self.open()
        except Exception:
            self.__exit__(None, None, None)
            raise

    def open(self):
        approval = self.entry.get('approval', {})
        if not isinstance(approval, dict):
            raise DatasetError('approval must be an object')
        evidence = approval.get('evidence')
        if evidence is not None:
            evidence = safe_name(evidence)
        if self.path.is_dir():
            count = total = 0
            for directory, dirs, files in os.walk(self.path, followlinks=False):
                count += len(dirs) + len(files)
                if count > MAX_ENTRIES:
                    raise DatasetError('Too many source entries')
                for name in dirs + files:
                    if (Path(directory) / name).is_symlink():
                        raise DatasetError('Symlink inside source; exclude it before importing')
                dirs.sort()
                for name in sorted(files):
                    f = Path(directory) / name
                    rel = f.relative_to(self.path).as_posix()
                    safe_name(rel)
                    if relevant(rel) or rel == evidence:
                        size = f.stat().st_size
                        if not stat.S_ISREG(f.stat().st_mode) or size > MAX_FILE:
                            raise DatasetError('Oversized or non-regular input member')
                        total += size
                        if total > MAX_TOTAL:
                            raise DatasetError('Source exceeds byte budget')
                        self.members[rel] = f
        else:
            self.zip = zipfile.ZipFile(self.path)
            infos = self.zip.infolist()
            if len(infos) > MAX_ENTRIES:
                raise DatasetError('Too many archive entries')
            seen = set()
            total = 0
            for info in infos:
                rel = safe_name(info.filename)
                if rel in seen:
                    raise DatasetError('Duplicate archive member: ' + rel[:120])
                seen.add(rel)
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise DatasetError('Symlink in archive')
                if info.is_dir():
                    continue
                if relevant(rel) or rel == evidence:
                    if info.flag_bits & 1 or info.file_size > MAX_FILE or (info.file_size > 1024 * 1024 and info.file_size > max(info.compress_size, 1) * 200):
                        raise DatasetError('Encrypted, oversized or excessive-ratio member')
                    total += info.file_size
                    if total > MAX_TOTAL:
                        raise DatasetError('Archive exceeds byte budget')
                    self.members[rel] = info
        self.hashes = {name: sha(self.read(name)) for name in sorted(self.members)}
        # Pin the selected asset tree for both archive and directory sources.
        self.tree_sha = sha(encoded(self.hashes))
        self.archive_sha = file_sha(self.path) if self.zip else None
        expected = self.entry.get('sha256')
        if expected is not None and expected != (self.archive_sha or self.tree_sha):
            raise DatasetError('Input SHA-256 mismatch: ' + self.id)
        if evidence in self.members:
            self.evidence = self.read(evidence)
            if len(self.evidence) > 512 * 1024:
                raise DatasetError('License evidence is too large')
            try:
                self.evidence.decode('utf-8-sig')
            except UnicodeError as exc:
                raise DatasetError('License evidence must be UTF-8 text') from exc
        self.approved = (approval.get('allow_training') is True and bool(self.evidence.strip())
                         and all(isinstance(approval.get(k), str) and approval[k].strip()
                                 for k in ('license_id', 'attribution', 'reviewer', 'review_notes')))
        return self

    def __exit__(self, *args):
        if self.zip:
            self.zip.close()

    def read(self, name):
        member = self.members[name]
        try:
            if self.zip:
                with self.zip.open(member) as stream:
                    data = stream.read(MAX_FILE + 1)
            else:
                if member.is_symlink() or not member.resolve().is_relative_to(self.path):
                    raise DatasetError('Input changed to an unsafe path')
                with member.open('rb') as stream:
                    data = stream.read(MAX_FILE + 1)
        except (OSError, zipfile.BadZipFile, RuntimeError) as exc:
            raise DatasetError('Cannot read input member: ' + name[:120]) from exc
        if len(data) > MAX_FILE:
            raise DatasetError('Input exceeds per-file limit')
        if hasattr(self, 'hashes') and name in self.hashes and sha(data) != self.hashes[name]:
            raise DatasetError('Input changed during build: ' + name[:120])
        return data

    def info(self):
        return {'id': self.id, 'group': self.group, 'location': str(self.path),
                'url': self.entry.get('url'), 'revision': self.entry.get('revision'),
                'asset_tree_sha256': self.tree_sha, 'archive_sha256': self.archive_sha,
                'approved': self.approved, 'approval': self.entry.get('approval', {}),
                'license_sha256': sha(self.evidence) if self.evidence else None}


def vector(v, length):
    if not isinstance(v, list) or len(v) != length or any(type(x) not in (int, float) or not math.isfinite(x) for x in v):
        raise DatasetError('Malformed numeric vector')
    return v


def validate_elements(elements):
    if not isinstance(elements, list) or not 1 <= len(elements) <= 4096:
        raise DatasetError('Missing or excessive cuboid elements')
    for el in elements:
        if not isinstance(el, dict):
            raise DatasetError('Element must be an object')
        lo, hi = vector(el.get('from'), 3), vector(el.get('to'), 3)
        if any(a > b or a < -16 or b > 32 for a, b in zip(lo, hi)):
            raise DatasetError('Invalid cuboid bounds')
        rotation = el.get('rotation')
        if rotation is not None:
            if not isinstance(rotation, dict) or rotation.get('axis') not in ('x', 'y', 'z') or rotation.get('angle') not in (-45, -22.5, 0, 22.5, 45):
                raise DatasetError('Unsupported element rotation')
            vector(rotation.get('origin'), 3)
        faces = el.get('faces')
        if not isinstance(faces, dict) or not faces or set(faces) - DIRECTIONS:
            raise DatasetError('Missing or invalid cuboid faces')
        for face in faces.values():
            if not isinstance(face, dict) or not isinstance(face.get('texture'), str):
                raise DatasetError('Face texture is required')
            if 'uv' in face:
                vector(face['uv'], 4)
            if face.get('tintindex', -1) != -1:
                raise DatasetError('Runtime-tinted faces require a separate color resolver')
            if face.get('rotation', 0) not in (0, 90, 180, 270):
                raise DatasetError('Invalid face rotation')


class Resolver:
    def __init__(self, sources):
        self.sources = {s.id: s for s in sources}
        self.models = {}
        self.textures = {}
        self.errors = {}
        self.languages = {}
        self.raw = OrderedDict()
        for s in sources:
            for path in sorted(s.members):
                match = re.fullmatch(r'assets/([^/]+)/(models|textures)/(.+)\.(json|png)', path)
                if match and ((match[2], match[4]) in (('models', 'json'), ('textures', 'png'))):
                    rid = resource_id(match[1] + ':' + match[3])
                    collection = self.models if match[2] == 'models' else self.textures
                    collection[(s.id, rid)] = path
                lang = re.fullmatch(r'assets/([^/]+)/lang/(en_us|zh_cn)\.json', path)
                if lang:
                    try:
                        raw = s.read(path)
                        if len(raw) > MAX_JSON:
                            raise DatasetError('Language JSON exceeds byte limit')
                        data = parse(raw)
                        if not isinstance(data, dict):
                            raise DatasetError('Language file must be an object')
                        self.languages[(s.id, lang[1], lang[2])] = data
                    except DatasetError as exc:
                        self.errors[(s.id, path)] = str(exc)
        self.model_ids = {k[1] for k in self.models}
        self.locations = {}
        for table in (self.models, self.textures):
            index = {}
            for key in table:
                index.setdefault(key[1], []).append(key)
            self.locations[id(table)] = index
        if len(self.models) > MAX_MODELS:
            raise DatasetError('Too many model resources')

    def find(self, table, sid, rid):
        key = (sid, rid)
        if key in table:
            return key
        found = self.locations[id(table)].get(rid, [])
        if len(found) != 1:
            raise DatasetError(('Missing' if not found else 'Ambiguous') + ' resource: ' + rid)
        return found[0]

    def model(self, key):
        if key not in self.raw:
            raw = self.sources[key[0]].read(self.models[key])
            if len(raw) > MAX_JSON:
                raise DatasetError('Model JSON exceeds byte limit')
            data = parse(raw)
            if not isinstance(data, dict):
                raise DatasetError('Model JSON must be an object')
            self.raw[key] = data
            if len(self.raw) > 128:
                self.raw.popitem(last=False)
        self.raw.move_to_end(key)
        return self.raw[key]

    def resolve(self, key, stack=()):
        if key in stack or len(stack) >= 64:
            raise DatasetError('Cyclic or excessive parent chain')
        doc = self.model(key)
        if any(k in doc for k in ('loader', 'transform')) or doc.get('overrides'):
            raise DatasetError('Custom loader, root transform or dynamic overrides are not supported')
        textures = doc.get('textures', {})
        if not isinstance(textures, dict) or not all(isinstance(v, str) for v in textures.values()):
            raise DatasetError('Texture variables must be strings')
        parent = doc.get('parent')
        base = {'textures': {}, 'elements': None, 'display': {}, 'gui_light': 'side', 'ambientocclusion': True}
        deps = {key}
        mode = 'cuboid'
        if parent is not None:
            parent = resource_id(parent)
            if parent in FLAT and parent not in self.model_ids:
                mode = 'flat_item'
            else:
                other = self.find(self.models, key[0], parent)
                base, deps, mode = self.resolve(other, stack + (key,))
                deps = deps | {key}
        base = copy.deepcopy(base)
        base['textures'].update(textures)
        for name in ('elements', 'gui_light', 'ambientocclusion', 'render_type'):
            if name in doc:
                base[name] = doc[name]
        display = doc.get('display', {})
        if not isinstance(display, dict):
            raise DatasetError('Display must be an object')
        base['display'].update(display)
        if base['gui_light'] not in ('side', 'front') or type(base['ambientocclusion']) is not bool:
            raise DatasetError('Invalid model lighting properties')
        for transform in base['display'].values():
            if not isinstance(transform, dict):
                raise DatasetError('Invalid display transform')
            for field in ('rotation', 'translation', 'scale'):
                if field in transform:
                    vector(transform[field], 3)
        return base, deps, mode

    @staticmethod
    def binding(value, variables):
        seen = set()
        while value.startswith('#'):
            name = value[1:]
            if name in seen or name not in variables:
                raise DatasetError('Cyclic or missing texture variable: ' + name)
            seen.add(name)
            value = variables[name]
        return resource_id(value)

    def image(self, key, size):
        source = self.sources[key[0]]
        path = self.textures[key]
        if path + '.mcmeta' in source.members:
            meta = parse(source.read(path + '.mcmeta'))
            if not isinstance(meta, dict) or 'animation' in meta:
                raise DatasetError('Animated textures are quarantined')
        raw = source.read(path)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter('error', Image.DecompressionBombWarning)
                with Image.open(io.BytesIO(raw)) as im:
                    if im.format != 'PNG' or im.size != (size, size) or getattr(im, 'n_frames', 1) != 1:
                        raise DatasetError('Texture is not a static native-size PNG')
                    im.load()
                    rgba = im.convert('RGBA')
        except (OSError, ValueError, Image.DecompressionBombError, Image.DecompressionBombWarning) as exc:
            raise DatasetError('Invalid or oversized PNG') from exc
        if rgba.getchannel('A').getbbox() is None:
            raise DatasetError('Fully transparent texture')
        pixels = bytearray(rgba.tobytes())
        for start in range(0, len(pixels), 4):
            if not pixels[start + 3]:
                pixels[start:start + 3] = b'\0\0\0'
        colors = rgba.getcolors(size * size)
        return {'source': key[0], 'resource': key[1], 'path': path, 'sha256': sha(raw),
                'pixel_sha256': sha(bytes(pixels)), 'size': [size, size],
                'colors_rgba': len(colors)}, raw

    def record(self, key, size):
        doc, dependencies, mode = self.resolve(key)
        variables = doc['textures']
        used = set()
        parts = []
        if mode == 'flat_item':
            layers = [f'layer{i}' for i in range(5) if f'layer{i}' in variables]
            if not layers or layers != [f'layer{i}' for i in range(len(layers))]:
                raise DatasetError('Flat item layers must start at layer0 and be contiguous')
            used.update(self.binding(variables[k], variables) for k in layers)
            parts = [{'name': k, 'texture': self.binding(variables[k], variables)} for k in layers]
        else:
            validate_elements(doc['elements'])
            for n, el in enumerate(doc['elements']):
                part = copy.deepcopy(el)
                part['part_index'] = n
                for face in part['faces'].values():
                    rid = self.binding(face['texture'], variables)
                    face['texture_resource'] = rid
                    face['uv_explicit'] = 'uv' in face
                    used.add(rid)
                parts.append(part)
        if 'particle' in variables:
            used.add(self.binding(variables['particle'], variables))
        images, blobs = [], {}
        for rid in sorted(used):
            tex = self.find(self.textures, key[0], rid)
            image, raw = self.image(tex, size)
            images.append(image)
            blobs['textures/' + image['sha256'] + '.png'] = raw
            image['artifact'] = 'textures/' + image['sha256'] + '.png'
        source_ids = sorted({k[0] for k in dependencies} | {im['source'] for im in images})
        if not all(self.sources[s].approved for s in source_ids):
            raise DatasetError('Unapproved license in model or texture dependency closure')
        raw_models = []
        for dep in sorted(dependencies):
            if dep in self.models:
                raw = self.sources[dep[0]].read(self.models[dep])
                artifact = 'models/' + sha(raw) + '.json'
                blobs[artifact] = raw
                raw_models.append({'source': dep[0], 'resource': dep[1], 'artifact': artifact, 'sha256': sha(raw)})
        captions = {}
        ns, name = key[1].split(':', 1)
        if name.startswith(('item/', 'block/')):
            category, name = name.split('/', 1)
            translation = f'{category}.{ns}.{name.replace("/", ".")}'
            for lang in ('zh_cn', 'en_us'):
                words = self.languages.get((key[0], ns, lang), {}).get(translation)
                if isinstance(words, str) and words.strip():
                    captions[lang] = {'text': words, 'kind': 'localized_name', 'translation_key': translation, 'source': key[0]}
        return {'id': key[0] + '/' + key[1], 'source': key[0], 'resource': key[1],
                'task': 'texture_only' if mode == 'flat_item' else 'texture_and_model',
                'kind': mode, 'native_size': size, 'parts': parts, 'resolved_model': doc,
                'textures': images, 'model_files': raw_models, 'dependencies': source_ids,
                'families': sorted(s + '/' + rid for s, rid in dependencies if (s, rid) in self.models),
                'captions': captions, 'caption_note': 'Names only; no inferred color, material or part descriptions'}, blobs


def deduplicate(records):
    seen = {}
    for row in records:
        pixels = {im['resource']: im['pixel_sha256'] for im in row['textures']}
        parts = copy.deepcopy(row['parts'])
        for part in parts:
            part.pop('name', None)
            part.pop('part_index', None)
            if row['kind'] == 'flat_item':
                part['texture'] = pixels[part['texture']]
            else:
                for face in part['faces'].values():
                    face['texture'] = pixels[face.pop('texture_resource')]
        key = sha(encoded({'kind': row['kind'], 'parts': parts,
                           'display': row['resolved_model']['display'],
                           'gui_light': row['resolved_model']['gui_light'],
                           'ambientocclusion': row['resolved_model']['ambientocclusion'],
                           'render_type': row['resolved_model'].get('render_type')}))
        row['dedup_key'] = key
        row['duplicate_of'] = seen.get(key)
        seen.setdefault(key, row['id'])


class Groups:
    def __init__(self):
        self.parent = {}

    def root(self, key):
        self.parent.setdefault(key, key)
        while self.parent[key] != key:
            self.parent[key] = self.parent[self.parent[key]]
            key = self.parent[key]
        return key

    def join(self, a, b):
        a, b = self.root(a), self.root(b)
        self.parent[max(a, b)] = min(a, b)


def split_records(records, sources, fraction, seed):
    groups = Groups()
    owners = {}
    for row in records:
        rid = row['id']
        groups.root(rid)
        tokens = ['source:' + sources[s].group for s in row['dependencies']]
        tokens += ['family:' + f for f in row['families']]
        tokens += ['pixels:' + im['pixel_sha256'] for im in row['textures']]
        for token in tokens:
            if token in owners:
                groups.join(rid, owners[token])
            else:
                owners[token] = rid
    for row in records:
        group = groups.root(row['id'])
        h = sha((str(seed) + ':' + group).encode())
        row['group'] = sha(group.encode())[:20]
        row['split'] = 'validation' if int(h, 16) / 2**256 < fraction else 'train'


def put(folder, name, data):
    safe_name(name)
    path = folder / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != data:
            raise DatasetError('Artifact hash collision')
    else:
        path.write_bytes(data)


def build(manifest, dest, size=16, fraction=0.2, seed=0):
    manifest, dest = Path(manifest).resolve(), Path(dest).absolute()
    if size not in (16, 32) or not 0 <= fraction < 1:
        raise DatasetError('Size must be 16 or 32; validation fraction must be in [0, 1)')
    if manifest.stat().st_size > 1024 * 1024:
        raise DatasetError('Manifest too large')
    config = parse(manifest.read_bytes())
    if not isinstance(config, dict) or config.get('schema') != SCHEMA or not isinstance(config.get('sources'), list):
        raise DatasetError('Expected sic-joint-dataset-v1 manifest with sources list')
    if not 1 <= len(config['sources']) <= 256:
        raise DatasetError('Add 1..256 reviewed local sources to the manifest')
    if dest.exists() or dest.is_symlink():
        raise DatasetError('Output must not exist; never overwrite a dataset')
    sources = [Source(e, manifest.parent) for e in config['sources']]
    if len({s.id for s in sources}) != len(sources):
        raise DatasetError('Duplicate source id')
    if any(s.path.is_dir() and dest.resolve().is_relative_to(s.path) for s in sources):
        raise DatasetError('Output must be outside all source trees')
    dest.parent.mkdir(parents=True, exist_ok=True)
    with ExitStack() as stack, tempfile.TemporaryDirectory(prefix='.sic-dataset-', dir=dest.parent) as tmp:
        sources = [stack.enter_context(s) for s in sources]
        graph = Resolver(sources)
        stage = Path(tmp) / 'dataset'
        stage.mkdir()
        records, quarantine = [], []
        stored, output_bytes = set(), 0
        for key in sorted(graph.models):
            try:
                record, blobs = graph.record(key, size)
            except (DatasetError, RecursionError) as exc:
                quarantine.append({'source': key[0], 'resource': key[1], 'path': graph.models[key], 'reason': str(exc)[:300]})
                continue
            for name, data in blobs.items():
                if name not in stored:
                    output_bytes += len(data)
                    stored.add(name)
                if output_bytes > MAX_OUTPUT:
                    raise DatasetError('Output exceeds byte budget; build a smaller source batch')
                put(stage, name, data)
            records.append(record)
        deduplicate(records)
        split_records(records, graph.sources, fraction, seed)
        for (sid, path), message in sorted(graph.errors.items()):
            quarantine.append({'source': sid, 'path': path, 'reason': message})
        for source in sources:
            if source.evidence:
                put(stage, 'licenses/' + source.id + '.txt', source.evidence)
        examples = [r for r in records if r['duplicate_of'] is None]
        train = sum(r['split'] == 'train' for r in records)
        validation = len(records) - train
        summary = {'schema': SCHEMA, 'models_seen': len(graph.models), 'accepted': len(records),
                   'quarantined': len(quarantine), 'train': train, 'validation': validation,
                   'unique_examples': len(examples), 'duplicates': len(records) - len(examples),
                   'training_examples': sum(r['split'] == 'train' for r in examples),
                   'validation_examples': sum(r['split'] == 'validation' for r in examples),
                   'textures_seen': len(graph.textures),
                   'groups': len({r['group'] for r in records}), 'native_size': size,
                   'tasks': {k: sum(r['task'] == k for r in records) for k in ('texture_only', 'texture_and_model')},
                   'validation_fraction': fraction, 'seed': seed,
                   'warnings': ([] if train and validation else ['One split is empty; do not claim held-out evaluation']),
                   'manifest_sha256': file_sha(manifest),
                   'limits': {'member_bytes': MAX_FILE, 'source_bytes': MAX_TOTAL, 'source_entries': MAX_ENTRIES, 'json_bytes': MAX_JSON, 'output_asset_bytes': MAX_OUTPUT}}
        put(stage, 'index.jsonl', b''.join(encoded(r) for r in records))
        for split in ('train', 'validation'):
            put(stage, split + '.jsonl', b''.join(encoded(r) for r in examples if r['split'] == split))
        put(stage, 'quarantine.jsonl', b''.join(encoded(r) for r in quarantine))
        put(stage, 'sources.json', encoded([s.info() for s in sources]))
        used_textures = {(im['source'], im['resource']) for r in records for im in r['textures']}
        unpaired = [{'source': k[0], 'resource': k[1], 'path': path,
                     'sha256': graph.sources[k[0]].hashes[path], 'reason': 'Not linked to an accepted model'}
                    for k, path in sorted(graph.textures.items()) if k not in used_textures]
        summary['unpaired_textures'] = len(unpaired)
        put(stage, 'unpaired-textures.jsonl', b''.join(encoded(r) for r in unpaired))
        put(stage, 'summary.json', encoded(summary))
        checks = {p.relative_to(stage).as_posix(): file_sha(p) for p in sorted(stage.rglob('*')) if p.is_file()}
        put(stage, 'checksums.json', encoded(checks))
        verify(stage)
        for source in sources:
            if source.archive_sha is not None and file_sha(source.path) != source.archive_sha:
                raise DatasetError('Archive changed during build')
            for name in source.members:
                source.read(name)
        if dest.exists():
            raise DatasetError('Output appeared during build')
        stage.rename(dest)
    return summary


def verify(folder):
    folder = Path(folder)
    if folder.is_symlink() or not folder.is_dir():
        raise DatasetError('Expected a regular dataset directory')
    paths = list(folder.rglob('*'))
    if any(p.is_symlink() for p in paths):
        raise DatasetError('Dataset contains symlinks')
    checks = parse((folder / 'checksums.json').read_bytes())
    actual = {p.relative_to(folder).as_posix() for p in paths if p.is_file()} - {'checksums.json'}
    if not isinstance(checks, dict) or actual != set(checks):
        raise DatasetError('Dataset inventory mismatch')
    for name, digest in checks.items():
        safe_name(name)
        if not isinstance(digest, str) or file_sha(folder / name) != digest:
            raise DatasetError('Dataset checksum mismatch: ' + name)
    summary = parse((folder / 'summary.json').read_bytes())
    raw_sources = parse((folder / 'sources.json').read_bytes())
    if not isinstance(raw_sources, list) or any(not isinstance(s, dict) or not isinstance(s.get('id'), str)
            or not re.fullmatch(r'[a-zA-Z0-9_-]{1,80}', s['id']) for s in raw_sources):
        raise DatasetError('Invalid source provenance')
    sources = {s['id']: s for s in raw_sources}
    if len(sources) != len(raw_sources):
        raise DatasetError('Duplicate provenance source')
    records = [parse(line) for line in (folder / 'index.jsonl').read_bytes().splitlines()]
    if summary.get('schema') != SCHEMA or summary.get('accepted') != len(records):
        raise DatasetError('Dataset summary mismatch')
    groups, pixels, families, source_groups, ids = {}, {}, {}, {}, set()
    for row in records:
        if row['id'] in ids or row['split'] not in ('train', 'validation'):
            raise DatasetError('Duplicate record or invalid split')
        ids.add(row['id'])
        for sid in row['dependencies']:
            source = sources.get(sid, {})
            if not source.get('approved') or not source.get('license_sha256'):
                raise DatasetError('Unapproved training dependency')
            if file_sha(folder / 'licenses' / (sid + '.txt')) != source['license_sha256']:
                raise DatasetError('License evidence mismatch')
        for table, keys in ((groups, [row['group']]), (pixels, [im['pixel_sha256'] for im in row['textures']]),
                            (families, row['families']),
                            (source_groups, [sources[s]['group'] for s in row['dependencies']])):
            for key in keys:
                if key in table and table[key] != row['split']:
                    raise DatasetError('Train/validation leakage')
                table[key] = row['split']
        for asset in row['textures'] + row['model_files']:
            if checks.get(asset['artifact']) != asset['sha256']:
                raise DatasetError('Missing or inconsistent artifact')
    unique = [r for r in records if r['duplicate_of'] is None]
    if summary['unique_examples'] != len(unique):
        raise DatasetError('Unique example count mismatch')
    by_id = {r['id']: r for r in unique}
    for row in records:
        if row['duplicate_of'] is not None:
            original = by_id.get(row['duplicate_of'])
            if original is None or original['dedup_key'] != row['dedup_key'] or original['split'] != row['split']:
                raise DatasetError('Invalid duplicate provenance')
    for split in ('train', 'validation'):
        data = b''.join(encoded(r) for r in unique if r['split'] == split)
        if (folder / (split + '.jsonl')).read_bytes() != data:
            raise DatasetError('Training manifest mismatch')
    return summary


def export_record(folder, record_id, dest):
    folder, dest = Path(folder), Path(dest).absolute()
    verify(folder)
    rows = [parse(line) for line in (folder / 'index.jsonl').read_bytes().splitlines()]
    matches = [row for row in rows if row['id'] == record_id]
    if len(matches) != 1:
        raise DatasetError('Expected one exact record id')
    if dest.exists() or dest.is_symlink():
        raise DatasetError('Export output must not exist')
    if dest.resolve().is_relative_to(folder.resolve()):
        raise DatasetError('Export must be outside the dataset')
    row = matches[0]
    sources = {s['id']: s for s in parse((folder / 'sources.json').read_bytes())}
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.sic-export-', dir=dest.parent) as tmp:
        stage = Path(tmp) / 'bundle'
        stage.mkdir()
        for kind, assets in (('models', row['model_files']), ('textures', row['textures'])):
            suffix = '.json' if kind == 'models' else '.png'
            for asset in assets:
                ns, name = resource_id(asset['resource']).split(':', 1)
                data = (folder / asset['artifact']).read_bytes()
                if sha(data) != asset['sha256']:
                    raise DatasetError('Asset changed during export')
                put(stage, 'assets/' + ns + '/' + kind + '/' + name + suffix, data)
        for sid in row['dependencies']:
            data = (folder / 'licenses' / (sid + '.txt')).read_bytes()
            if sha(data) != sources[sid]['license_sha256']:
                raise DatasetError('License changed during export')
            put(stage, 'licenses/' + sid + '.txt', data)
        put(stage, 'NOTICE.json', encoded({'schema': SCHEMA, 'record': record_id,
            'sources': [sources[s] for s in row['dependencies']],
            'note': 'Asset tree only; not an installable mod or resource pack. Vanilla built-in parents remain external.'}))
        checks = {p.relative_to(stage).as_posix(): file_sha(p) for p in sorted(stage.rglob('*')) if p.is_file()}
        put(stage, 'checksums.json', encoded(checks))
        if dest.exists():
            raise DatasetError('Output appeared during export')
        stage.rename(dest)
    return {'record': record_id, 'out': str(dest), 'files': len(checks),
            'kind': row['kind'], 'standalone_resource_pack': False}


def add_parser(sub):
    parser = sub.add_parser('dataset', help='构建并核验贴图＋模型联合数据集（不加载AI模型）')
    ops = parser.add_subparsers(dest='dataset_cmd', required=True)
    init = ops.add_parser('init', help='创建空来源清单；不自动授予许可')
    init.add_argument('--out', required=True)
    make = ops.add_parser('build', help='导入本地 JAR/ZIP/资源目录并建立依赖与隔离清单')
    make.add_argument('--manifest', required=True)
    make.add_argument('--out', required=True)
    make.add_argument('--size', type=int, choices=(16, 32), default=16)
    make.add_argument('--validation-fraction', type=float, default=0.2)
    make.add_argument('--seed', type=int, default=0)
    audit = ops.add_parser('verify', help='检查产物哈希、许可记录和数据集泄漏')
    audit.add_argument('--dataset', required=True)
    export = ops.add_parser('export', help='导出单条样本的原始模型、贴图及许可（非安装包）')
    export.add_argument('--dataset', required=True)
    export.add_argument('--record', required=True)
    export.add_argument('--out', required=True)
    for p in (init, make, audit, export):
        p.add_argument('--json', action='store_true')
        p.add_argument('--models', help=argparse.SUPPRESS)


def run_cli(args):
    try:
        if args.dataset_cmd == 'init':
            path = Path(args.out)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as stream:
                stream.write(encoded({'schema': SCHEMA, 'sources': []}))
            result = {'manifest': str(path), 'sources': 0, 'note': 'Add sources and review their asset licenses before building'}
        elif args.dataset_cmd == 'build':
            result = build(args.manifest, args.out, args.size, args.validation_fraction, args.seed)
        elif args.dataset_cmd == 'export':
            result = export_record(args.dataset, args.record, args.out)
        else:
            result = verify(args.dataset)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True, allow_nan=False))
        return 0
    except (DatasetError, OSError, zipfile.BadZipFile, KeyError, TypeError, RecursionError) as exc:
        print('数据集错误：' + str(exc)[:400], file=__import__('sys').stderr)
        return 1

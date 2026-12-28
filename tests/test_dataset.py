"""Offline fixtures: original pixels/cuboids only; no third-party assets or credentials."""
import copy
import io
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from PIL import Image
from staritem.dataset import (SCHEMA, DatasetError, Source, build, encoded, file_sha, parse,
                              resource_id, sha, verify)


def png(color=(180, 20, 20, 255), size=16, transparent_rgb=None):
    im = Image.new('RGBA', (size, size), color)
    im.putpixel((0, 0), (*(transparent_rgb or (0, 0, 0)), 0))
    out = io.BytesIO()
    im.save(out, format='PNG')
    return out.getvalue()


def cuboid(texture='#body'):
    return {'textures': {'body': 'sample:item/red'}, 'elements': [
        {'name': 'head', 'from': [2, 4, 6], 'to': [12, 14, 10],
         'faces': {'north': {'texture': texture, 'uv': [0, 0, 16, 16]},
                   'south': {'texture': texture}}}]}


class DatasetTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='sic-tests-')
        self.root = Path(self.temp.name)
        self.pack = self.root / 'pack'
        self.pack.mkdir()
        self.base_files = {
            'LICENSE': b'Original test fixtures, dedicated to public domain for these tests.\n',
            'assets/sample/textures/item/red.png': png(),
            'assets/sample/models/item/widget.json': encoded(cuboid()),
            'assets/sample/lang/zh_cn.json': encoded({'item.sample.widget': '红色测试物品'}),
            'assets/sample/lang/en_us.json': encoded({'item.sample.widget': 'Red test widget'})}
        self.install(self.base_files)
        self.entry = {'id': 'sample', 'path': str(self.pack), 'group': 'original-fixtures',
                      'approval': {'allow_training': True, 'license_id': 'CC0-1.0',
                                   'attribution': 'Original test fixture', 'evidence': 'LICENSE',
                                   'reviewer': 'test-fixture-author',
                                   'review_notes': 'Authored only for these automated tests; not a third-party asset approval'}}

    def tearDown(self):
        self.temp.cleanup()

    def install(self, files, directory=None):
        directory = directory or self.pack
        for name, value in files.items():
            p = directory / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(value)

    def model(self, name, data):
        self.install({'assets/sample/models/' + name + '.json': encoded(data)})

    def manifest(self, entries=None):
        path = self.root / 'sources.json'
        path.write_bytes(encoded({'schema': SCHEMA, 'sources': entries or [self.entry]}))
        return path

    def make(self, entries=None, name='dataset', **kwargs):
        out = self.root / name
        report = build(self.manifest(entries), out, **kwargs)
        rows = [parse(line) for line in (out / 'index.jsonl').read_bytes().splitlines()]
        rejected = [parse(line) for line in (out / 'quarantine.jsonl').read_bytes().splitlines()]
        return out, report, rows, rejected

    def archive(self, files=None, name='mod.jar'):
        path = self.root / name
        with zipfile.ZipFile(path, 'w', zipfile.ZIP_DEFLATED) as z:
            for key, data in (files or self.base_files).items():
                z.writestr(key, data)
        entry = copy.deepcopy(self.entry)
        entry['path'] = str(path)
        entry['sha256'] = file_sha(path)
        return entry

    def test_cuboid_uv_captions_and_hashes(self):
        out, report, rows, rejected = self.make()
        self.assertEqual(report['accepted'], 1)
        self.assertEqual(report['tasks']['texture_and_model'], 1)
        self.assertFalse(rejected)
        row = rows[0]
        self.assertEqual(row['parts'][0]['name'], 'head')
        self.assertEqual(row['parts'][0]['faces']['north']['uv'], [0, 0, 16, 16])
        self.assertFalse(row['parts'][0]['faces']['south']['uv_explicit'])
        self.assertEqual(row['captions']['zh_cn']['text'], '红色测试物品')
        self.assertEqual(row['textures'][0]['size'], [16, 16])
        self.assertEqual(verify(out), report)
        self.assertTrue(report['warnings'])

    def test_archive_roundtrip(self):
        out, summary, rows, _ = self.make([self.archive()])
        self.assertEqual(summary['accepted'], 1)
        image = rows[0]['textures'][0]
        self.assertEqual((out / image['artifact']).read_bytes(), self.base_files[image['path']])
        self.assertTrue(parse((out / 'sources.json').read_bytes())[0]['archive_sha256'])

    def test_flat_handheld_is_not_fake_3d(self):
        self.model('item/widget', {'parent': 'item/handheld', 'textures': {'layer0': 'sample:item/red'}})
        _, summary, rows, _ = self.make()
        self.assertEqual(summary['tasks']['texture_only'], 1)
        self.assertEqual(rows[0]['kind'], 'flat_item')
        self.assertIsNone(rows[0]['resolved_model']['elements'])

    def test_parent_variables_and_display(self):
        self.model('base', dict(cuboid(), display={'gui': {'rotation': [30, 45, 0]}}))
        self.model('item/widget', {'parent': 'sample:base', 'textures': {'body': '#paint', 'paint': 'sample:item/red'},
                                    'display': {'ground': {'translation': [0, 1, 0]}}})
        _, _, rows, _ = self.make()
        row = next(r for r in rows if r['resource'] == 'sample:item/widget')
        self.assertEqual(len(row['model_files']), 2)
        self.assertEqual(set(row['resolved_model']['display']), {'gui', 'ground'})
        self.assertEqual(row['parts'][0]['faces']['north']['texture_resource'], 'sample:item/red')

    def test_missing_variable_is_quarantined(self):
        self.model('item/widget', cuboid('#absent'))
        _, report, rows, q = self.make()
        self.assertFalse(rows)
        self.assertEqual(report['accepted'], 0)
        self.assertIn('missing texture variable', q[0]['reason'])

    def test_variable_and_parent_cycles(self):
        self.model('item/widget', {'parent': 'sample:loop'})
        self.model('loop', {'parent': 'sample:item/widget'})
        _, _, rows, q = self.make()
        self.assertFalse(rows)
        self.assertEqual(len(q), 2)
        self.assertTrue(all('Cyclic' in r['reason'] for r in q))

    def test_texture_cycle(self):
        doc = cuboid()
        doc['textures'] = {'body': '#loop', 'loop': '#body'}
        self.model('item/widget', doc)
        _, _, rows, q = self.make()
        self.assertFalse(rows)
        self.assertIn('Cyclic', q[0]['reason'])

    def test_missing_parent(self):
        self.model('item/widget', {'parent': 'sample:not_installed'})
        _, _, rows, q = self.make()
        self.assertFalse(rows)
        self.assertIn('Missing resource', q[0]['reason'])

    def test_unknown_custom_and_dynamic_quarantine(self):
        for flag, value in [('loader', 'mod:custom'), ('overrides', [{'predicate': {}, 'model': 'sample:x'}]),
                            ('transform', {'rotation': [0, 0, 0]})]:
            with self.subTest(flag=flag):
                self.model('item/widget', dict(cuboid(), **{flag: value}))
                _, _, rows, q = self.make(name=flag)
                self.assertFalse(rows)
                self.assertIn('not supported', q[0]['reason'])

    def test_no_license_means_no_training_bytes(self):
        entry = copy.deepcopy(self.entry)
        del entry['approval']
        out, summary, rows, q = self.make([entry])
        self.assertFalse(rows)
        self.assertIn('Unapproved', q[0]['reason'])
        self.assertFalse((out / 'textures').exists())
        self.assertFalse((out / 'models').exists())

    def test_approval_is_strict_boolean_and_evidence_required(self):
        for field, value in [('allow_training', 'true'), ('evidence', 'MISSING'), ('reviewer', ''), ('license_id', '')]:
            with self.subTest(field=field):
                entry = copy.deepcopy(self.entry)
                entry['approval'][field] = value
                _, summary, rows, _ = self.make([entry], name=field)
                self.assertEqual(summary['accepted'], 0)

    def test_cross_source_permission_closure(self):
        parent = self.root / 'parent'
        parent.mkdir()
        self.install({'LICENSE': self.base_files['LICENSE'], 'assets/other/models/base.json': encoded(cuboid())}, parent)
        self.model('item/widget', {'parent': 'other:base'})
        other = dict(self.entry, id='other', group='other', path=str(parent), approval={})
        _, _, rows, q = self.make([self.entry, other])
        self.assertFalse(rows)
        self.assertTrue(any('Unapproved' in r['reason'] for r in q))

    def test_unqualified_references_default_to_minecraft(self):
        self.assertEqual(resource_id('item/red'), 'minecraft:item/red')
        self.model('item/widget', cuboid('item/red'))
        _, _, rows, q = self.make()
        self.assertFalse(rows)
        self.assertIn('minecraft:item/red', q[0]['reason'])

    def test_no_downscaling_animated_or_blank(self):
        for name, data in [('large', png(size=32)), ('blank', png((1, 2, 3, 0))), ('corrupt', b'not png')]:
            with self.subTest(name=name):
                self.install({'assets/sample/textures/item/red.png': data})
                _, _, rows, q = self.make(name=name)
                self.assertFalse(rows)
                self.assertEqual(len(q), 1)
        self.install({'assets/sample/textures/item/red.png': png(),
                      'assets/sample/textures/item/red.png.mcmeta': encoded({'animation': {}})})
        _, _, rows, q = self.make(name='animated')
        self.assertFalse(rows)
        self.assertIn('Animated', q[0]['reason'])

    def test_native_32_explicit(self):
        self.install({'assets/sample/textures/item/red.png': png(size=32)})
        _, _, rows, _ = self.make(size=32)
        self.assertEqual(rows[0]['native_size'], 32)

    def test_duplicate_pixels_cannot_cross_splits(self):
        other = self.root / 'copy'
        other.mkdir()
        files = dict(self.base_files)
        files['assets/sample/textures/item/red.png'] = png(transparent_rgb=(40, 50, 60))
        self.install(files, other)
        entry = dict(self.entry, id='duplicate', group='separate-source', path=str(other))
        _, summary, rows, _ = self.make([self.entry, entry])
        self.assertEqual(len(rows), 2)
        self.assertEqual(len({r['textures'][0]['pixel_sha256'] for r in rows}), 1)
        self.assertEqual(len({r['group'] for r in rows}), 1)
        self.assertEqual(len({r['split'] for r in rows}), 1)

    def test_same_source_group_does_not_leak(self):
        self.model('item/other', {'parent': 'minecraft:item/generated', 'textures': {'layer0': 'sample:item/green'}})
        self.install({'assets/sample/textures/item/green.png': png((10, 180, 10, 255))})
        _, _, rows, _ = self.make()
        self.assertEqual(len(rows), 2)
        self.assertEqual(len({r['split'] for r in rows}), 1)

    def test_deterministic_build_and_no_overwrite(self):
        out, _, _, _ = self.make()
        second, _, _, _ = self.make(name='second')
        self.assertEqual((out / 'checksums.json').read_bytes(), (second / 'checksums.json').read_bytes())
        with self.assertRaises(DatasetError):
            build(self.manifest(), out)

    def test_changed_payload_detected(self):
        out, _, rows, _ = self.make()
        (out / rows[0]['textures'][0]['artifact']).write_bytes(png((1, 1, 1, 255)))
        with self.assertRaises(DatasetError):
            verify(out)

    def test_added_file_and_symlink_detected(self):
        out, _, _, _ = self.make()
        (out / 'unexpected.txt').write_text('extra')
        with self.assertRaises(DatasetError):
            verify(out)
        (out / 'unexpected.txt').unlink()
        (out / 'link').symlink_to(self.pack / 'LICENSE')
        with self.assertRaises(DatasetError):
            verify(out)

    def test_source_symlink_rejected(self):
        (self.pack / 'unsafe').symlink_to(self.root)
        with self.assertRaises(DatasetError):
            self.make()
        self.assertFalse((self.root / 'dataset').exists())

    def test_archive_traversal_duplicates_and_symlinks(self):
        for name in ('../escape', '/absolute', 'bad\\path', 'C:/drive'):
            with self.subTest(name=name):
                entry = self.archive(dict(self.base_files, **{name: b'x'}), name='bad.jar')
                with self.assertRaises(DatasetError):
                    self.make([entry])
        bad = self.root / 'duplicate.jar'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            with zipfile.ZipFile(bad, 'w') as z:
                z.writestr('LICENSE', 'one')
                z.writestr('LICENSE', 'two')
        with self.assertRaises(DatasetError):
            self.make([dict(self.entry, path=str(bad))])
        link = self.root / 'link.jar'
        with zipfile.ZipFile(link, 'w') as z:
            info = zipfile.ZipInfo('link')
            info.create_system = 3
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            z.writestr(info, '../elsewhere')
        with self.assertRaises(DatasetError):
            self.make([dict(self.entry, path=str(link))])

    def test_input_pin_and_duplicate_source(self):
        entry = self.archive()
        entry['sha256'] = '0' * 64
        with self.assertRaises(DatasetError):
            self.make([entry])
        with self.assertRaises(DatasetError):
            self.make([self.entry, self.entry])

    def test_invalid_json_and_bounds_are_quarantined(self):
        for name, payload in [('keys', b'{"textures":{},"textures":{}}'),
                              ('nan', b'{"elements": [NaN]}'), ('syntax', b'{')]:
            self.install({'assets/sample/models/item/widget.json': payload})
            _, _, rows, q = self.make(name=name)
            self.assertFalse(rows)
            self.assertIn('JSON', q[0]['reason'])
        doc = cuboid()
        doc['elements'][0]['from'] = [99, 0, 0]
        self.model('item/widget', doc)
        _, _, rows, _ = self.make(name='bounds')
        self.assertFalse(rows)

    def test_output_inside_source_is_rejected(self):
        with self.assertRaises(DatasetError):
            build(self.manifest(), self.pack / 'output')

    def test_cli_end_to_end_and_empty_manifest(self):
        env = dict(os.environ)
        env.pop('KAGGLE_API_TOKEN', None)
        cmd = [sys.executable, '-B', '-m', 'staritem.advanced_cli', 'dataset']
        init = self.root / 'empty.json'
        def run(*args):
            return subprocess.run(cmd + list(args), cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
        result = run('init', '--out', str(init), '--json')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(parse(init.read_bytes())['sources'], [])
        self.assertNotEqual(run('build', '--manifest', str(init), '--out', str(self.root / 'empty')).returncode, 0)
        out = self.root / 'cli'
        result = run('build', '--manifest', str(self.manifest()), '--out', str(out), '--json')
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['accepted'], 1)
        self.assertEqual(run('verify', '--dataset', str(out), '--json').returncode, 0)
        self.assertNotEqual(run('init', '--out', str(init)).returncode, 0)


    def test_canonical_training_lists_and_export(self):
        from staritem.dataset import export_record
        self.model('item/copy', cuboid())
        out, report, rows, _ = self.make()
        self.assertEqual(report['unique_examples'], 1)
        self.assertEqual(report['duplicates'], 1)
        self.assertEqual(sum(r['duplicate_of'] is None for r in rows), 1)
        training_lines = (out / 'train.jsonl').read_bytes().splitlines() + (out / 'validation.jsonl').read_bytes().splitlines()
        self.assertEqual(len(training_lines), 1)
        dest = self.root / 'exported'
        report = export_record(out, rows[0]['id'], dest)
        self.assertFalse(report['standalone_resource_pack'])
        self.assertTrue((dest / 'licenses/sample.txt').is_file())
        for asset in rows[0]['textures']:
            ns, name = asset['resource'].split(':', 1)
            self.assertEqual((dest / f'assets/{ns}/textures/{name}.png').read_bytes(),
                             (out / asset['artifact']).read_bytes())
        with self.assertRaises(DatasetError):
            export_record(out, rows[0]['id'], dest)
        with self.assertRaises(DatasetError):
            export_record(out, 'missing', self.root / 'absent')
        with self.assertRaises(DatasetError):
            export_record(out, rows[0]['id'], out / 'nested')

    def test_abstract_parent_can_be_completed_by_child(self):
        self.model('abstract', {'textures': {'body': 'sample:item/red'}})
        self.model('item/widget', dict(cuboid(), parent='sample:abstract'))
        _, report, rows, q = self.make()
        self.assertEqual(report['accepted'], 1)
        self.assertEqual(len(q), 1)
        self.assertEqual(len(rows[0]['model_files']), 2)

    def test_runtime_tint_and_bad_display_quarantine(self):
        doc = cuboid()
        doc['elements'][0]['faces']['north']['tintindex'] = 0
        self.model('item/widget', doc)
        _, _, rows, q = self.make(name='tint')
        self.assertFalse(rows)
        self.assertIn('tinted', q[0]['reason'])
        doc = dict(cuboid(), display={'gui': {'scale': [1, 1]}})
        self.model('item/widget', doc)
        _, _, rows, q = self.make(name='display')
        self.assertFalse(rows)
        self.assertIn('vector', q[0]['reason'])

    def test_unpaired_texture_inventory(self):
        self.install({'assets/sample/textures/item/unused.png': png((20, 20, 180, 255))})
        out, report, _, _ = self.make()
        self.assertEqual(report['textures_seen'], 2)
        self.assertEqual(report['unpaired_textures'], 1)
        unused = parse((out / 'unpaired-textures.jsonl').read_bytes().strip())
        self.assertEqual(unused['resource'], 'sample:item/unused')

    def test_ambiguous_external_resources_do_not_get_arbitrary_precedence(self):
        entries = [self.entry]
        self.model('item/widget', dict(cuboid('other:item/color')))
        for sid in ('pack_a', 'pack_b'):
            path = self.root / sid
            path.mkdir()
            self.install({'LICENSE': self.base_files['LICENSE'],
                          'assets/other/textures/item/color.png': png()}, path)
            entries.append(dict(self.entry, id=sid, group=sid, path=str(path)))
        _, _, rows, q = self.make(entries)
        self.assertFalse(rows)
        self.assertIn('Ambiguous', q[0]['reason'])

    def test_directory_entry_budget_counts_directories(self):
        from unittest.mock import patch
        (self.pack / 'empty-directory').mkdir()
        with patch('staritem.dataset.MAX_ENTRIES', 2):
            with self.assertRaises(DatasetError):
                self.make()
        self.assertFalse((self.root / 'dataset').exists())

    def test_finite_numeric_json(self):
        for text in (b'{"x":1e9999}', b'{"x":Infinity}', b'{"x":NaN}'):
            with self.assertRaises(DatasetError):
                parse(text)

    def test_budget_failure_is_atomic(self):
        from unittest.mock import patch
        with patch('staritem.dataset.MAX_OUTPUT', 1):
            with self.assertRaises(DatasetError):
                self.make()
        self.assertFalse((self.root / 'dataset').exists())
        self.assertFalse(list(self.root.glob('.sic-dataset-*')))

    def test_oversized_json_quarantined(self):
        from unittest.mock import patch
        with patch('staritem.dataset.MAX_JSON', 10):
            _, _, rows, q = self.make()
        self.assertFalse(rows)
        self.assertTrue(any('byte limit' in r['reason'] for r in q))

    def test_directory_changes_are_detected_on_reread(self):
        with Source(self.entry, self.root) as source:
            self.install({'assets/sample/textures/item/red.png': png((20, 10, 200, 255))})
            with self.assertRaises(DatasetError):
                source.read('assets/sample/textures/item/red.png')

    def test_cli_export(self):
        out, _, rows, _ = self.make()
        env = dict(os.environ)
        env.pop('KAGGLE_API_TOKEN', None)
        dest = self.root / 'cli-export'
        proc = subprocess.run([sys.executable, '-B', '-m', 'staritem.advanced_cli',
            'dataset', 'export', '--dataset', str(out), '--record', rows[0]['id'], '--out', str(dest), '--json'],
            cwd=ROOT, env=env, capture_output=True, text=True, timeout=30)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue((dest / 'NOTICE.json').is_file())


if __name__ == '__main__':
    unittest.main()

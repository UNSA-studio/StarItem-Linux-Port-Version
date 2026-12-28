"""Offline checks for native paired data, DDIM controls and private kernel packaging."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'training'))
from diffusion import cosine_alphas_cumprod, ddim_sample
from kaggle_pilot import stage_kernel, check_download, digest, RESULTS
from sprites import make_pairs


class TrainingTests(unittest.TestCase):
    def test_data_splits(self):
        d = make_pairs()
        self.assertEqual(d['images'].shape, (672, 16, 16, 4))
        swap = d['swap']
        np.testing.assert_array_equal(swap, np.arange(672) ^ 1)
        np.testing.assert_array_equal(d['holdout'], d['holdout'][swap])
        self.assertEqual(int(d['holdout'].sum()), 96)
        np.testing.assert_array_equal(d['images'][::2, :, :, 3], d['images'][1::2, :, :, 3])
        self.assertEqual(set(np.unique(d['images'][:, :, :, 3])), {0, 255})
        self.assertEqual(d['captions'][0], '')
        self.assertGreater(len(d['captions']), 3000)
        self.assertTrue((d['indices'] >= 0).all())
        self.assertTrue((d['indices'] < len(d['captions'])).all())
        np.testing.assert_array_equal(d['images'][d['images'][:, :, :, 3] == 0], 0)

    def test_shared_ddim_noise(self):
        class Net:
            def __call__(self, x, *args):
                return torch.zeros_like(x)
        c = torch.zeros(4, 2, 3)
        mask = torch.ones(4, 2, dtype=torch.bool)
        args = (Net(), c, mask, c[:1], mask[:1], 16, 0, cosine_alphas_cumprod())
        def sample(paired):
            return ddim_sample(*args, steps=2, paired=paired, generator=torch.Generator().manual_seed(3))
        x = sample(True)
        torch.testing.assert_close(x[::2], x[1::2], atol=0, rtol=0)
        torch.testing.assert_close(x, sample(True), atol=0, rtol=0)
        self.assertFalse(torch.equal(sample(False)[0], sample(False)[1]))
        with self.assertRaises(ValueError):
            ddim_sample(Net(), c[:3], mask[:3], c[:1], mask[:1], 16, 0, args[-1], paired=True)

    def test_private_kernel(self):
        meta = {'dataset': 'offline/sic-native-pairs-test', 'inputs': {'mo.npz': 'a'*64, 'pairs.npz': 'b'*64}}
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / 'kernel'
            ref = stage_kernel(meta, folder, 600, 24)
            m = json.loads((folder / 'kernel-metadata.json').read_text())
            self.assertTrue(m['is_private'])
            self.assertTrue(m['enable_gpu'])
            self.assertFalse(m['enable_internet'])
            self.assertEqual(m['dataset_sources'], [meta['dataset']])
            code = (folder / 'pilot.py').read_text()
            compile(code, 'pilot.py', 'exec')
            self.assertNotIn('KAGGLE_API_TOKEN', code)
            self.assertNotIn('from model import', code)
            self.assertNotIn('from diffusion import', code)
            self.assertEqual(len(list(folder.iterdir())), 2)
            again = stage_kernel(meta, Path(tmp) / 'again', 600, 24)
            self.assertEqual(ref, again)
            with self.assertRaises(ValueError):
                stage_kernel(meta, Path(tmp) / 'bad', 600, 3)

    def test_output_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            job = {'inputs': {'mo.npz': 'base'}, 'steps': 600, 'batch': 24}
            for name in RESULTS:
                (out / name).write_bytes(b'example')
            metrics = {'smoke': False, 'steps': 600, 'batch': 24}
            (out / 'metrics.json').write_text(json.dumps(metrics))
            provenance = dict(job, patch_sha256=digest(out / 'patch.npz'))
            (out / 'provenance.json').write_text(json.dumps(provenance))
            self.assertEqual(check_download(out, job), metrics)
            metrics['smoke'] = True
            (out / 'metrics.json').write_text(json.dumps(metrics))
            with self.assertRaises(ValueError):
                check_download(out, job)
            metrics['smoke'] = False
            (out / 'metrics.json').write_text(json.dumps(metrics))
            (out / 'patch.npz').write_bytes(b'damaged')
            with self.assertRaises(ValueError):
                check_download(out, job)


if __name__ == '__main__':
    unittest.main()

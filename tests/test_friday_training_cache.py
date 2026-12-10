"""Compare the relay cache preflight against the training dataset's own provenance."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from score_function.data_process.online_training import RawTrainingDataset
from score_function.utils.train_utils import file_hash
from scripts.fork_g_continuation import verify_training_cache


class FridayTrainingCacheTest(unittest.TestCase):
    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.root = Path(root.name)
        self.index = self.root / 'index.json'
        self.index.write_text('{}')
        self.manifest = self.root / 'manifest.json'
        self.config = {
            'cache': str(self.index),
            'paths': {'root': str(self.root), 'cache': self.index.name, 'manifest': self.manifest.name},
            'training': {'data_augmentation': {'enabled': True, 'probability': 0.5}},
        }
        self.row = {'token': 'a', 'recording': 'r', 'split': 'train', 'start_time_us': 1}
        self.feature = dict(self.row, feature='a.npz', feature_sha256='a' * 64)

    def training_hash(self, record):
        cached = SimpleNamespace(metadata={}, sha256=file_hash(self.index), records=[record])
        return RawTrainingDataset(cached, self.config).sha256

    def test_embedded_features(self):
        expected = self.training_hash(self.feature)
        self.assertEqual(verify_training_cache(self.config, expected), expected)
        with self.assertRaises(ValueError):
            verify_training_cache(self.config, file_hash(self.index))
        self.index.write_text('{"updated": true}')
        with self.assertRaises(ValueError):
            verify_training_cache(self.config, expected)

    def test_raw_manifest_fallback(self):
        self.manifest.write_text(json.dumps([self.feature]))
        expected = self.training_hash(self.row)
        self.assertEqual(verify_training_cache(self.config, expected), expected)
        self.manifest.write_text(json.dumps([dict(self.feature, feature_sha256='b' * 64)]))
        with self.assertRaises(ValueError):
            verify_training_cache(self.config, expected)

    def test_plain_cache(self):
        self.config['training']['data_augmentation']['enabled'] = False
        expected = file_hash(self.index)
        self.assertEqual(verify_training_cache(self.config, expected), expected)

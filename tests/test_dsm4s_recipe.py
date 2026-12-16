import copy
import json
import unittest
from pathlib import Path

from scripts.flowdrive_dsm4s.launch import MAIN, WSD, TOTAL, make_configs


class TestRecipe(unittest.TestCase):
    def setUp(self):
        cfg = json.loads((Path(__file__).resolve().parents[1] / 'configs/score_function.json').read_text())
        cfg['model']['temporal_attention'] = True
        cfg['cache'] = '/shared/cache/index.json'
        cfg['training'].update(batch_size=4096, microbatch_size=512, sigma=0.1, minimum_updates=244398,
                               max_epochs=1058, lr_reference_updates_per_epoch=462, validate_every_epochs=2)
        cool = copy.deepcopy(cfg)
        cool['training'].update(lr_schedule='cosine_decay', warmup_epochs=0, minimum_epochs=150, max_epochs=150,
                                minimum_updates=0, min_learning_rate=1e-5, validate_every_epochs=5,
                                init_from_checkpoint='/old/S10-G-b4096/score/last.pt',
                                seed=cfg['training']['seed'] + 1000)
        cool['training'].pop('lr_reference_updates_per_epoch')
        self.base, self.cool = cfg, cool

    def test_exact_two_stage_clone(self):
        archived = copy.deepcopy((self.base, self.cool))
        stages = make_configs(self.base, self.cool, Path('/fresh'))
        self.assertEqual(archived, (self.base, self.cool))
        self.assertEqual(list(stages), [MAIN, WSD])
        self.assertEqual(TOTAL, 279048)
        for name, old in zip((MAIN, WSD), archived):
            expected = copy.deepcopy(old)
            expected['model']['future_len'] = 40
            expected['paths']['run_dir'] = expected['output'] = f'/fresh/runs/{name}'
            if name == WSD:
                expected['training']['init_from_checkpoint'] = f'/fresh/runs/{MAIN}/score/last.pt'
            self.assertEqual(expected, stages[name])

    def test_wrong_grid_weights_and_schedule_rejected(self):
        for part, key, value in [('model', 'future_len', 40), ('model', 'num_blocks', 4),
                                 ('training', 'init_from_checkpoint', '/old/8s.pt'),
                                 ('training', 'microbatch_size', 256),
                                 ('training', 'minimum_updates', 244000)]:
            bad = copy.deepcopy(self.base)
            bad[part][key] = value
            with self.assertRaises(ValueError):
                make_configs(bad, self.cool, Path('/fresh'))
        self.cool['training']['seed'] -= 1
        with self.assertRaises(ValueError):
            make_configs(self.base, self.cool, Path('/fresh'))

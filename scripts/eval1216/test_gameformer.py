"""Offline tests of GameFormer checkpoint selection and the native planner contract."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gameformer as gf


class GameFormerTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve()
        self.package = self.root / "package"
        self.source = self.package / "scripts/gameformer_raw_k0"
        for relative in ("gf_checkpoint.py", "gf_planner.py", "vendor/GameFormer/predictor.py",
                         "vendor/GameFormer/predictor_modules.py", "vendor/Planner/observation.py"):
            file = self.source / relative
            file.parent.mkdir(parents=True, exist_ok=True)
            file.touch()
        self.rel = Path("checkpoints/gameformer") / gf.ckpt.FILENAME
        self.local = self.root / self.rel
        self.bundled = self.package / self.rel
        self.local.parent.mkdir(parents=True)
        self.bundled.parent.mkdir(parents=True)
        self.data = b"mock GameFormer E20"
        self.local.write_bytes(self.data)
        blob = hashlib.sha1(f"blob {len(self.data)}\0".encode() + self.data).hexdigest()
        for option in (patch.object(gf, "CODE", self.package),
                       patch.object(gf, "NATIVE", self.source),
                       patch.multiple(gf.ckpt, SIZE=len(self.data), BLOB=blob),
                       patch.object(gf.ckpt.urllib.request, "urlopen", side_effect=AssertionError("offline"))):
            option.start()
            self.addCleanup(option.stop)

    def test_verified_same_raw_planner_in_both_arms(self):
        assets = gf.prepare("gameformer", self.root, {})
        self.assertEqual(assets, json.loads(json.dumps(assets)))
        self.assertEqual(assets["history"], 2.0)
        self.assertEqual(assets["paths"], [str(self.source)])
        self.assertEqual(assets["checkpoint_sha256"], hashlib.sha256(self.data).hexdigest())
        self.assertEqual(assets["checkpoint"], str(self.local))
        self.assertEqual(assets["native_poses"], 80)
        self.assertFalse(assets["rule_refinement"])
        for label in ("K0", "K20"):
            out = self.root / label
            cfg = gf.planner("gameformer", out, assets)
            self.assertEqual(cfg, dict(_target_="gf_planner.GameFormerRawPlanner", _convert_="all",
                                       checkpoint_path=str(self.local), device="cuda",
                                       audit_dir=str(out / "gameformer_audit")))
        for drift in (dict(rule_refinement=True), dict(epoch=24), dict(checkpoint_blob="other")):
            with self.assertRaises(ValueError):
                gf.planner("gameformer", self.root, dict(assets, **drift))

    def test_missing_native_adapter(self):
        (self.source / "vendor/Planner/observation.py").unlink()
        with self.assertRaises(FileNotFoundError):
            gf.prepare("gameformer", self.root, {})

    def test_bundle_precedence_explicit_path_and_no_silent_fallback(self):
        self.bundled.write_bytes(self.data)
        self.assertEqual(gf.prepare("gameformer", self.root, {})["checkpoint"], str(self.bundled))
        self.bundled.write_bytes(b"x" * len(self.data))
        with self.assertRaisesRegex(ValueError, "Git blob"):
            gf.prepare("gameformer", self.root, {})
        explicit = gf.prepare("gameformer", self.root, {"checkpoint": str(self.local)})
        self.assertEqual(explicit["checkpoint"], str(self.local))
        with self.assertRaises(FileNotFoundError):
            gf.prepare("gameformer", self.root, {"checkpoint": str(self.root / "missing")})
        self.local.unlink()
        self.bundled.unlink()
        with self.assertRaises(FileNotFoundError):
            gf.prepare("gameformer", self.root, {})


if __name__ == "__main__":
    unittest.main()

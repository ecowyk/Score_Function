"""Offline tests for native provider routing, gate receipts and matched proposals."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "planr1_hard")]
import transfer as t

SHAPES = {"urban": 16, "plantf": 80, "pdm": 16, "pluto": 80, "gameformer": 80}
TOKENS = ["1234567890abcdef", "abcdef1234567890"]


def assets(name):
    return dict(native_poses=SHAPES[name], checkpoint_sha256="a"*64,
                score=dict(config="config.json", weights="final_ema.pt", score_sha=["b"*64, "c"*64]))


def row(name, k, token, speed=1.5):
    size = SHAPES[name]
    gated = bool(k and speed < 1.5)
    # Five frames, one skipped on active-start scenarios and two on gated-start ones.
    skipped = (2 if gated else 1) if k else 0
    native = dict(times=[1000 + i*(8000000//size) for i in range(size+1)],
                  poses=[[i/size, 0., 0.] for i in range(size+1)])
    return dict(token=token, family=name, seed=20260922, k=k, method=t.METHOD,
                checkpoint=assets(name)["checkpoint_sha256"], score_sha=assets(name)["score"]["score_sha"],
                gated=gated, speed=speed if k else None, executed=0 if gated else k,
                unchanged=gated or not k, output_size=size if gated or not k else 80,
                frames=5, skipped=skipped, updates=(5-skipped)*k, native=native)


class TestTransfer(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.zero, self.twenty = (Path(tmp.name) / name for name in ("k0", "k20"))
        for folder in (self.zero, self.twenty):
            (folder / "audit").mkdir(parents=True)

    def write(self, folder, item):
        (folder / "audit" / (item["token"] + ".json")).write_text(json.dumps(item))

    def test_planner_parameters(self):
        self.assertEqual(t.SHAPES, SHAPES)
        self.assertEqual(t.METHOD["min_speed_mps"], 1.5)
        self.assertEqual(t.METHOD["speed_gate_mode"], "all")
        self.assertEqual(t.METHOD["speed_horizon_steps"], 10)
        self.assertEqual(t.METHOD["gamma"], .1)
        for name, size in SHAPES.items():
            for k, folder in [(0, self.zero), (20, self.twenty)]:
                target = {"_target_": name + ".Planner", "_convert_": "all", "poses": size}
                stubs = {key: Mock() for key in ("legacy", "gameformer")}
                selected = "gameformer" if name == "gameformer" else "legacy"
                stubs[selected].planner.return_value = target
                data = assets(name)
                with self.subTest(name=name, k=k), patch.dict(sys.modules, stubs):
                    cfg = t.planner(name, folder, k, data)
                    stubs[selected].planner.assert_called_once_with(name, folder, data)
                    self.assertEqual(cfg["_target_"], "transfer_planner.TransferPlanner")
                    self.assertFalse(cfg["_recursive_"])
                    self.assertEqual(json.loads(cfg["native_json"]), target)
                    self.assertEqual((cfg["family"], cfg["steps"]), (name, k))
                    self.assertEqual(cfg["checkpoint_sha"], data["checkpoint_sha256"])
                    self.assertEqual(cfg["score"], data["score"])
                    self.assertEqual(cfg["audit_dir"], str(folder / "audit"))
                    with self.assertRaises(ValueError):
                        t.planner(name, folder, k, dict(data, native_poses=80 if size == 16 else 16))
                    with self.assertRaises(ValueError):
                        t.planner(name, folder, 1, data)

    def test_pairs_and_gate_boundary(self):
        for name in SHAPES:
            with self.subTest(name=name):
                for token, speed in zip(TOKENS, (1.49, 1.5)):
                    self.write(self.zero, row(name, 0, token))
                    self.write(self.twenty, row(name, 20, token, speed))
                self.assertEqual(t.audit_rows(self.zero, TOKENS, 0, name, assets(name))[1],
                                 dict(frames=10, skipped=0, active=0))
                self.assertEqual(t.audit_rows(self.twenty, TOKENS, 20, name, assets(name))[1],
                                 dict(frames=10, skipped=3, active=7))
                result = t.compare(self.zero, self.twenty, TOKENS, name, assets(name))
                self.assertEqual((result["count"], result["mismatches"]), (2, []))

    def test_reject_invalid_receipts(self):
        token = TOKENS[0]
        for name in ("urban", "plantf"):
            for changes in (dict(seed=1), dict(family="pluto"), dict(score_sha=[]),
                            dict(checkpoint="wrong"), dict(method=dict(t.METHOD, min_speed_mps=0.)),
                            dict(updates=81), dict(speed=1.4), dict(speed=float("inf")),
                            dict(unchanged=True), dict(output_size=16), dict(executed=19)):
                with self.subTest(name=name, changes=changes):
                    self.write(self.twenty, dict(row(name, 20, token), **changes))
                    with self.assertRaises(ValueError):
                        t.audit_rows(self.twenty, [token], 20, name, assets(name))
            self.write(self.zero, dict(row(name, 0, token), speed=0.))
            with self.assertRaisesRegex(ValueError, "Modified K0"):
                t.audit_rows(self.zero, [token], 0, name, assets(name))

    def test_reject_different_native_proposals(self):
        token = TOKENS[0]
        for name in ("pdm", "gameformer"):
            self.write(self.zero, row(name, 0, token))
            for key in ("pose", "nonfinite", "grid", "start"):
                with self.subTest(name=name, key=key):
                    item = row(name, 20, token)
                    native = item["native"]
                    if key == "grid":
                        native["times"][1] += 100
                    elif key == "start":
                        native["times"] = [ts+1 for ts in native["times"]]
                    else:
                        native["poses"][-1][2] = 0.01 if key == "pose" else float("nan")
                    self.write(self.twenty, item)
                    with self.assertRaises(ValueError):
                        t.compare(self.zero, self.twenty, [token], name, assets(name))

    def test_smoke_all_gated_and_full_coverage(self):
        name = "pdm"
        for i, token in enumerate(TOKENS):
            self.write(self.twenty, dict(row(name, 20, token, 0.), skipped=5, updates=0))
            if i == 0:
                counts = t.audit_rows(self.twenty, [token], 20, name, assets(name))[1]
                self.assertEqual(counts, dict(frames=5, skipped=5, active=0))
                with self.assertRaisesRegex(ValueError, "Incomplete audits"):
                    t.audit_rows(self.twenty, TOKENS, 20, name, assets(name))
        with self.assertRaisesRegex(ValueError, "No active"):
            t.audit_rows(self.twenty, TOKENS, 20, name, assets(name))


if __name__ == "__main__":
    unittest.main()

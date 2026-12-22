"""Exercise the server launcher with local, isolated placeholders for expensive stages."""

import hashlib
import json
import subprocess
from pathlib import Path
from unittest.mock import Mock

import pytest

from scripts import run_navsim_flowr2a as runner


@pytest.fixture
def setup(tmp_path, monkeypatch):
    commands = []
    monkeypatch.setattr(runner.assets, "prepare", Mock())
    monkeypatch.setattr(runner.subprocess, "run", lambda cmd, **kw: commands.append((cmd, kw)))
    args = [
        "--root",
        str(tmp_path),
        "--python",
        "/train/python",
        "--cache-python",
        "/cache/python",
        "--dd-starts",
        "/dd",
        "--trajdiff-starts",
        "/trajdiff",
        "--offline",
    ]
    return args, runner.parse(["run", *args]).output, commands


def test_launch_resume_and_status(setup, capsys):
    args, root, calls = setup
    runner.main(["run", *args])
    assert len(calls) == 5
    assert "--check-only" in calls[0][0] and "/trajdiff" in calls[0][0]
    assert "--smoke" in calls[1][0] and "--smoke" not in calls[2][0]
    assert calls[1][0][0] == calls[2][0][0] == "/cache/python"
    assert calls[2][1]["env"]["NAVSIM_DEVKIT_ROOT"].endswith("/FlowR2A")
    assert "NAVSIM_DEVKIT_ROOT" not in calls[3][1]["env"]
    assert calls[4][1]["env"]["NAVSIM_DEVKIT_ROOT"].endswith("/ChainFlow-VLA")
    assert "torch.distributed.run" in calls[3][0] and "--resume" not in calls[3][0]
    assert calls[3][0][calls[3][0].index("--nproc_per_node") + 1] == "8"
    assert "--check-only" not in calls[4][0] and calls[4][0][-1].endswith("/training/final_ema.pt")
    train = root / "training"
    train.mkdir()
    (train / "run.json").touch()
    (train / "history.json").write_text('[{"epoch":1,"step":166,"train_dsm":0.5,"val_dsm_ema":0.3}]')
    calls.clear()
    runner.main(["run", "--train-only", *args])
    assert len(calls) == 3 and "--resume" in calls[-1][0]
    calls.clear()
    runner.main(["status", *args])
    assert not calls and "step 166/16600" in capsys.readouterr().out
    (train / "final_ema.pt").write_bytes(b"complete")
    (train / "TRAINING_COMPLETE.json").write_text(
        json.dumps({"step": 16600, "epochs": 100, "final_ema_sha256": hashlib.sha256(b"complete").hexdigest()})
    )
    runner.main(["run", *args])
    assert len(calls) == 4 and all("torch.distributed.run" not in cmd for cmd, _ in calls)
    (train / "final_ema.pt").write_bytes(b"changed")
    with pytest.raises(ValueError, match="receipt"):
        runner.main(["run", *args])


def test_check_and_eval_are_independent(setup):
    args, root, calls = setup
    runner.main(["check", *args, "--native-check"])
    assert len(calls) == 2 and "--native-check" in calls[1][0]
    assert runner.read(root / "state.json")["state"] == "checked"
    runner.assets.prepare.assert_called_once()
    calls.clear()
    runner.main(["eval", *args])
    assert len(calls) == 1 and "--checkpoint" in calls[0][0]
    runner.assets.prepare.assert_called_once()


def test_refuse_concurrent_job_and_stop_on_failed_preflight(setup, monkeypatch):
    args, root, calls = setup
    root.mkdir(parents=True)
    with (root / ".pipeline.lock").open("a") as guard:
        runner.fcntl.flock(guard, runner.fcntl.LOCK_EX)
        with pytest.raises(RuntimeError, match="Another launch"):
            runner.main(["run", *args])
    assert not calls
    monkeypatch.setattr(runner.subprocess, "run", Mock(side_effect=subprocess.CalledProcessError(1, "preflight")))
    with pytest.raises(subprocess.CalledProcessError):
        runner.main(["run", *args])
    runner.assets.prepare.assert_not_called()
    state = runner.read(root / "state.json")
    assert state["state"] == "failed" and state["stage"] == "K0 preflight"


def test_offline_and_asset_hash(tmp_path, monkeypatch):
    devkit = tmp_path / "FlowR2A"
    checkpoint = tmp_path / "stage2.ckpt"
    fake = devkit / "navsim/agents/flowr2a/flowr2a_backbone.py"
    fake.parent.mkdir(parents=True)
    fake.touch()
    checkpoint.write_bytes(b"weights")
    monkeypatch.setattr(runner.subprocess, "run", Mock())
    with pytest.raises(ValueError, match="Wrong SHA256"):
        runner.assets.prepare(devkit, checkpoint, offline=True)
    monkeypatch.setattr(runner.assets, "CHECKPOINT_SHA256", hashlib.sha256(b"weights").hexdigest())
    runner.assets.prepare(devkit, checkpoint, offline=True)
    assert Path(checkpoint).read_bytes() == b"weights"
    runner.subprocess.run.assert_not_called()

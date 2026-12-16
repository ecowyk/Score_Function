"""Isolated simulation driver for each planner environment."""
import json
from pathlib import Path
import sys

from r1_protocol import require, write


def check(spec):
    import torch
    import pyarrow.parquet
    from hydra.utils import instantiate
    from omegaconf import OmegaConf
    torch.set_num_threads(1)
    name, root = spec["name"], Path(spec["root"])
    score_dir = Path(spec["score_dir"])
    if name == "planr1":
        import r1_adapter
        from r1_planner import PlanR1Hard as cls, check_models
        assets = r1_adapter.prepare(root, score_dir)
        check_models(assets)
    elif name == "dp":
        import dp_adapter
        from dp_planner import MatchedDP as cls
        from score_function.planner.planner import ScoreFunctionPlanner
        assets = dp_adapter.prepare(root, score_dir)
    else:
        from transfer_planner import TransferPlanner as cls, load_wsd
        assets = spec["assets"]
        with torch.no_grad():
            load_wsd(assets["score"], "cpu")
        if name == "gameformer":
            from gf_planner import load_model
            load_model(assets["checkpoint"])
        elif name == "pluto":
            from pluto_score.planner import preflight_model
            preflight_model(assets["native"]["model_config"], assets["checkpoint"])
        elif name == "plantf":
            from legacy import _verify_epoch
            from src.planners.planner_utils import load_checkpoint
            _verify_epoch(assets["checkpoint"])
            model = instantiate(OmegaConf.create(assets["native"]["planner"]))
            model.load_state_dict(load_checkpoint(assets["checkpoint"]), strict=True)
        else:
            from legacy import native_only
            native_only(name, assets["native"])
    require(not cls.__abstractmethods__, f"Planner API mismatch: {cls.__abstractmethods__}")
    if not spec["check_only"]:
        require(torch.cuda.is_available() and torch.cuda.device_count() == len(spec["gpus"].split(",")),
                f"{name}: GPU count mismatch for {spec['gpus']}")
    print(name, "verified", sys.executable, "torch", torch.__version__, "cuda", torch.version.cuda,
          assets.get("checkpoint", "native DP"))
    write(Path(spec["result"]), assets)


if __name__ == "__main__":
    spec = json.load(sys.stdin)
    if spec["op"] == "check":
        check(spec)
    elif spec["op"] == "run":
        import r1_run
        r1_run.run_process(Path(spec["entry"]), spec["job"], Path(spec["out"]), spec["gpus"], spec["meta"])
    else:
        raise ValueError("Invalid operation")

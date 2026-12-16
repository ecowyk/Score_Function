"""Keep the original prefix adapter and native 4 s experiments separate."""
from pathlib import Path


def matrix_dir(native_4s=False):
    return "flowdrive_matrix_native4s" if native_4s else "flowdrive_matrix"


def check_horizon(cfg, state, branch, native_4s):
    steps = 40 if native_4s else 80
    if (cfg["model"]["future_len"] != steps or branch.future_len != steps
            or tuple(branch.temporal_pos.shape) != (1, steps, 192)):
        raise ValueError(f"Expected a trained {steps}-step Score architecture")
    if native_4s:
        if state.get("native_horizon_steps") != 40 or state.get("sample_interval_s") != 0.1:
            raise ValueError("Expected native 40-step EMA metadata at 0.1 s")
        source = Path(cfg["training"]["init_from_checkpoint"])
        if source != Path(cfg["output"]).parent / "S10-G-b4096/score/last.pt":
            raise ValueError("Native WSD must start from its own experiment's base run")

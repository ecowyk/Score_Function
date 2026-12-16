"""Native GameFormer E20 single-trajectory ego head for both arms of the matrix."""
from __future__ import annotations

import sys
from pathlib import Path

CODE = Path(__file__).resolve().parents[2]
NATIVE = CODE / "scripts/gameformer_raw_k0"
# Import only the standard-library verifier. Do not expose the sibling launch.py
# and report.py to other planners' drivers, or load torch before entering a worker.
sys.path.insert(0, str(NATIVE))
try:
    import gf_checkpoint as ckpt
finally:
    sys.path.pop(0)


def prepare(name: str, root: Path, overrides: dict) -> dict:
    if name != "gameformer":
        raise ValueError(f"Unsupported GameFormer adapter name: {name}")
    for relative in ("gf_checkpoint.py", "gf_planner.py", "vendor/GameFormer/predictor.py",
                     "vendor/GameFormer/predictor_modules.py", "vendor/Planner/observation.py"):
        if not (NATIVE / relative).is_file():
            raise FileNotFoundError(NATIVE / relative)
    relative = Path("checkpoints/gameformer") / ckpt.FILENAME
    explicit = overrides.get("checkpoint")
    choices = ([Path(explicit).expanduser()] if explicit else
               [CODE / relative, root / relative, root / ckpt.FILENAME])
    path = next((p.resolve() for p in choices if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(f"Missing pinned GameFormer E20 weights. Checked {choices}")
    digest = ckpt.ensure_checkpoint(path, download=False)
    return dict(paths=[str(NATIVE)], history=2.0,
                checkpoint=str(path), checkpoint_sha256=digest,
                checkpoint_blob=ckpt.BLOB, checkpoint_revision=ckpt.REVISION,
                gameformer_revision="c6f3a69b947edd0c3079e458275fc490520e8bde",
                epoch=20, rule_refinement=False, native_poses=80)


def planner(name: str, out: Path, assets: dict) -> dict:
    if (name != "gameformer" or assets["checkpoint_blob"] != ckpt.BLOB
            or assets["epoch"] != 20 or assets["rule_refinement"] is not False):
        raise ValueError("Expected the pinned GameFormer E20 planner without rule refinement")
    # The native planner strictly loads the verified state dict on worker initialization.
    # Its UUID audits must not mix with the outer planner's token-keyed audits.
    return dict(_target_="gf_planner.GameFormerRawPlanner", _convert_="all",
                checkpoint_path=assets["checkpoint"], device="cuda",
                audit_dir=str(out / "gameformer_audit"))

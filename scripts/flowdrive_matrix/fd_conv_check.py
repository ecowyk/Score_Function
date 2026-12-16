"""One paired check in the isolated sequential smoke run, outside the matrix."""
from __future__ import annotations

import json
import math
import time
from pathlib import Path


def set_fast(branch, enabled):
    """Opt in only the frozen temporal modules of this particular Score instance."""
    blocks = [m for m in (*branch.pre_blocks, *branch.post_blocks) if m.dilation > 1]
    if not blocks:
        raise ValueError("No dilated temporal block in the requested Score architecture")
    for block in blocks:
        block.flowdrive_fast_dilated = enabled
    return blocks


def check_result(row):
    """Detect gross changes on this paired example. This is not a closed-loop guarantee."""
    for key in ("baseline_ms", "fast_ms", "max_xy_m", "max_yaw_rad", "repeat_xy_m", "repeat_yaw_rad"):
        if not math.isfinite(row[key]) or row[key] < 0:
            raise ValueError("Invalid Score convolution check: " + key)
    if not row["restored"] or row["steps"] != 20:
        raise ValueError("Score check did not restore cuDNN flags or run all 20 steps")
    if any("SlowDilated" in name for name in row["fast_backend"]):
        raise RuntimeError("Slow dilated convolution is still selected. Check CUDA/cuDNN and global determinism.")
    if max(row["max_xy_m"], row["repeat_xy_m"]) > 1e-3 or max(row["max_yaw_rad"], row["repeat_yaw_rad"]) > 1e-4:
        raise ValueError("Score check differs by over 1 mm or 0.0001 rad. Inspect conv_check.json before full evaluation.")


def verify(refine, native, branch, normalizer, scene, route, gated, audit_dir, token):
    import torch
    from score_function.model.module.temporal import flowdrive_conv_flags

    def flags():
        c = torch.backends.cudnn
        return (c.enabled, c.benchmark, c.deterministic, c.allow_tf32,
                torch.are_deterministic_algorithms_enabled())

    def delta(ref, out):
        d = (ref - out).double()
        xy = torch.linalg.vector_norm(d[..., :2], dim=-1).max()
        yaw = d[..., 2]
        return float(xy.item()), float(torch.atan2(yaw.sin(), yaw.cos()).abs().max().item())

    probe = native.detach().clone()
    if gated:
        # This proposal is never returned to the simulator. Keep the actual scene and route.
        probe.zero_()
        probe[0, :, 0] = torch.arange(1, 41, dtype=probe.dtype, device=probe.device) * 0.3
    before = flags()
    blocks = set_fast(branch, True)
    rates = sorted({b.dilation for b in blocks})

    def backends():
        result = []
        for d in rates:
            c = next(b.conv1 for b in blocks if b.dilation == d)
            try:
                x = c.weight.new_zeros((1, c.in_channels, 40))
                name = torch._C._select_conv_backend(x, c.weight, c.bias, list(c.stride),
                            list(c.padding), list(c.dilation), False, [0], c.groups)
                result.append(str(name).split(".")[-1])
            except (AttributeError, RuntimeError, TypeError):
                result.append("unknown")
        return result

    def one(fast):
        set_fast(branch, fast)
        torch.cuda.synchronize(native.device)
        start = time.perf_counter()
        out, trace = refine(probe, branch, normalizer, scene, route)
        torch.cuda.synchronize(native.device)
        elapsed = 1000 * (time.perf_counter() - start)
        if trace["speed_gated"] or trace["completed_steps"] != 20:
            raise ValueError("A moving K20 proposal is required for the kernel comparison")
        if flags() != before:
            raise RuntimeError("cuDNN settings leaked outside the temporal block")
        return out, elapsed

    old_backend = backends()
    with flowdrive_conv_flags():
        fast_backend = backends()
    if any("SlowDilated" in name for name in fast_backend):
        raise RuntimeError(f"Fast dispatch unavailable: {fast_backend}, flags={before}")
    try:
        # Warm both convolution paths once. No full extra scenario is generated.
        c = blocks[0].conv1
        x = c.weight.new_zeros((1, c.in_channels, 40))
        c(x)
        with flowdrive_conv_flags():
            c(x)
        one(True)
        baseline, baseline_ms = one(False)
        fast, fast_ms = one(True)
        repeat, _ = one(True)
    finally:
        set_fast(branch, True)
    xy, yaw = delta(baseline, fast)
    rxy, ryaw = delta(fast, repeat)
    row = dict(token=token, input="moving_probe_real_context" if gated else "native",
               torch=str(torch.__version__), cudnn=torch.backends.cudnn.version(), flags_before=before,
               restored=flags() == before, steps=20, dilations=rates, baseline_backend=old_backend,
               fast_backend=fast_backend, baseline_ms=baseline_ms, fast_ms=fast_ms,
               max_xy_m=xy, max_yaw_rad=yaw, repeat_xy_m=rxy, repeat_yaw_rad=ryaw,
               repeat_equal=torch.equal(fast, repeat), original_equal=torch.equal(baseline, fast))
    path = Path(audit_dir).parent / "conv_check.json"
    path.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n")
    print("K20 CONV CHECK", json.dumps(row), flush=True)
    check_result(row)

"""Audit native proposals, gating and result identity."""
import json
import math

from r1_protocol import SEED, METHOD, check_grid, compare_first, require, read

SHAPES = dict(urban=16, plantf=80, pdm=16, pluto=80, gameformer=80)


def names(name):
    return (name + "_native_k0", name + "_wsd_gated_k20")


def planner(name, out, k, assets):
    if name == "gameformer":
        import gameformer as adapter
    else:
        import legacy as adapter
    require(assets["native_poses"] == SHAPES[name] and k in (0, 20), "Invalid planner protocol")
    return dict(_target_="transfer_planner.TransferPlanner", _convert_="all", _recursive_=False,
                family=name, native_json=json.dumps(adapter.planner(name, out, assets), sort_keys=True),
                checkpoint_sha=assets["checkpoint_sha256"], steps=k, audit_dir=str(out / "audit"),
                score=assets["score"])


def audit_rows(out, tokens, k, family, assets):
    folder = out / "audit"
    require(tokens and len(tokens) == len(set(tokens)) and k in (0, 20)
            and {p.stem for p in folder.glob("*.json")} == set(tokens), f"Incomplete audits in {folder}")
    native, frames, skipped = {}, 0, 0
    for token in tokens:
        row = read(folder / (token + ".json"))
        gated, n, s, size = row["gated"], row["frames"], row["skipped"], SHAPES[family]
        require(row["token"] == token and row["family"] == family and row["seed"] == SEED
                and row["k"] == k and row["method"] == METHOD
                and row["checkpoint"] == assets["checkpoint_sha256"]
                and row["score_sha"] == assets["score"]["score_sha"]
                and type(gated) is bool and row["executed"] == (0 if gated else k)
                and row["unchanged"] is (gated or not k)
                and row["output_size"] == (size if gated or not k else 80)
                and type(n) is int and type(s) is int and n > 0 and int(gated) <= s <= n-int(not gated)
                and row["updates"] == (n-s)*k, f"Invalid frame audit for {token}")
        if k:
            require(0 <= row["speed"] < math.inf and gated == (row["speed"] < METHOD["min_speed_mps"]),
                    f"Invalid speed gate for {token}")
        else:
            require(not gated and not s and row["speed"] is None, f"Modified K0 for {token}")
        item = native[token] = row["native"]
        check_grid(item["times"], item["times"][0], size)
        require(len(item["poses"]) == size + 1 and all(len(p) == 3 and all(map(math.isfinite, p))
                for p in item["poses"]), f"Invalid native poses for {token}")
        frames += n
        skipped += s
    require(len(tokens) == 1 or not k or skipped < frames, "No active K20 frames")
    return native, dict(frames=frames, skipped=skipped, active=frames-skipped if k else 0)


def compare(out0, out20, tokens, name, assets):
    result = compare_first(audit_rows(out0, tokens, 0, name, assets)[0],
                           audit_rows(out20, tokens, 20, name, assets)[0])
    require(not result["mismatches"], f"{name} native first-frame mismatch: {result}")
    return result

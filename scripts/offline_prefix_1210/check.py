"""Compare K prefixes on recorded Flow K0 proposals. All distances are in meters."""

import argparse
import csv
from collections import defaultdict
from functools import lru_cache
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import traceback

import numpy as np

from cohort import COHORT, select_cases
from evidence import expert_at_near_times
from prefix_model import PREFIXES, PrefixModel
from replay_frames import iter_frames, load_case
from scripts.launch_gate_1210.inputs1210 import EXP, WEIGHTS


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False, default=str) + "\n")


def near_ade(trajectory, reference):
    valid = np.isfinite(reference).all(axis=1)
    if not valid.any():
        return None
    return float(np.linalg.norm((trajectory[:20, :2] - reference)[valid], axis=1).mean())


def mean_change(a, b, n):
    return float(np.linalg.norm(a[:n, :2] - b[:n, :2], axis=1).mean())


@lru_cache(maxsize=3)
def read_audits(run_dir):
    grouped = defaultdict(list)
    for path in (run_dir / "refinement_audit").glob("*.json"):
        row = json.loads(path.read_text())
        grouped[row["timestamp_us"]].append(row)
    return grouped


def compare_first_audit(case, info, final, native):
    candidates = read_audits(case.all_dir).get(info["timestamp_us"], [])
    if len(candidates) != 1:
        return dict(status="no_unique_timestamp", matches=len(candidates))
    row = candidates[0]
    gated = info["speed_gated_all"]
    replay_shift = 0.0 if gated else mean_change(final, native, 80)
    stored_shift = float(row["mean_xy_change_m"])
    gap = abs(stored_shift - replay_shift)
    archived_near = row["initial_planned_speed_mps"]
    if isinstance(archived_near, list):
        if len(archived_near) != 1:
            raise ValueError("Expected a single archived proposal speed")
        archived_near = archived_near[0]
    near_gap = abs(float(archived_near) - info["v_near_mps"])
    # Only a numerical first-frame cross-check. An aggregate displacement
    # cannot establish equality of all points or validate a later rollout.
    status = "match" if (row["speed_gated"] == gated and near_gap <= .002 and gap <= .005) else "mismatch"
    return dict(status=status, mean_xy_gap_m=gap, speed_gap_mps=near_gap, archived_mean_xy_m=stored_shift)


def frame_records(case, sample, sec, paths, info, expert):
    base = paths[0]
    history = dict(cell=case.cell, role=case.role, token=case.token, log_name=case.log_name,
                   time_s=round(sec, 3), iteration=sample.iteration.index, **info)
    records = []
    for i, k in enumerate(PREFIXES):
        current = paths[k]
        previous = paths[PREFIXES[max(0, i - 1)]]
        applied = base if info["speed_gated_all"] else current
        near_delta = (current - previous)[:20, :2]
        heading = base[:20, 2:4]  # local 2-D unit vector on K0 at each corresponding point
        along = np.sum(near_delta * heading, axis=1)
        across = near_delta[:, 1] * heading[:, 0] - near_delta[:, 0] * heading[:, 1]
        records.append(dict(**history, k=k, expert_points_2s=int(np.isfinite(expert).all(axis=1).sum()),
            raw_from_k0_2s_m=mean_change(current, base, 20), raw_from_k0_8s_m=mean_change(current, base, 80),
            raw_last5_xy_2s_m=mean_change(current, previous, 20),
            raw_last5_signed_lon_2s_m=float(along.mean()), raw_last5_abs_lat_2s_m=float(np.abs(across).mean()),
            deployed_from_k0_2s_m=mean_change(applied, base, 20),
            raw_expert_ade_2s_m=near_ade(current, expert), deployed_expert_ade_2s_m=near_ade(applied, expert)))
    return records


def summarize(rows, errors, audits, out):
    lines = ["Flow fixed-proposal replay | first 2s | vmin=1.5, mode=all",
             "Positive dADE means the later prefix is farther from the recorded expert (meters).",
             "Only ungated frames count below. ADE requires all 20 expert points. CSV also contains all gated frames.",
             "", "cell / role / token                         active/frames  ADE frames  dADE0->15  dADE10->15  dADE15->20  last5 XY(m)"]
    grouped = defaultdict(lambda: defaultdict(dict))
    for row in rows:
        key = (row["cell"], row["role"], row["token"])
        grouped[key][row["iteration"]][row["k"]] = row
    for (cell, role, token), frames in grouped.items():
        active = [ks for ks in frames.values() if not ks[0]["speed_gated_all"]]
        with_expert = [ks for ks in active if ks[0]["expert_points_2s"] == 20]
        deltas = []
        for k0, k1 in ((0, 15), (10, 15), (15, 20)):
            differences = [ks[k1]["raw_expert_ade_2s_m"] - ks[k0]["raw_expert_ade_2s_m"] for ks in with_expert]
            deltas.append(f"{np.mean(differences):+.4f}" if differences else "NA")
        shift = np.mean([ks[20]["raw_last5_xy_2s_m"] for ks in active]) if active else None
        shift_text = "NA" if shift is None else f"{shift:.4f}"
        lines.append(f"{cell} {role} {token}   {len(active)}/{len(frames)}  {len(with_expert)}  "
                     + "  ".join(deltas) + f"  {shift_text}")
    counts = {s: sum(a["status"] == s for a in audits) for s in ("match","mismatch","no_unique_timestamp")}
    lines += ["", f"First-frame comparisons to archived K20-all scalar audits: {counts}",
              f"Case errors: {len(errors)}. Output: {out}",
              "Expert agreement is a diagnostic on the K0 history. Closed-loop NC/DAC/Prog and score require a new rollout."]
    text = "\n".join(lines) + "\n"
    (out / "summary.txt").write_text(text)
    print(text, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cells", nargs="+", choices=tuple(COHORT), default=list(COHORT))
    p.add_argument("--out-root", type=Path, default=EXP / "offline_kprefix_1210")
    args = p.parse_args()
    if len(set(args.cells)) != len(args.cells):
        p.error("Duplicate cells")
    args.out_root.mkdir(parents=True, exist_ok=True)
    out = Path(tempfile.mkdtemp(prefix="run_", dir=args.out_root))
    print(f"OUT={out}", flush=True)
    import torch
    if torch.cuda.is_available():
        raise RuntimeError("Use the CPU launch wrapper")
    selected = select_cases(EXP, args.cells)
    model = PrefixModel(WEIGHTS / "config.json", WEIGHTS / "final_ema.pt")
    head = subprocess.check_output(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"], text=True).strip()
    write_json(out / "run.json", dict(head=head, model=model.metadata, torch=torch.__version__,
               hypotheses="Fixed K0 history and proposal. Ungated and deployed all-gate prefixes.",
               cases=[vars(c) for c in selected]))
    all_rows, audits, errors = [], [], []
    with (out / "prefixes.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = None
        for i, case in enumerate(selected, 1):
            print(f"[{i}/{len(selected)}] {case.cell} {case.token} {case.role}", flush=True)
            try:
                log = load_case(case.path, token=case.token, log_name=case.log_name)
                if str(log.scenario.scenario_type) != case.scenario_type:
                    raise ValueError("Log scenario type differs from parquet")
                case_rows, arrays, case_audits = [], {}, []
                for sec, sample, current, init in iter_frames(log, case.times_s, case.history_duration):
                    paths, info = model.run(current, init, sample.trajectory)
                    expert = expert_at_near_times(log.scenario, sample, np.arange(1, 21) / 10)
                    case_rows.extend(frame_records(case, sample, sec, paths, info, expert))
                    frame = f"i{sample.iteration.index:04d}"
                    arrays[frame] = np.stack([paths[k] for k in PREFIXES])
                    arrays[frame + "_expert_2s"] = expert
                    if sample.iteration.index == 0:
                        audit = compare_first_audit(case, info, paths[20], paths[0])
                        case_audits.append(dict(cell=case.cell, token=case.token, **audit))
                np.savez_compressed(out / f"{case.cell}_{case.token}.npz", K=np.asarray(PREFIXES), **arrays)
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=case_rows[0].keys())
                    writer.writeheader()
                writer.writerows(case_rows)
                stream.flush()
                all_rows.extend(case_rows)
                audits.extend(case_audits)
                print(f"  frames={len(case_rows)//len(PREFIXES)} first_audit={case_audits[0]['status']}", flush=True)
            except Exception:
                error = dict(cell=case.cell, token=case.token, error=traceback.format_exc())
                errors.append(error)
                print(error["error"], file=sys.stderr, flush=True)
    write_json(out / "checks.json", dict(errors=errors, first_frame_audits=audits))
    summarize(all_rows, errors, audits, out)
    if audits and all(a["status"] == "no_unique_timestamp" for a in audits):
        print("No unique first-frame audit anchor; treat this report as unverified.", file=sys.stderr)
        return 1
    return int(bool(errors) or any(row["status"] == "mismatch" for row in audits))


if __name__ == "__main__":
    sys.exit(main())

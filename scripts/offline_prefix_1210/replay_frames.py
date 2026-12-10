"""Recover native proposals' original closed-loop inputs from trusted nuPlan K0 logs."""
from bisect import bisect_left
from collections.abc import Mapping
import gc
import io
import lzma
import math
from pathlib import Path

from nuboard_score_compare import CPUUnpickler


class _ArchivedFlowWrapper:
    """State holder for the historical Flow wrapper; no planner is executed."""


class _ReplayUnpickler(CPUUnpickler):
    def find_class(self, module, name):
        if (module, name) == ("flow_score_cfg18.planner", "FlowScorePlanner"):
            return _ArchivedFlowWrapper
        return super().find_class(module, name)


def load_case(path, *, token, log_name=None):
    """Load the user's own pickle and reject known non-K0 or mismatched runs."""
    path = Path(path)
    with lzma.open(path, "rb") as stream:
        if path.name.endswith(".msgpack.xz"):
            import msgpack
            log = _ReplayUnpickler(io.BytesIO(msgpack.unpackb(stream.read()))).load()
        elif path.name.endswith(".pkl.xz"):
            log = _ReplayUnpickler(stream).load()
        else:
            raise ValueError(f"Unsupported nuPlan log: {path}")
    if str(log.scenario.token) != token or (log_name is not None and str(log.scenario.log_name) != log_name):
        raise ValueError(f"Scenario identity mismatch in {path}: {log.scenario.log_name}, {log.scenario.token}")
    steps = getattr(log.planner, "steps", None)
    settings = getattr(log.planner, "settings", None)
    if steps is None and isinstance(settings, Mapping):
        steps = settings.get("refinement", {}).get("steps")
    if steps is not None and (type(steps) is not int or steps != 0):
        raise ValueError(f"Expected native K0 SimulationLog, got {steps!r} refinement steps at {path}")
    log.planner = None
    gc.collect()
    return log


def iter_frames(log, seconds, history_duration):
    """Yield actual relative time, saved sample, independent input, initialization.

    `seconds` is relative to iteration zero. `history_duration` is the exact
    `simulation_history_buffer_duration` from the saved K0 Hydra configuration.
    """
    from nuplan.planning.simulation.history.simulation_history_buffer import SimulationHistoryBuffer
    from nuplan.planning.simulation.planner.abstract_planner import PlannerInitialization, PlannerInput

    samples = log.simulation_history.data
    if not samples:
        raise ValueError("Empty simulation history")
    stamps = [sample.iteration.time_us for sample in samples]
    if any(sample.iteration.index != i for i, sample in enumerate(samples)) or any(
        a >= b for a, b in zip(stamps, stamps[1:])
    ):
        raise ValueError("Missing iterations or non-increasing timestamps in native history")
    indices = set()
    for sec in seconds:
        if not math.isfinite(sec) or sec < 0:
            raise ValueError(f"Invalid frame time: {sec}")
        target = stamps[0] + round(sec * 1e6)
        if target > stamps[-1]:
            raise ValueError(f"Requested {sec}s outside the available {(stamps[-1] - stamps[0]) / 1e6:g}s")
        i = bisect_left(stamps, target)
        if i and target - stamps[i - 1] <= stamps[i] - target:
            i -= 1
        indices.add(i)
    if not indices:
        raise ValueError("At least one frame time is required")

    scenario = log.scenario
    dt = float(scenario.database_interval)
    if not math.isfinite(dt) or dt <= 0 or not math.isfinite(history_duration) or history_duration < dt:
        raise ValueError(f"Invalid archived history duration or sample interval: {history_duration}, {dt}")
    # nuPlan Simulation.__init__ adds one database interval before conversion to slots.
    size = int((history_duration + dt) / dt) + 1
    initialization = PlannerInitialization(route_roadblock_ids=scenario.get_route_roadblock_ids(),
                                           mission_goal=scenario.get_mission_goal(), map_api=scenario.map_api)
    # NuPlan preloads recorded prehistory once, then appends the saved (possibly
    # reactive) ego/agent samples. Late windows require no prehistory DB reads.
    past = None
    if min(indices) < size - 1:
        past = SimulationHistoryBuffer.initialize_from_scenario(size, scenario, type(samples[0].observation))
    for i in sorted(indices):
        window = samples[max(0, i + 1 - size):i + 1]
        egos = [s.ego_state for s in window]
        objects = [s.observation for s in window]
        if i < size - 1:
            n = size - len(window)
            egos = past.ego_states[-n:] + egos
            objects = past.observations[-n:] + objects
        history = SimulationHistoryBuffer.initialize_from_list(size, egos, objects, dt)
        sample = samples[i]
        current = PlannerInput(iteration=sample.iteration, history=history, traffic_light_data=sample.traffic_light_status)
        yield (stamps[i] - stamps[0]) / 1e6, sample, current, initialization

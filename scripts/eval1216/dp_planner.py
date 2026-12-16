"""Lazy nuPlan wrapper for the project's timestamp-seeded official DP path."""
from pathlib import Path

from nuplan.planning.simulation.observation.observation_type import DetectionsTracks
from nuplan.planning.simulation.planner.abstract_planner import AbstractPlanner
from nuplan.planning.simulation.trajectory.trajectory_sampling import TrajectorySampling

from dp_adapter import METHOD, NAMES, SEED, check_trace, require


class MatchedDP(AbstractPlanner):
    requires_scenario = True

    def __init__(self, scenario, assets, steps, audit_dir, reference_seed, **settings):
        require(steps in (0, 20) and reference_seed == SEED and settings == METHOD,
                "DP native/ungated evaluation protocol changed")
        self.token = scenario.scenario_name
        self.audit_path = Path(audit_dir) / f"{self.token}.json"
        self.assets = dict(assets)
        self.steps = steps
        self.frames = self.updates = 0

    def name(self):
        return NAMES[int(bool(self.steps))]

    def observation_type(self):
        return DetectionsTracks

    def initialize(self, initialization):
        # Only the worker that executes this scenario should build models and allocate CUDA memory.
        from score_function.planner.planner import ScoreFunctionPlanner
        from score_function.utils.train_utils import file_hash

        a = self.assets
        require([file_hash(a["config"]), file_hash(a["weights"])] == a["score_sha"],
                "DP score config or checkpoint changed since preflight")
        self.dp = ScoreFunctionPlanner(
            score_config=a["config"], score_checkpoint=a["weights"], root=a["root"],
            past_trajectory_sampling=TrajectorySampling(num_poses=20, time_horizon=2.0),
            future_trajectory_sampling=TrajectorySampling(num_poses=80, time_horizon=8.0),
            device="cuda", steps=self.steps, reference_seed=SEED, **METHOD)
        self.dp.initialize(initialization)
        self.frames = self.updates = 0

    def compute_planner_trajectory(self, current_input):
        from score_function.utils.sampling import planner_seed

        require(current_input.iteration.index == self.frames, f"DP iteration gap for {self.token}")
        model = self.dp._planner
        # The score wrapper exposes the unmodified DP proposal on traced frames only.
        model.record_trace = self.frames == 0
        model.last_refinement_trace = None
        trajectory = self.dp.compute_planner_trajectory(current_input)
        trace = model.last_refinement_trace
        check_trace(trace, self.steps)
        if self.frames == 0:
            timestamp = int(current_input.history.ego_states[-1].time_point.time_us)
            self.first = dict(token=self.token, k=self.steps, seed=SEED, method=METHOD,
                              timestamp_us=timestamp, first_seed=planner_seed(timestamp, SEED),
                              native=model.last_baseline_ego[0].tolist())
        self.frames += 1
        self.updates += trace["completed_steps"]
        return trajectory

    def generate_planner_report(self, clear_stats=True):
        from score_function.utils.train_utils import atomic_write

        report = super().generate_planner_report(clear_stats)
        if self.frames:
            require(len(report.compute_trajectory_runtimes) == self.frames, "DP frame count mismatch")
            atomic_write(self.audit_path, dict(self.first, frames=self.frames, updates=self.updates, skipped=0))
        return report

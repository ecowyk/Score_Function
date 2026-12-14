"""Thin nuPlan adapter. Inherit the official input adapter and timestamp RNG."""
from pathlib import Path

from score_function.planner.planner import ScoreFunctionPlanner
from scripts.ablation_1214.frames import FrameLog, FrameReporter
from scripts.ablation_1214.paired import MatchedRefiner


class AblationDP(FrameReporter, ScoreFunctionPlanner):
    def __init__(self, *, frame_dir, variant, paired_check=False, **kwargs):
        if kwargs.get("trace_dir") or kwargs.get("reference_seed") != 20260922:
            raise ValueError("Require seed 20260922 and compact frame accounting only")
        if not paired_check and variant != "ours":
            raise ValueError("Native arm requires the matched inference harness")
        super().__init__(**kwargs)
        self._frame_dir = Path(frame_dir)
        self._variant = variant
        self._paired_check = paired_check

    def initialize(self, initialization):
        super().initialize(initialization)
        if self._paired_check:
            self._planner = MatchedRefiner(self._planner, self._variant).eval()
        self._frame_log = FrameLog(self._frame_dir)

    def compute_planner_trajectory(self, current_input):
        trajectory = super().compute_planner_trajectory(current_input)
        self._frame_log.record(current_input, self._planner.last_refinement_trace)
        return trajectory

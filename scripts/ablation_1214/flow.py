"""Record Flow gate decisions without sampling, scoring, or converting a second time."""
from flow_score.planner import FlowScorePlanner
from scripts.ablation_1214.frames import FrameLog, FrameReporter


class AuditedFlow(FrameReporter, FlowScorePlanner):
    def __init__(self, *, frame_dir, **kwargs):
        super().__init__(**kwargs)
        if self.steps != 20:
            raise ValueError("Flow sweep requires K20")
        self._frame_dir = frame_dir

    def initialize(self, initialization):
        super().initialize(initialization)
        self._frame_log = FrameLog(self._frame_dir)

    def refine_native(self, native, current_input):
        # The inherited K20 path checks actual completed_steps before returning.
        # Only a gated frame returns the identical native object. An active but
        # zero-motion update still constructs a new InterpolatedTrajectory.
        result = super().refine_native(native, current_input)
        skipped = result is native
        self._frame_log.record(current_input, dict(speed_gated=skipped,
                                                   completed_steps=0 if skipped else self.steps))
        return result

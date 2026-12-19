"""Route the actual per-frame FlowDrive RNG, independently of nuPlan's seed."""
from fd_planner import FlowDriveRaw
from fd_scored import FlowDriveScore


def checked_seed(value):
    if type(value) is not int or not 0 <= value < 2**32 - 10000:
        raise ValueError("Invalid FlowDrive sampler seed")
    return value


class SeedRaw(FlowDriveRaw):
    def __init__(self, scenario, sampler_master, **kwargs):
        super().__init__(scenario=scenario, **kwargs)
        # Both upstream adapters call set_seed(self._master_seed + self._iteration)
        # immediately before constructing the native proposal. Keep that rule.
        self._master_seed = checked_seed(sampler_master)


class SeedScore(FlowDriveScore):
    def __init__(self, scenario, sampler_master, **kwargs):
        super().__init__(scenario=scenario, **kwargs)
        self._master_seed = checked_seed(sampler_master)

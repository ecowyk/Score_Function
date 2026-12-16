"""Branch isolation and check policy. These offline tests do not require CUDA or torch."""
import importlib.util
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from fd_conv_check import set_fast, check_result


class TestFastConv(unittest.TestCase):
    def setUp(self):
        self.native = dict(enabled=True, deterministic=True, benchmark=False, allow_tf32=True)
        self.flags = self.native.copy()
        self.used = []

        @contextmanager
        def flags(**kw):
            prev = self.flags
            self.flags = kw
            try:
                yield
            finally:
                self.flags = prev

        torch = NS(nn=NS(Module=object), backends=NS(cudnn=NS(flags=flags)))
        path = HERE.parents[1] / "score_function/model/module/temporal.py"
        spec = importlib.util.spec_from_file_location("temp_test", path)
        m = importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules, torch=torch):
            spec.loader.exec_module(m)
        self.forward = m.TemporalResidualBlock.forward

    def run_block(self, enabled=True, dilation=2, cuda=True, training=False, fail=False):
        def conv(x):
            self.used.append(self.flags.copy())
            if fail:
                raise ValueError("simulated convolution error")
            return x
        residual = NS(is_cuda=cuda, transpose=lambda *dims: residual)
        block = NS(flowdrive_fast_dilated=enabled, training=training, dilation=dilation,
                   norm=lambda x: residual, conv1=conv, conv2=conv, activation=lambda x:x, dropout=lambda x:5)
        self.assertEqual(self.forward(block, 2), 7)

    def test_scoped_both_convolutions_and_fp32(self):
        self.run_block()
        expected = dict(enabled=True, deterministic=False, benchmark=False, benchmark_limit=None, allow_tf32=False)
        self.assertEqual(self.used, [expected, expected])
        self.assertEqual(self.flags, self.native)

    def test_cpu_other_branches_and_training_are_untouched(self):
        for kw in [dict(enabled=False), dict(cuda=False), dict(dilation=1), dict(training=True)]:
            self.used.clear()
            self.run_block(**kw)
            self.assertEqual(self.used, [self.native, self.native])

    def test_failure_restores_flags(self):
        with self.assertRaisesRegex(ValueError, "simulated"):
            self.run_block(fail=True)
        self.assertEqual(self.flags, self.native)

    def test_selective_opt_in(self):
        a, b, c, d = [NS(dilation=i, flowdrive_fast_dilated=False) for i in [1,2,2,4]]
        branch = NS(pre_blocks=[a,b], post_blocks=[c,d])
        self.assertEqual(set_fast(branch, True), [b,c,d])
        self.assertFalse(a.flowdrive_fast_dilated)
        self.assertTrue(all(x.flowdrive_fast_dilated for x in [b,c,d]))
        set_fast(branch, False)
        self.assertFalse(any(x.flowdrive_fast_dilated for x in [a,b,c,d]))

    def test_smoke_check(self):
        ref = dict(baseline_ms=500, fast_ms=5, max_xy_m=1e-4, max_yaw_rad=1e-5,
                   repeat_xy_m=0, repeat_yaw_rad=0, restored=True, steps=20, fast_backend=["Cudnn"])
        check_result(ref)
        for changes in [dict(steps=0), dict(restored=False), dict(max_xy_m=float("nan")),
                        dict(repeat_xy_m=0.002),dict(max_yaw_rad=0.0003),dict(fast_backend=["SlowDilated2d"])]:
            with self.assertRaises((RuntimeError, ValueError)):
                check_result(dict(ref, **changes))


if __name__ == "__main__":
    unittest.main()
